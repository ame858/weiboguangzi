#!/usr/bin/env python3
"""SNL Sim-to-Real benchmark -- Route A: 3-frame causal YOLO.

Builds three strictly isolated YOLO datasets, trains one independent weight set
per regime, then evaluates all three on the SAME frozen, pixel-aligned SNL test
block (aligned frames 331..378, corresponding to MP4 frames 480..527, 449 GT).

Causality: a sample at frame ``t`` stacks ``[I_{t-2}, I_{t-1}, I_t]`` into the
3 input channels, so no future frame is ever seen. At ``t <= 2`` the earliest
frame within the split is repeated (still purely causal).

Regimes
  synth_only   : pure-simulation training sequences (no real SNL background)
  snl_train    : real SNL aligned frames 1..240 train / 241..295 val
  snl_plus_aug : real SNL 1..240 + real-SNL-background-injected sim sequences,
                 with synthetic share capped at <= 50% of samples
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / "runs" / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "runs" / ".matplotlib"))
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

from videosar.config import VideoSARConfig
from videosar.datasets.snl import SNLDataset
from videosar.experiment import ExperimentRunner
from videosar.metrics import BoxDetection
from videosar.tracker import ByteTrackLite

# --- frozen aligned split constants (100% annotated, zero missing-GT gaps) --
TRAIN_START, TRAIN_END = 1, 295          # SNL train+val window (1-based aligned)
VAL_START, VAL_END = 241, 295            # 55 frames (494 GT) -> validation
GUARD_GAP = 35                           # frames 296..330 discarded (>=16 + unannotated gaps)
TEST_START, TEST_END = 331, 378          # frozen blind test block (48 frames / 449 GT)
CAUSAL_SPAN = 3                          # [t-2, t-1, t]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "uncommitted"


def _snl_paths(snl_root: Path) -> List[Path]:
    frames_dir = snl_root / "frames" if (snl_root / "frames").is_dir() else snl_root
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return sorted(p for p in frames_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in exts)


def _frame_index(paths: List[Path]) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for p in paths:
        digits = "".join(ch for ch in p.stem if ch.isdigit())
        if digits:
            out[int(digits)] = p
    return out


def _read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def _causal_rgb(idx_map: Dict[int, Path], t: int, min_fid: int = 1) -> np.ndarray:
    """Stack [I_{t-2}, I_{t-1}, I_t] as 3 channels; clamp to min_fid to avoid cross-split reads."""
    frames = []
    for k in range(CAUSAL_SPAN):
        fid = max(min_fid, t - (CAUSAL_SPAN - 1 - k))
        frames.append(_read_gray(idx_map[fid]))
    h = min(f.shape[0] for f in frames)
    w = min(f.shape[1] for f in frames)
    frames = [f[:h, :w] for f in frames]
    return cv2.merge(frames)


def _write_yolo_sample(img_dir: Path, lbl_dir: Path, stem: str,
                       rgb: np.ndarray, boxes: List[BoxDetection]) -> None:
    h, w = rgb.shape[:2]
    cv2.imwrite(str(img_dir / f"{stem}.png"), rgb)
    lines = []
    for b in boxes:
        cx = (b.x1 + b.x2) * 0.5 / w
        cy = (b.y1 + b.y2) * 0.5 / h
        bw = (b.x2 - b.x1) / w
        bh = (b.y2 - b.y1) / h
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def _load_sim_seq(seq_dir: Path) -> Tuple[List[np.ndarray], List[BoxDetection]]:
    frames = sorted((seq_dir / "img1").glob("*.png"))
    imgs = [_read_gray(p) for p in frames]
    gt: List[BoxDetection] = []
    gt_path = seq_dir / "gt" / "gt.txt"
    if gt_path.exists():
        for row in csv.reader(gt_path.open(encoding="utf-8")):
            if len(row) < 6:
                continue
            try:
                fid, tid = int(row[0]), int(row[1])
                x, y, w, h = map(float, row[2:6])
            except ValueError:
                continue
            if w > 0 and h > 0:
                gt.append(BoxDetection(fid, x, y, x + w, y + h, 1.0, 0, tid))
    return imgs, gt


def _build_dataset(name: str, samples: List[Tuple[str, np.ndarray, List[BoxDetection]]],
                   root: Path, val_samples=None) -> Path:
    ds = root / name
    if ds.exists():
        shutil.rmtree(ds)
    for split_name, items in (("train", samples), ("val", val_samples or [])):
        img_dir = ds / "images" / split_name
        lbl_dir = ds / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stem, rgb, boxes in items:
            _write_yolo_sample(img_dir, lbl_dir, stem, rgb, boxes)
    yaml_path = ds / "data.yaml"
    yaml_path.write_text(
        f"path: {ds.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names:\n  0: shadow\n",
        encoding="utf-8",
    )
    return yaml_path


def _collect_sim_samples(ds_root: Path, manifest: dict, real_bg: bool,
                         max_frames: int = 400) -> List[Tuple[str, np.ndarray, List[BoxDetection]]]:
    out: List[Tuple[str, np.ndarray, List[BoxDetection]]] = []
    for rec in manifest["splits"]["id_train"]:
        if bool(rec.get("real_bg_used")) != real_bg:
            continue
        imgs, gt = _load_sim_seq(ds_root / rec["rel_path"])
        if not imgs:
            continue
        by_frame: Dict[int, List[BoxDetection]] = {}
        for b in gt:
            by_frame.setdefault(b.frame_id, []).append(b)
        for t in range(1, len(imgs) + 1):
            stack = [
                imgs[min(len(imgs) - 1, max(0, t - 1 - (CAUSAL_SPAN - 1 - k)))]
                for k in range(CAUSAL_SPAN)
            ]
            h = min(f.shape[0] for f in stack); w = min(f.shape[1] for f in stack)
            rgb = cv2.merge([f[:h, :w] for f in stack])
            stem = f"{rec['sequence_id']}_{t:04d}"
            out.append((stem, rgb, by_frame.get(t, [])))
            if len(out) >= max_frames:
                return out
    return out


def _collect_snl_samples(idx_map: Dict[int, Path], ann: Dict[int, List[BoxDetection]],
                         f_start: int, f_end: int, min_fid: int) -> List[Tuple[str, np.ndarray, List[BoxDetection]]]:
    out = []
    for t in range(f_start, f_end + 1):
        if t not in idx_map:
            continue
        rgb = _causal_rgb(idx_map, t, min_fid=min_fid)
        out.append((f"snl_{t:05d}", rgb, ann.get(t, [])))
    return out


def _train_yolo(yaml_path: Path, base_weights: str, model_yaml: Optional[str],
                epochs: int, imgsz: int, batch: int, device: str,
                seed: int, project: Path, name: str) -> Path:
    from ultralytics import YOLO

    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    if Path(base_weights).is_file() and not Path("yolo11n.pt").is_file():
        shutil.copyfile(base_weights, "yolo11n.pt")

    model = YOLO(model_yaml).load(base_weights) if model_yaml else YOLO(base_weights)
    model.train(
        data=str(yaml_path), epochs=epochs, imgsz=imgsz, batch=batch,
        device=device, seed=seed, deterministic=True,
        mosaic=0.0, close_mosaic=0, fliplr=0.5,
        project=str(project), name=name, exist_ok=True, verbose=False,
        workers=0,
    )
    best = Path(project) / name / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"Training produced no best.pt at {best}")
    return best


def _predict_and_convert(weights: Path, idx_map: Dict[int, Path],
                         f_start: int, f_end: int, imgsz: int, device: str,
                         conf: float = 0.02) -> Tuple[List[BoxDetection], float]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    dets: List[BoxDetection] = []
    times: List[float] = []
    for t in range(f_start, f_end + 1):
        if t not in idx_map:
            continue
        rgb = _causal_rgb(idx_map, t, min_fid=f_start)
        t0 = time.perf_counter()
        result = model.predict(source=rgb, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        times.append((time.perf_counter() - t0) * 1000.0)
        for box in result.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            score = float(box.conf[0])
            dets.append(BoxDetection(t, x1, y1, x2, y2, score, 0, -1))
    return dets, (float(np.mean(times)) if times else 0.0)


def main() -> int:
    p = argparse.ArgumentParser(description="SNL Sim-to-Real Route A: 3-frame causal YOLO")
    p.add_argument("--dataset-manifest", default="data/proposal_v2_snl240/dataset_manifest.json")
    p.add_argument("--snl-root", default="data/snl_v2_aligned")
    p.add_argument("--work-dir", default="runs/yolo_sim2real_aligned")
    p.add_argument("--base-weights", default="runs/snl-yolo11-p2/weights/yolo11n.pt")
    p.add_argument("--model-yaml", default=None, help="Optional YOLO architecture yaml (e.g. yolo11n_p2.yaml)")
    p.add_argument("--route-tag", default="yolo_3frame", help="Report method tag")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=736)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--conf", type=float, default=0.02)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="deliverables/snl-sim2real-deep")
    p.add_argument("--report-name", default="yolo_report.json")
    p.add_argument("--csv-name", default="yolo_contrast.csv")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-images", type=int, default=0)
    args = p.parse_args()

    work = Path(args.work_dir).resolve()
    ds_root = work / "datasets"
    ds_root.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.dataset_manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sim_root = manifest_path.parent

    snl_root = Path(args.snl_root)
    paths = _snl_paths(snl_root)
    idx_map = _frame_index(paths)
    snl_ds = SNLDataset(snl_root, split="train",
                        train_start_frame=TRAIN_START, train_end_frame=TRAIN_END,
                        guard_gap_frames=GUARD_GAP, test_end_frame=TEST_END)
    ann_abs: Dict[int, List[BoxDetection]] = {}
    for new_fid, boxes in snl_ds.sequences[0].annotations_by_frame.items():
        abs_fid = TRAIN_START + new_fid - 1
        ann_abs[abs_fid] = boxes

    print("[yolo] building three isolated datasets (aligned SNL) ...", flush=True)
    cap = args.max_images if args.max_images > 0 else 0
    synth = _collect_sim_samples(sim_root, manifest, real_bg=False, max_frames=cap or 400)
    aug = _collect_sim_samples(sim_root, manifest, real_bg=True, max_frames=cap or 400)
    snl_tr = _collect_snl_samples(idx_map, ann_abs, TRAIN_START, VAL_START - 1, min_fid=TRAIN_START)
    snl_va = _collect_snl_samples(idx_map, ann_abs, VAL_START, VAL_END, min_fid=VAL_START)
    if cap:
        snl_tr, snl_va = snl_tr[:cap], snl_va[:max(1, cap // 2)]
    print(f"[yolo] synth={len(synth)} aug={len(aug)} snl_train={len(snl_tr)} snl_val={len(snl_va)}", flush=True)

    max_syn_for_aug = min(len(aug), len(snl_tr))
    aug_capped = aug[:max_syn_for_aug]
    synth_val = synth[-max(1, len(synth) // 10):] if len(synth) > 10 else synth[-1:]
    synth_train = synth[: len(synth) - len(synth_val)]
    regimes = {
        "synth_only": (synth_train, synth_val),
        "snl_train": (snl_tr, snl_va),
        "snl_plus_aug": (snl_tr + aug_capped, snl_va),
    }

    results: Dict[str, Dict[str, object]] = {}
    cfg = VideoSARConfig(experiment_name=f"snl_sim2real_{args.route_tag}", seed=args.seed,
                         output_dir=str(Path(args.output_dir)))
    runner = ExperimentRunner(cfg, run_dir=Path(args.output_dir))
    test_gt: List[BoxDetection] = []
    test_ds = SNLDataset(snl_root, split="test",
                         train_start_frame=TRAIN_START, train_end_frame=TRAIN_END,
                         guard_gap_frames=GUARD_GAP, test_end_frame=TEST_END)
    for new_fid, boxes in test_ds.sequences[0].annotations_by_frame.items():
        abs_fid = TEST_START + new_fid - 1
        for b in boxes:
            test_gt.append(BoxDetection(abs_fid, b.x1, b.y1, b.x2, b.y2, 1.0, 0, b.track_id))
    n_test = len(test_ds.original_frame_indices)
    eval_end = TEST_START + 9 if args.smoke else TEST_END

    for regime, (train_samples, val_samples) in regimes.items():
        print(f"[yolo:{args.route_tag}] === {regime}: train={len(train_samples)} val={len(val_samples)} ===", flush=True)
        yaml_path = _build_dataset(regime, train_samples, ds_root, val_samples)
        weights = _train_yolo(yaml_path, args.base_weights, args.model_yaml, args.epochs,
                              args.imgsz, args.batch, args.device, args.seed,
                              work / "weights", regime)
        dets, avg_ms = _predict_and_convert(weights, idx_map, TEST_START, eval_end,
                                            args.imgsz, args.device, conf=args.conf)
        tracker = ByteTrackLite()
        by_frame: Dict[int, List[BoxDetection]] = {}
        for d in dets:
            by_frame.setdefault(d.frame_id, []).append(d)
        tracked: List[BoxDetection] = []
        for fid in range(TEST_START, eval_end + 1):
            tracked.extend(tracker.update(fid, by_frame.get(fid, [])))

        res = runner.evaluate_split(
            split_name=f"snl_{TEST_START}_{eval_end}_{args.route_tag}_{regime}", domain="real",
            predictions=dets, ground_truths=[g for g in test_gt if g.frame_id <= eval_end],
            num_frames=(eval_end - TEST_START + 1),
            tracked_predictions=tracked, condition_tag=regime,
            avg_frame_time_ms=avg_ms,
        )
        results[regime] = {
            "weights": str(weights), "weights_mb": round(weights.stat().st_size / 1e6, 1),
            "train_samples": len(train_samples), "epochs": args.epochs,
            "map_50": res["map_50"], "map_30": res["map_30"],
            "recall_50": res["recall_50"], "precision_50": res["precision_50"],
            "fa_per_frame": res["fa_per_frame_50"],
            "recall_at_1_fa": res["recall_at_fa_50"].get("recall_at_1_fa", 0.0),
            "mota": res["mot"]["mota"], "idf1": res["mot"]["idf1"], "hota": res["mot"]["hota"],
            "avg_frame_time_ms": avg_ms, "num_pred": res["num_pred"], "num_gt": res["num_gt"],
        }
        print(f"[yolo:{args.route_tag}] {regime}: mAP50={float(res['map_50']):.4f} "
              f"mAP30={float(res['map_30']):.4f} R@1FA={float(results[regime]['recall_at_1_fa']):.4f} "
              f"FA/frame={float(res['fa_per_frame_50']):.2f} {avg_ms:.1f}ms", flush=True)

    artifacts = runner.save_artifacts()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "route": args.route_tag, "git_commit": _git_commit(), "seed": args.seed,
        "base_weights": args.base_weights, "model_yaml": args.model_yaml,
        "epochs": args.epochs, "imgsz": args.imgsz, "conf": args.conf,
        "train_frame_range": [TRAIN_START, VAL_START - 1],
        "val_frame_range": [VAL_START, VAL_END],
        "guard_frame_range": [TRAIN_END + 1, TRAIN_END + GUARD_GAP],
        "test_frame_range": [TEST_START, eval_end], "test_num_frames": eval_end - TEST_START + 1,
        "test_num_gt": len([g for g in test_gt if g.frame_id <= eval_end]), "regimes": results,
        "map50_gain_aug_vs_snl": float(results["snl_plus_aug"]["map_50"]) - float(results["snl_train"]["map_50"]),
        "map50_gain_snl_vs_synth": float(results["snl_train"]["map_50"]) - float(results["synth_only"]["map_50"]),
        "artifacts": {k: str(v) for k, v in artifacts.items()},
    }
    (out_dir / args.report_name).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / args.csv_name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["regime", "map_50", "map_30", "recall_50", "precision_50",
                    "fa_per_frame", "recall_at_1_fa", "mota", "idf1", "hota",
                    "avg_frame_time_ms", "num_pred", "num_gt", "train_samples", "weights_mb"])
        for r, v in results.items():
            w.writerow([r, f"{float(v['map_50']):.4f}", f"{float(v['map_30']):.4f}",
                        f"{float(v['recall_50']):.4f}", f"{float(v['precision_50']):.4f}",
                        f"{float(v['fa_per_frame']):.4f}", f"{float(v['recall_at_1_fa']):.4f}",
                        f"{float(v['mota']):.4f}", f"{float(v['idf1']):.4f}",
                        f"{float(v['hota']):.4f}", f"{float(v['avg_frame_time_ms']):.1f}",
                        v["num_pred"], v["num_gt"], v["train_samples"], v["weights_mb"]])
    print(f"[yolo:{args.route_tag}] report -> {out_dir/args.report_name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
