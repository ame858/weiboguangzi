#!/usr/bin/env python3
"""Phase 2: Causal Registered-Feature + Overlapping-Tile YOLO11s-P2 on full SNL (617..899).

Upgrades over Phase 0:
1. Full 899-frame aligned SNL protocol (train 1..520, val 521..600, guard 601..616,
   frozen blind test 617..899 = 283 frames).
2. Causal subpixel phase-correlation registration + multi-lag background residual
   (reusing ``videosar.snl_causal.CausalFeatures('registered')``).
3. Overlapping high-res tile training & inference (384x384 tiles, 64px overlap,
   ``imgsz=512``) with ``YOLO11s-P2`` (stride=4) + anti-drift geometric augmentation.
4. Validation-calibrated operating point (swept strictly on ``val 521..600``) +
   full threshold-free FROC evaluation on ``test 617..899``.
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
from videosar.datasets.base import clip_boxes_to_tile, compute_tile_grid
from videosar.datasets.snl import SNLDataset
from videosar.detectors import (
    YOLORegisteredTileDetector,
    compute_causal_3frame_rgb,
    compute_causal_registered_rgb,
    get_detector,
    nms_detections,
)
from videosar.experiment import ExperimentRunner
from videosar.metrics import BoxDetection, evaluate_detection_and_froc
from videosar.tracker import ByteTrackLite

# Standard v2.0 SNL protocol (full 899 aligned frames)
TRAIN_START, TRAIN_END = 1, 600
VAL_START, VAL_END = 521, 600
GUARD_GAP = 16
TEST_START, TEST_END = 617, 899


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "uncommitted"


def _snl_frame_map(snl_root: Path) -> Dict[int, Path]:
    frames_dir = snl_root / "frames" if (snl_root / "frames").is_dir() else snl_root
    out: Dict[int, Path] = {}
    for p in sorted(frames_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            digits = "".join(ch for ch in p.stem if ch.isdigit())
            if digits:
                out[int(digits)] = p
    return out


def _read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def _features_for_gray_seq(frames: np.ndarray, mode: str) -> np.ndarray:
    if mode == "3frame":
        return compute_causal_3frame_rgb(frames)
    return compute_causal_registered_rgb(frames, profile=mode)


def _write_yolo_sample(
    img_dir: Path, lbl_dir: Path, stem: str,
    rgb: np.ndarray, boxes: np.ndarray,
) -> None:
    h, w = rgb.shape[:2]
    cv2.imwrite(str(img_dir / f"{stem}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    lines = []
    for x1, y1, x2, y2 in boxes:
        bw = float(x2 - x1)
        bh = float(y2 - y1)
        if bw <= 1.0 or bh <= 1.0:
            continue
        cx = (float(x1) + float(x2)) * 0.5 / w
        cy = (float(y1) + float(y2)) * 0.5 / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def _load_sim_seq(seq_dir: Path) -> Tuple[np.ndarray, Dict[int, List[BoxDetection]]]:
    frames = sorted((seq_dir / "img1").glob("*.png"))
    arr = np.stack([_read_gray(p) for p in frames], axis=0)
    by_f: Dict[int, List[BoxDetection]] = {}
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
                by_f.setdefault(fid, []).append(BoxDetection(fid, x, y, x + w, y + h, 1.0, 0, tid))
    return arr, by_f


def _collect_sim_tiles(
    ds_root: Path,
    manifest: dict,
    real_bg: bool,
    feature_mode: str,
    max_samples: int = 800,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    out: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for rec in manifest["splits"]["id_train"]:
        if bool(rec.get("real_bg_used")) != real_bg:
            continue
        arr, by_f = _load_sim_seq(ds_root / rec["rel_path"])
        if arr.shape[0] < 2:
            continue
        rgb_seq = _features_for_gray_seq(arr, feature_mode)
        # Skip initial 6 warmup frames if enough frames exist so registered lag has context
        start_idx = 6 if arr.shape[0] > 12 else 0
        for t in range(start_idx, arr.shape[0]):
            fid = t + 1
            boxes = by_f.get(fid, [])
            box_arr = np.asarray([[b.x1, b.y1, b.x2, b.y2] for b in boxes], dtype=np.float32).reshape(-1, 4)
            out.append((f"{rec['sequence_id']}_{fid:04d}", rgb_seq[t], box_arr))
            if len(out) >= max_samples:
                return out
    return out


def _collect_snl_tiles(
    idx_map: Dict[int, Path],
    ann_abs: Dict[int, List[BoxDetection]],
    f_start: int,
    f_end: int,
    feature_mode: str,
    tile_size: int,
    tile_overlap: int,
    stride: int = 1,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    fids = [t for t in range(f_start, f_end + 1) if t in idx_map]
    arr = np.stack([_read_gray(idx_map[t]) for t in fids], axis=0)
    rgb_seq = _features_for_gray_seq(arr, feature_mode)
    _, h, w = arr.shape
    tiles = compute_tile_grid(h, w, tile_size=tile_size, overlap=tile_overlap)

    samples: List[Tuple[str, np.ndarray, np.ndarray]] = []
    # Skip first 6 frames in train split so lag-6 registration is populated cleanly
    start_pos = 6 if (stride > 1 and len(fids) > 20) else 0
    for pos in range(start_pos, len(fids), stride):
        fid = fids[pos]
        rgb = rgb_seq[pos]
        frame_boxes = ann_abs.get(fid, [])
        for t_idx, tbox in enumerate(tiles):
            x0, y0, x1, y1 = tbox
            clipped, _, _ = clip_boxes_to_tile(frame_boxes, tbox, min_visible_frac=0.35)
            samples.append((f"snl_{fid:05d}_t{t_idx}", rgb[y0:y1, x0:x1], clipped))
    return samples


def _build_yolo_dir(
    name: str,
    train_samples: List[Tuple[str, np.ndarray, np.ndarray]],
    val_samples: List[Tuple[str, np.ndarray, np.ndarray]],
    root: Path,
) -> Path:
    ds = root / name
    if ds.exists():
        shutil.rmtree(ds)
    for split_name, items in (("train", train_samples), ("val", val_samples)):
        img_dir = ds / "images" / split_name
        lbl_dir = ds / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stem, rgb, boxes in items:
            _write_yolo_sample(img_dir, lbl_dir, stem, rgb, boxes)
    yaml_path = ds / "data.yaml"
    yaml_path.write_text(
        f"path: {ds.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: moving_shadow\n",
        encoding="utf-8",
    )
    return yaml_path


def _train_yolo(
    yaml_path: Path,
    model_yaml: str,
    base_weights: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    seed: int,
    project: Path,
    name: str,
) -> Path:
    from ultralytics import YOLO

    if Path(base_weights).is_file() and not Path(Path(base_weights).name).is_file():
        shutil.copyfile(base_weights, Path(base_weights).name)

    model = YOLO(model_yaml).load(base_weights) if model_yaml else YOLO(base_weights)
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=seed,
        deterministic=True,
        cos_lr=True,
        translate=0.1,
        scale=0.25,
        fliplr=0.5,
        mosaic=0.25,
        close_mosaic=15,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        project=str(project),
        name=name,
        exist_ok=True,
        verbose=False,
        workers=0,
    )
    best = Path(project) / name / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"Training produced no best.pt at {best}")
    return best


def _calibrate_on_val(
    detector: YOLORegisteredTileDetector,
    val_frames: np.ndarray,
    val_gt: List[BoxDetection],
) -> Tuple[float, float]:
    """Select F1-maximising confidence threshold strictly on validation split."""
    raw_per_frame = detector.predict_sequence(val_frames)
    all_raw = [d for fdets in raw_per_frame for d in fdets]
    best_conf, best_f1 = 0.15, -1.0
    for conf in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        kept = [d for d in all_raw if d.score >= conf]
        res = evaluate_detection_and_froc(kept, val_gt, val_frames.shape[0], iou_threshold=0.5)
        p, r = float(res["precision"]), float(res["recall"])
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        if f1 > best_f1:
            best_f1, best_conf = f1, conf
    return best_conf, max(0.0, best_f1)


def _track_sequence(dets: List[BoxDetection], num_frames: int) -> List[BoxDetection]:
    tracker = ByteTrackLite()
    by_f: Dict[int, List[BoxDetection]] = {}
    for d in dets:
        by_f.setdefault(d.frame_id, []).append(d)
    tracked: List[BoxDetection] = []
    for fid in range(1, num_frames + 1):
        tracked.extend(tracker.update(fid, by_f.get(fid, [])))
    return tracked


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 2: Causal Registered Tile YOLO11s-P2 on full SNL")
    p.add_argument("--dataset-manifest", default="data/proposal_v2_snl520/dataset_manifest.json")
    p.add_argument("--snl-root", default="data/snl_v2_aligned")
    p.add_argument("--work-dir", default="runs/snl_phase2")
    p.add_argument("--model-yaml", default="configs/yolo11s_p2.yaml")
    p.add_argument("--base-weights", default="runs/snl-causal-study/yolo11s.pt")
    p.add_argument("--feature-mode", choices=["registered", "3frame"], default="registered")
    p.add_argument("--tile-size", type=int, default=384)
    p.add_argument("--tile-overlap", type=int, default=64)
    p.add_argument("--train-stride", type=int, default=2)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--regimes", default="synth_only,snl_train,snl_plus_aug")
    p.add_argument("--output-dir", default="deliverables/snl-phase2")
    args = p.parse_args()

    work = Path(args.work_dir).resolve()
    ds_root = work / "datasets"
    ds_root.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.dataset_manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sim_root = manifest_path.parent

    snl_root = Path(args.snl_root)
    idx_map = _snl_frame_map(snl_root)
    snl_train_ds = SNLDataset(
        snl_root, split="train",
        train_start_frame=TRAIN_START, train_end_frame=TRAIN_END,
        guard_gap_frames=GUARD_GAP, test_end_frame=TEST_END,
    )
    ann_abs: Dict[int, List[BoxDetection]] = {}
    for nf, boxes in snl_train_ds.sequences[0].annotations_by_frame.items():
        ann_abs[TRAIN_START + nf - 1] = boxes

    print(f"[phase2] collecting tiled causal '{args.feature_mode}' datasets ...", flush=True)
    snl_tr = _collect_snl_tiles(
        idx_map, ann_abs, TRAIN_START, VAL_START - 1,
        args.feature_mode, args.tile_size, args.tile_overlap, stride=args.train_stride,
    )
    snl_va = _collect_snl_tiles(
        idx_map, ann_abs, VAL_START, VAL_END,
        args.feature_mode, args.tile_size, args.tile_overlap, stride=1,
    )
    synth = _collect_sim_tiles(sim_root, manifest, real_bg=False, feature_mode=args.feature_mode, max_samples=900)
    aug = _collect_sim_tiles(sim_root, manifest, real_bg=True, feature_mode=args.feature_mode, max_samples=900)
    print(f"[phase2] tiles: synth={len(synth)} aug={len(aug)} snl_tr={len(snl_tr)} snl_va={len(snl_va)}", flush=True)

    synth_val_n = max(1, len(synth) // 10)
    aug_cap = aug[: len(snl_tr)]
    regimes_map = {
        "synth_only": (synth[:-synth_val_n], synth[-synth_val_n:]),
        "snl_train": (snl_tr, snl_va),
        "snl_plus_aug": (snl_tr + aug_cap, snl_va),
    }

    val_frames = np.stack([_read_gray(idx_map[t]) for t in range(VAL_START, VAL_END + 1)], axis=0)
    val_gt: List[BoxDetection] = []
    for pos, t in enumerate(range(VAL_START, VAL_END + 1), start=1):
        for b in ann_abs.get(t, []):
            val_gt.append(BoxDetection(pos, b.x1, b.y1, b.x2, b.y2, 1.0, 0, b.track_id))

    test_ds = SNLDataset(
        snl_root, split="test",
        train_start_frame=TRAIN_START, train_end_frame=TRAIN_END,
        guard_gap_frames=GUARD_GAP, test_end_frame=TEST_END,
    )
    test_frames = np.stack([_read_gray(p) for p in test_ds.sequences[0].frame_paths], axis=0)
    test_gt: List[BoxDetection] = [
        b for boxes in test_ds.sequences[0].annotations_by_frame.values() for b in boxes
    ]
    n_test = test_frames.shape[0]

    cfg = VideoSARConfig(experiment_name="snl_phase2_benchmark", seed=args.seed, output_dir=args.output_dir)
    runner = ExperimentRunner(cfg, run_dir=Path(args.output_dir))
    summary_rows: List[Dict[str, object]] = []

    # 1. Zero-GPU baseline reference on test 617..899
    print("[phase2] evaluating baseline on test 617..899 ...", flush=True)
    base_det = get_detector("baseline")
    t0 = time.perf_counter()
    base_preds = [d for fd in base_det.predict_sequence(test_frames) for d in fd]
    base_ms = (time.perf_counter() - t0) * 1000.0 / max(n_test, 1)
    base_res = runner.evaluate_split(
        split_name="snl_617_899_baseline", domain="real",
        predictions=base_preds, ground_truths=test_gt, num_frames=n_test,
        tracked_predictions=_track_sequence(base_preds, n_test),
        condition_tag="baseline", avg_frame_time_ms=base_ms,
    )
    summary_rows.append({
        "method": "median_diff_baseline", "regime": "untrained", "val_conf": None, "val_f1_50": None,
        "map_50": base_res["map_50"], "map_30": base_res["map_30"],
        "op_precision_50": base_res["precision_50"], "op_recall_50": base_res["recall_50"],
        "op_f1_50": (2 * base_res["precision_50"] * base_res["recall_50"] / max(base_res["precision_50"] + base_res["recall_50"], 1e-9)),
        "op_fa_per_frame": base_res["fa_per_frame_50"],
        "recall_at_1_fa": base_res["recall_at_fa_50"].get("recall_at_1_fa", 0.0),
        "mota": base_res["mot"]["mota"], "idf1": base_res["mot"]["idf1"], "hota": base_res["mot"]["hota"],
        "avg_frame_time_ms": base_ms, "num_pred_froc": base_res["num_pred"], "num_gt": base_res["num_gt"],
    })

    wanted = [r.strip() for r in args.regimes.split(",") if r.strip()]
    for regime in wanted:
        tr_s, va_s = regimes_map[regime]
        print(f"[phase2] === {regime}: train_tiles={len(tr_s)} val_tiles={len(va_s)} ===", flush=True)
        yaml_path = _build_yolo_dir(regime, tr_s, va_s, ds_root)
        best_pt = _train_yolo(
            yaml_path, args.model_yaml, args.base_weights,
            args.epochs, args.imgsz, args.batch, args.device, args.seed,
            work / "weights", regime,
        )

        # Calibrate operating conf strictly on real val (521..600) for snl regimes; default 0.15 for synth_only
        det_low = YOLORegisteredTileDetector(
            weights_path=best_pt, feature_mode=args.feature_mode,
            tile_size=args.tile_size, tile_overlap=args.tile_overlap,
            imgsz=args.imgsz, conf_thresh=0.03, nms_iou=0.45, device=args.device,
        )
        if regime == "synth_only":
            val_conf, val_f1 = 0.15, 0.0
        else:
            val_conf, val_f1 = _calibrate_on_val(det_low, val_frames, val_gt)
        print(f"[phase2] {regime} val_best_conf={val_conf:.2f} (val_f1@0.5={val_f1:.4f})", flush=True)

        # Full FROC prediction on frozen test 617..899
        t0 = time.perf_counter()
        raw_per_frame = det_low.predict_sequence(test_frames)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / max(n_test, 1)
        froc_preds = [d for fd in raw_per_frame for d in fd]
        op_preds = [d for d in froc_preds if d.score >= val_conf]

        froc_res = runner.evaluate_split(
            split_name=f"snl_617_899_{regime}_froc", domain="real",
            predictions=froc_preds, ground_truths=test_gt, num_frames=n_test,
            tracked_predictions=_track_sequence(op_preds, n_test),
            condition_tag=regime, avg_frame_time_ms=avg_ms,
        )
        op_eval = evaluate_detection_and_froc(op_preds, test_gt, n_test, iou_threshold=0.5)
        op_p, op_r = float(op_eval["precision"]), float(op_eval["recall"])
        op_f1 = (2.0 * op_p * op_r / (op_p + op_r)) if (op_p + op_r) > 0.0 else 0.0

        row = {
            "method": f"yolo11s_p2_{args.feature_mode}_tile{args.tile_size}",
            "regime": regime,
            "val_conf": val_conf,
            "val_f1_50": val_f1,
            "map_50": froc_res["map_50"],
            "map_30": froc_res["map_30"],
            "op_precision_50": op_p,
            "op_recall_50": op_r,
            "op_f1_50": op_f1,
            "op_fa_per_frame": op_eval["fa_per_frame"],
            "recall_at_1_fa": froc_res["recall_at_fa_50"].get("recall_at_1_fa", 0.0),
            "mota": froc_res["mot"]["mota"],
            "idf1": froc_res["mot"]["idf1"],
            "hota": froc_res["mot"]["hota"],
            "avg_frame_time_ms": avg_ms,
            "num_pred_froc": froc_res["num_pred"],
            "num_pred_op": op_eval["num_pred"],
            "num_gt": froc_res["num_gt"],
            "weights": str(best_pt),
        }
        summary_rows.append(row)
        print(
            f"[phase2] {regime}: mAP@0.5={float(row['map_50']):.4f} mAP@0.3={float(row['map_30']):.4f} "
            f"| op(P={op_p:.3f}, R={op_r:.3f}, F1={op_f1:.3f}, FA/f={float(row['op_fa_per_frame']):.2f}) "
            f"| R@1FA={float(row['recall_at_1_fa']):.4f} | HOTA={float(row['hota']):.3f}",
            flush=True,
        )

    artifacts = runner.save_artifacts()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "git_commit": _git_commit(),
        "seed": args.seed,
        "feature_mode": args.feature_mode,
        "tile_size": args.tile_size,
        "tile_overlap": args.tile_overlap,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "split": {
            "train": [TRAIN_START, VAL_START - 1],
            "val": [VAL_START, VAL_END],
            "guard": [TRAIN_END + 1, TRAIN_END + GUARD_GAP],
            "test": [TEST_START, TEST_END],
            "test_num_frames": n_test,
            "test_num_gt": len(test_gt),
        },
        "rows": summary_rows,
        "artifacts": {k: str(v) for k, v in artifacts.items()},
    }
    (out_dir / "phase2_report.json").write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    fields = [
        "method", "regime", "val_conf", "val_f1_50", "map_50", "map_30",
        "op_precision_50", "op_recall_50", "op_f1_50", "op_fa_per_frame",
        "recall_at_1_fa", "mota", "idf1", "hota", "avg_frame_time_ms", "num_gt",
    ]
    with (out_dir / "phase2_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: r.get(k, "") for k in fields})

    md = [
        "# Phase 2：因果配准特征 + 高分辨切块 YOLO11s-P2（SNL 617–899 标准盲测）",
        "",
        f"> git_commit: `{report_payload['git_commit']}` · seed: `{args.seed}` · feature: `{args.feature_mode}` · tile: `{args.tile_size}x{args.tile_size}` -> `imgsz={args.imgsz}`",
        "",
        "## 一、标准无泄露切分（全量 899 帧已对齐）",
        "",
        f"- **train**: `1–520`（520 帧；真实底图仅从此段提取） · **val**: `521–600`（80 帧，用于 `conf` 标定） · **guard**: `601–616`（16 帧隔离带） · **test**: `617–899`（{n_test} 帧 / {len(test_gt)} GT 框）。",
        "",
        "## 二、盲测结果汇总（Test 617–899）",
        "",
        "| 方法 | 组 | val阈值 | mAP@0.5 | mAP@0.3 | P@0.5 | R@0.5 | F1@0.5 | FA/帧 | Recall@1FA | MOTA | HOTA |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        vc = f"{r['val_conf']:.2f}" if r["val_conf"] is not None else "—"
        md.append(
            f"| {r['method']} | {r['regime']} | {vc} | {float(r['map_50']):.4f} | {float(r['map_30']):.4f} | "
            f"{float(r['op_precision_50']):.3f} | {float(r['op_recall_50']):.3f} | {float(r['op_f1_50']):.3f} | "
            f"{float(r['op_fa_per_frame']):.2f} | {float(r['recall_at_1_fa']):.4f} | "
            f"{float(r['mota']):.3f} | {float(r['hota']):.3f} |"
        )
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[phase2] report -> {out_dir/'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
