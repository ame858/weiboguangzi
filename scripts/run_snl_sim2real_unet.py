#!/usr/bin/env python3
"""SNL Sim-to-Real benchmark -- Route B: 5-frame causal multi-frame U-Net.

Reuses ``videosar/unet.py`` (temporal mode, ``history_frames=4`` = 5-frame
causal window). Trains three independent weight sets on the aligned SNL subset
(train 1..240, val 241..295, guard 296..330, test 331..378).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.config import VideoSARConfig
from videosar.datasets.snl import SNLDataset
from videosar.experiment import ExperimentRunner
from videosar.metrics import BoxDetection, evaluate_detection_and_froc
from videosar.tracker import ByteTrackLite

TRAIN_START, TRAIN_END = 1, 295
VAL_START, VAL_END = 241, 295
GUARD_GAP = 35
TEST_START, TEST_END = 331, 378
HISTORY_FRAMES = 4          # -> 5-frame causal window
TILE = 256
WINDOW = 5


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "uncommitted"


def _snl_index(snl_root: Path) -> Dict[int, Path]:
    frames_dir = snl_root / "frames" if (snl_root / "frames").is_dir() else snl_root
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    out: Dict[int, Path] = {}
    for p in sorted(frames_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            digits = "".join(ch for ch in p.stem if ch.isdigit())
            if digits:
                out[int(digits)] = p
    return out


def _read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32) / 255.0


def _box_mask(frame: np.ndarray, boxes: List[BoxDetection],
              local_percentile: float = 15.0) -> np.ndarray:
    mask = np.zeros(frame.shape, dtype=np.float32)
    h, w = frame.shape
    for b in boxes:
        x1 = max(0, int(np.floor(b.x1))); x2 = min(w, int(np.ceil(b.x2)))
        y1 = max(0, int(np.floor(b.y1))); y2 = min(h, int(np.ceil(b.y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        patch = frame[y1:y2, x1:x2]
        thr = float(np.percentile(patch, local_percentile))
        mask[y1:y2, x1:x2] = (patch <= thr).astype(np.float32)
    return mask


def _tile_starts(dim: int, tile: int) -> List[int]:
    if dim <= tile:
        return [0]
    starts = list(range(0, dim - tile + 1, tile))
    if starts[-1] != dim - tile:
        starts.append(dim - tile)
    return starts


def _tile_windows(frames: np.ndarray, masks: np.ndarray, tile: int = TILE):
    """Yield edge-inclusive (frames[T,tile,tile], masks[T,tile,tile]) causal windows."""
    T, H, W = frames.shape
    ys = _tile_starts(H, tile)
    xs = _tile_starts(W, tile)
    for y0 in ys:
        for x0 in xs:
            y1 = min(y0 + tile, H); x1 = min(x0 + tile, W)
            for t0 in range(0, T, WINDOW):
                t1 = min(t0 + WINDOW, T)
                if t1 - t0 < 2:
                    continue
                f = np.zeros((t1 - t0, tile, tile), np.float32)
                m = np.zeros((t1 - t0, tile, tile), np.float32)
                fh, fw = y1 - y0, x1 - x0
                f[:, :fh, :fw] = frames[t0:t1, y0:y1, x0:x1]
                m[:, :fh, :fw] = masks[t0:t1, y0:y1, x0:x1]
                yield f, m


def _collect_sim(ds_root: Path, manifest: dict, real_bg: bool, max_windows: int):
    data: List[Tuple[np.ndarray, np.ndarray]] = []
    for rec in manifest["splits"]["id_train"]:
        if bool(rec.get("real_bg_used")) != real_bg:
            continue
        seq_dir = ds_root / rec["rel_path"]
        imgs = sorted((seq_dir / "img1").glob("*.png"))
        if not imgs:
            continue
        frames = np.stack([_read_gray(p) for p in imgs], axis=0)
        masks = np.zeros_like(frames)
        mdir = seq_dir / "masks"
        for i, p in enumerate(imgs):
            mp = mdir / p.name
            if mp.exists():
                _m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if _m is not None:
                    masks[i] = (_m > 127).astype(np.float32)
        for f, m in _tile_windows(frames, masks):
            data.append((f, m))
            if len(data) >= max_windows:
                return data
    return data


def _collect_snl(idx: Dict[int, Path], ann_abs: Dict[int, List[BoxDetection]],
                 f_start: int, f_end: int, max_windows: int):
    data = []
    fids = [t for t in range(f_start, f_end + 1) if t in idx]
    for t0 in range(0, len(fids), WINDOW):
        chunk = fids[t0:t0 + WINDOW]
        if len(chunk) < 2:
            continue
        raw = np.stack([_read_gray(idx[t]) for t in chunk], axis=0)
        masks = np.stack([_box_mask(raw[i], ann_abs.get(chunk[i], []))
                          for i in range(len(chunk))], axis=0)
        for f, m in _tile_windows(raw, masks):
            data.append((f, m))
            if len(data) >= max_windows:
                return data
    return data


def _train_unet(train, val, epochs: int, seed: int, device: str, batch: int, lr: float):
    import torch
    import segmentation_models_pytorch as smp
    from videosar import unet

    model, settings = unet.fit(
        torch, smp, train, val if val else train,
        temporal=True, augment_noise=True, epochs=epochs, seed=seed, device=device,
        batch_size=batch, learning_rate=lr, history_frames=HISTORY_FRAMES,
        weight_small_shadows=True,
    )
    return model, settings


def _predict_unet(model, settings, frames: np.ndarray, device: str, batch: int = 8):
    import torch
    from videosar import unet

    feats = unet.input_features(frames, True, HISTORY_FRAMES)
    feats = unet.normalize(feats, np.array(settings["mean"], np.float32),
                           np.array(settings["std"], np.float32))
    probs = np.zeros(frames.shape, np.float32)
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(feats), batch):
            x = torch.from_numpy(feats[i:i + batch]).to(device)
            logit = unet.logits(torch, model, x, settings.get("input_scale", 1))
            p = torch.sigmoid(logit).float().cpu().numpy()
            probs[i:i + batch] = p
    return probs


def _probs_to_boxes(probs: np.ndarray, f_start: int, thresh: float,
                    min_area: int = 8, max_area: int = 1200) -> List[BoxDetection]:
    dets: List[BoxDetection] = []
    for i in range(probs.shape[0]):
        prob = probs[i]
        m = (prob >= thresh).astype(np.uint8)
        if m.max() == 0:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for lbl in range(1, n):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT]); y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH]); h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            score = float(prob[y:y + h, x:x + w][labels[y:y + h, x:x + w] == lbl].max())
            dets.append(BoxDetection(f_start + i, float(x), float(y), float(x + w), float(y + h),
                                     score, 0, -1))
    return dets


def main() -> int:
    p = argparse.ArgumentParser(description="SNL Sim-to-Real Route B: 5-frame U-Net")
    p.add_argument("--dataset-manifest", default="data/proposal_v2_snl240/dataset_manifest.json")
    p.add_argument("--snl-root", default="data/snl_v2_aligned")
    p.add_argument("--work-dir", default="runs/unet_sim2real_aligned")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-windows", type=int, default=450)
    p.add_argument("--output-dir", default="deliverables/snl-sim2real-deep")
    p.add_argument("--regimes", default="synth_only,snl_train,snl_plus_aug")
    args = p.parse_args()

    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.dataset_manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sim_root = manifest_path.parent

    snl_root = Path(args.snl_root)
    idx = _snl_index(snl_root)
    snl_ds = SNLDataset(snl_root, split="train", train_start_frame=TRAIN_START,
                        train_end_frame=TRAIN_END, guard_gap_frames=GUARD_GAP,
                        test_end_frame=TEST_END)
    ann_abs: Dict[int, List[BoxDetection]] = {}
    for nf, boxes in snl_ds.sequences[0].annotations_by_frame.items():
        ann_abs[TRAIN_START + nf - 1] = boxes

    print("[unet] collecting training data (aligned SNL, edge-inclusive tiles) ...", flush=True)
    synth = _collect_sim(sim_root, manifest, real_bg=False, max_windows=args.max_windows)
    aug = _collect_sim(sim_root, manifest, real_bg=True, max_windows=args.max_windows)
    snl_tr = _collect_snl(idx, ann_abs, TRAIN_START, VAL_START - 1, args.max_windows)
    snl_va = _collect_snl(idx, ann_abs, VAL_START, VAL_END, max(40, args.max_windows // 4))
    print(f"[unet] synth={len(synth)} aug={len(aug)} snl_tr={len(snl_tr)} snl_va={len(snl_va)}", flush=True)

    aug_capped = aug[:len(snl_tr)]
    synth_val_split = max(1, len(synth) // 8)
    plans = {
        "synth_only": (synth[:-synth_val_split] if len(synth) > synth_val_split else synth, synth[-synth_val_split:]),
        "snl_train": (snl_tr, snl_va),
        "snl_plus_aug": (snl_tr + aug_capped, snl_va),
    }
    wanted = [r.strip() for r in args.regimes.split(",") if r.strip()]

    test_ds = SNLDataset(snl_root, split="test", train_start_frame=TRAIN_START,
                         train_end_frame=TRAIN_END, guard_gap_frames=GUARD_GAP,
                         test_end_frame=TEST_END)
    test_frames = np.stack([_read_gray(idx[t]) for t in range(TEST_START, TEST_END + 1)
                            if t in idx], axis=0)
    test_gt: List[BoxDetection] = []
    for nf, boxes in test_ds.sequences[0].annotations_by_frame.items():
        for b in boxes:
            test_gt.append(BoxDetection(TEST_START + nf - 1, b.x1, b.y1, b.x2, b.y2, 1.0, 0, b.track_id))
    n_test = test_frames.shape[0]

    cfg = VideoSARConfig(experiment_name="snl_sim2real_unet", seed=args.seed,
                         output_dir=str(Path(args.output_dir)))
    runner = ExperimentRunner(cfg, run_dir=Path(args.output_dir))
    results: Dict[str, Dict[str, object]] = {}

    val_frames = np.stack([_read_gray(idx[t]) for t in range(VAL_START, VAL_END + 1)
                           if t in idx], axis=0)
    val_gt = []
    for t in range(VAL_START, VAL_END + 1):
        val_gt += ann_abs.get(t, [])

    for regime in wanted:
        train, val = plans[regime]
        if not train:
            print(f"[unet] skip {regime}: no samples", flush=True)
            continue
        print(f"[unet] === {regime}: train={len(train)} val={len(val) if val else 0} ===", flush=True)
        model, settings = _train_unet(train, val, args.epochs, args.seed, args.device, args.batch, args.lr)
        wpath = work / f"{regime}.pt"
        import torch
        torch.save({"state_dict": model.state_dict(), "settings": settings}, wpath)

        best_thr, best_f1 = 0.3, -1.0
        if regime in ("snl_train", "snl_plus_aug"):
            val_probs = _predict_unet(model, settings, val_frames, args.device)
            for thr in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65):
                d = _probs_to_boxes(val_probs, VAL_START, thr)
                r = evaluate_detection_and_froc(d, val_gt, val_frames.shape[0], iou_threshold=0.3)
                f1 = 2 * r["precision"] * r["recall"] / max(r["precision"] + r["recall"], 1e-9)
                if f1 > best_f1:
                    best_f1, best_thr = f1, thr
            print(f"[unet] {regime} val-tuned thr={best_thr} f1@0.3={best_f1:.3f}", flush=True)

        t0 = time.perf_counter()
        probs = _predict_unet(model, settings, test_frames, args.device)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / max(n_test, 1)
        dets = _probs_to_boxes(probs, TEST_START, best_thr)

        tracker = ByteTrackLite()
        by_frame: Dict[int, List[BoxDetection]] = {}
        for d in dets:
            by_frame.setdefault(d.frame_id, []).append(d)
        tracked: List[BoxDetection] = []
        for fid in range(TEST_START, TEST_END + 1):
            tracked.extend(tracker.update(fid, by_frame.get(fid, [])))

        res = runner.evaluate_split(
            split_name=f"snl_{TEST_START}_{TEST_END}_unet_{regime}", domain="real",
            predictions=dets, ground_truths=test_gt, num_frames=n_test,
            tracked_predictions=tracked, condition_tag=regime, avg_frame_time_ms=avg_ms,
        )
        results[regime] = {
            "weights": str(wpath), "weights_mb": round(wpath.stat().st_size / 1e6, 1),
            "train_windows": len(train), "epochs": args.epochs, "thresh": best_thr,
            "map_50": res["map_50"], "map_30": res["map_30"], "recall_50": res["recall_50"],
            "precision_50": res["precision_50"], "fa_per_frame": res["fa_per_frame_50"],
            "recall_at_1_fa": res["recall_at_fa_50"].get("recall_at_1_fa", 0.0),
            "mota": res["mot"]["mota"], "idf1": res["mot"]["idf1"], "hota": res["mot"]["hota"],
            "avg_frame_time_ms": avg_ms, "num_pred": res["num_pred"], "num_gt": res["num_gt"],
            "best_epoch": settings.get("best_epoch"),
        }
        print(f"[unet] {regime}: mAP50={float(res['map_50']):.4f} mAP30={float(res['map_30']):.4f} "
              f"R@1FA={float(results[regime]['recall_at_1_fa']):.4f} FA/frame={float(res['fa_per_frame_50']):.2f}",
              flush=True)

    artifacts = runner.save_artifacts()
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "route": "B_5frame_causal_unet", "git_commit": _git_commit(), "seed": args.seed,
        "epochs": args.epochs, "history_frames": HISTORY_FRAMES,
        "train_frame_range": [TRAIN_START, VAL_START - 1], "val_frame_range": [VAL_START, VAL_END],
        "guard_frame_range": [TRAIN_END + 1, TRAIN_END + GUARD_GAP],
        "test_frame_range": [TEST_START, TEST_END], "test_num_frames": n_test,
        "test_num_gt": len(test_gt),
        "snl_mask_supervision": "box-internal dark-percentile threshold (15%)",
        "regimes": results,
        "artifacts": {k: str(v) for k, v in artifacts.items()},
    }
    if "snl_train" in results and "snl_plus_aug" in results:
        report["map50_gain_aug_vs_snl"] = float(results["snl_plus_aug"]["map_50"]) - float(results["snl_train"]["map_50"])
    if "synth_only" in results and "snl_train" in results:
        report["map50_gain_snl_vs_synth"] = float(results["snl_train"]["map_50"]) - float(results["synth_only"]["map_50"])
    (out_dir / "unet_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "unet_contrast.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["regime", "map_50", "map_30", "recall_50", "precision_50", "fa_per_frame",
                    "recall_at_1_fa", "mota", "idf1", "hota", "avg_frame_time_ms", "num_pred",
                    "num_gt", "train_windows", "weights_mb", "thresh"])
        for r, v in results.items():
            w.writerow([r, f"{float(v['map_50']):.4f}", f"{float(v['map_30']):.4f}",
                        f"{float(v['recall_50']):.4f}", f"{float(v['precision_50']):.4f}",
                        f"{float(v['fa_per_frame']):.4f}", f"{float(v['recall_at_1_fa']):.4f}",
                        f"{float(v['mota']):.4f}", f"{float(v['idf1']):.4f}", f"{float(v['hota']):.4f}",
                        f"{float(v['avg_frame_time_ms']):.1f}", v["num_pred"], v["num_gt"],
                        v["train_windows"], v["weights_mb"], v["thresh"]])
    print(f"[unet] report -> {out_dir/'unet_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
