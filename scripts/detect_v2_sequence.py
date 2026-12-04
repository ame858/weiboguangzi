#!/usr/bin/env python3
"""Run a registered v2.0 causal detector on one v2.0 sequence for workbench visual comparison.

Supports MOT-format PNG sequences (``img1/*.png`` or ``frames/*.png`` with
``masks/*.png`` and/or ``gt/gt.txt`` or ``gt.txt``) as well as ``frames.npy``.
Writes ``predictions.npy``, ``boxes.json``, ``tracks.csv``, ``tracks.json``,
``metrics.json``, and ``source.json`` into ``--output-dir``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.datasets.base import load_grayscale_frame  # noqa: E402
from videosar.datasets.vsmb import parse_mot_or_darklabel_gt  # noqa: E402
from videosar.detectors import get_detector, list_detectors  # noqa: E402
from videosar.metrics import (  # noqa: E402
    BoxDetection,
    evaluate_detection_and_froc,
    evaluate_kinematics_error,
    evaluate_mot,
    evaluate_pixel_mask_metrics,
)
from videosar.tracker import ByteTrackLite, SOTrackTracker, interpolate_track_gaps  # noqa: E402


def _rasterize_boxes(boxes_by_frame: Dict[int, List[BoxDetection]], shape: Tuple[int, int, int]) -> np.ndarray:
    n_frames, height, width = shape
    masks = np.zeros((n_frames, height, width), dtype=bool)
    for fid, dets in boxes_by_frame.items():
        t = fid - 1
        if t < 0 or t >= n_frames:
            continue
        for d in dets:
            x0 = max(0, min(width, int(np.floor(d.x1))))
            y0 = max(0, min(height, int(np.floor(d.y1))))
            x1 = max(0, min(width, int(np.ceil(d.x2))))
            y1 = max(0, min(height, int(np.ceil(d.y2))))
            if x1 > x0 and y1 > y0:
                masks[t, y0:y1, x0:x1] = True
    return masks


def load_v2_sequence_bundle(
    seq_dir: Path,
    max_frames: int = 300,
    return_start_offset: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[BoxDetection]] | Tuple[np.ndarray, Optional[np.ndarray], List[BoxDetection], int]:
    """Load frames, optional truth masks, and optional GT boxes from a v2.0 sequence."""
    root = Path(seq_dir)
    if (root / "frames.npy").is_file():
        frames = np.asarray(np.load(root / "frames.npy", allow_pickle=False), dtype=np.float32)
        masks = None
        if (root / "masks.npy").is_file():
            cand = np.load(root / "masks.npy", allow_pickle=False)
            if cand.shape == frames.shape:
                masks = cand.astype(bool)
        gt_path = root / "gt" / "gt.txt"
        if not gt_path.is_file():
            gt_path = root / "gt.txt"
        gt_map = parse_mot_or_darklabel_gt(gt_path) if gt_path.is_file() else {}
        gts = [b for fid in sorted(gt_map) for b in gt_map[fid] if 1 <= fid <= len(frames)]
        if return_start_offset:
            return frames, masks, gts, 0
        return frames, masks, gts

    img_dir = root / "img1"
    if not img_dir.is_dir():
        img_dir = root / "frames"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Unsupported sequence directory (missing img1/, frames/, or frames.npy): {root}")

    all_frame_paths = sorted(img_dir.glob("*.png"))
    if not all_frame_paths:
        all_frame_paths = sorted(img_dir.glob("*.jpg"))
    if not all_frame_paths:
        raise FileNotFoundError(f"No frame images found in {img_dir}")

    start_idx = 0
    if max_frames > 0 and len(all_frame_paths) > max_frames:
        start_idx = len(all_frame_paths) - max_frames
        frame_paths = all_frame_paths[start_idx:]
    else:
        frame_paths = all_frame_paths

    frames = np.stack([load_grayscale_frame(p, normalize_db=False) for p in frame_paths], axis=0)
    n_frames, height, width = frames.shape

    gt_path = root / "gt" / "gt.txt"
    if not gt_path.is_file():
        gt_path = root / "gt.txt"
    gt_map = parse_mot_or_darklabel_gt(gt_path) if gt_path.is_file() else {}
    remapped_gt: Dict[int, List[BoxDetection]] = {}
    for t in range(n_frames):
        orig_fid = start_idx + t + 1
        new_fid = t + 1
        if orig_fid in gt_map:
            remapped_gt[new_fid] = [
                BoxDetection(
                    frame_id=new_fid,
                    x1=b.x1,
                    y1=b.y1,
                    x2=b.x2,
                    y2=b.y2,
                    score=b.score,
                    class_id=b.class_id,
                    track_id=b.track_id,
                )
                for b in gt_map[orig_fid]
            ]
    gts = [b for fid in sorted(remapped_gt) for b in remapped_gt[fid]]

    masks = None
    masks_dir = root / "masks"
    if masks_dir.is_dir():
        all_mask_paths = sorted(masks_dir.glob("*.png"))
        if len(all_mask_paths) == len(all_frame_paths):
            mask_slice = all_mask_paths[start_idx : start_idx + n_frames]
            masks = np.stack(
                [np.asarray(Image.open(p).convert("L")) > 0 for p in mask_slice],
                axis=0,
            ).astype(bool)
    if masks is None and remapped_gt:
        masks = _rasterize_boxes(remapped_gt, (n_frames, height, width))
    if return_start_offset:
        return frames, masks, gts, start_idx
    return frames, masks, gts


def run_sequence_detection(
    seq_dir: Path,
    detector_name: str,
    output_dir: Path,
    match_iou: float = 0.5,
    max_frames: int = 300,
) -> dict:
    frames, truth_masks, ground_truths, start_idx = load_v2_sequence_bundle(
        seq_dir, max_frames=max_frames, return_start_offset=True
    )
    n_frames, height, width = frames.shape

    detector = get_detector(detector_name)
    if hasattr(detector, "predict_sequence_with_masks"):
        per_frame_dets, raw_masks = detector.predict_sequence_with_masks(frames)
        pred_masks = np.asarray(raw_masks) > 0
    else:
        per_frame_dets = detector.predict_sequence(frames)
        pred_masks = _rasterize_boxes({t + 1: per_frame_dets[t] for t in range(n_frames)}, (n_frames, height, width))
    flat_dets = [d for frame_dets in per_frame_dets for d in frame_dets]

    pred_by_frame = {t + 1: per_frame_dets[t] for t in range(n_frames)}

    scores_all = [d.score for d in flat_dets]
    hi_thr = float(np.percentile(scores_all, 35)) if scores_all else 0.35
    lo_thr = min(0.18, hi_thr * 0.6)
    tracker = SOTrackTracker(high_thresh=max(0.25, hi_thr), low_thresh=lo_thr, min_hits=2, min_disp_px=1.0)
    tracked_raw: List[BoxDetection] = []
    for fid in range(1, n_frames + 1):
        tracked_raw.extend(tracker.update(fid, pred_by_frame.get(fid, [])))
    tracked_all = interpolate_track_gaps(tracked_raw, max_gap=3)

    out = Path(output_dir)
    detect_dir = out / "detect"
    track_dir = out / "track"
    eval_dir = out / "evaluate"
    for d in (detect_dir, track_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    np.save(detect_dir / "predictions.npy", pred_masks.astype(np.uint8))
    (detect_dir / "boxes.json").write_text(
        json.dumps([
            {"frame_id": d.frame_id, "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "score": d.score}
            for d in flat_dets
        ], indent=2),
        encoding="utf-8",
    )
    receipt = {"sequence": str(seq_dir.resolve()), "detector": detector_name}
    (detect_dir / "source.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    with (track_dir / "tracks.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "time_s", "x_px", "y_px", "source", "segment"])
        for d in tracked_all:
            cx, cy = d.center_xy()
            writer.writerow([d.frame_id - 1, f"{(d.frame_id - 1) * 0.2:.3f}", f"{cx:.2f}", f"{cy:.2f}", "measured", d.track_id])
    (track_dir / "tracks.json").write_text(json.dumps({"num_tracks": len({d.track_id for d in tracked_all})}), encoding="utf-8")
    (track_dir / "source.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    det_res = evaluate_detection_and_froc(flat_dets, ground_truths, num_frames=n_frames, iou_threshold=match_iou)
    mot_res = evaluate_mot(tracked_all, ground_truths, iou_threshold=match_iou)
    tp = int(det_res["tp"])
    fp = int(det_res["fp"])
    fn = int(det_res["fn"])
    prec = float(det_res["precision"])
    rec = float(det_res["recall"])
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    iou_val = None
    px_metrics = None
    if truth_masks is not None:
        px_metrics = evaluate_pixel_mask_metrics(pred_masks, truth_masks)
        iou_val = float(px_metrics["pixel_iou"])

    vel_err_mps = None
    kin_path = Path(seq_dir) / "kinematics.csv"
    if kin_path.is_file():
        with kin_path.open("r", encoding="utf-8") as fh:
            kin_rows = []
            for r in csv.DictReader(fh):
                remapped_fid = int(float(r["frame_id"])) - int(start_idx)
                if 1 <= remapped_fid <= n_frames:
                    kin_rows.append({
                        "frame_id": remapped_fid,
                        "track_id": int(float(r["track_id"])),
                        "x_px": float(r["x_px"]),
                        "y_px": float(r["y_px"]),
                        "v_mps": float(r["v_mps"]),
                        "theta_rad": float(r["theta_rad"]),
                    })
        if kin_rows:
            meta_p = Path(seq_dir) / "meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
            kin_eval = evaluate_kinematics_error(
                tracked_all,
                kin_rows,
                pixel_spacing_m=float(meta.get("pixel_spacing_m", 0.25)),
                frame_rate_hz=float(meta.get("frame_rate_hz", 5.0)),
                method="poly2",
            )
            if kin_eval["matched_velocity_samples"] > 0:
                vel_err_mps = float(kin_eval["speed_mae_mps"])

    metrics_payload = {
        "detector": detector_name,
        "match_iou": match_iou,
        "detection": {
            "precision": prec,
            "recall": rec,
            "target_f1": f1,
            "iou": iou_val,
            "ber": float(px_metrics["ber"]) if px_metrics is not None else None,
            "false_positive_per_frame": float(det_res["fa_per_frame"]),
            "matched": tp,
            "missed": fn,
            "false_positive": fp,
            "ap": float(det_res["ap"]),
            "frames": n_frames,
        },
        "tracking": {
            "mota": float(mot_res["mota"]),
            "idf1": float(mot_res["idf1"]),
            "hota": float(mot_res["hota"]),
            "id_switches": int(mot_res["id_switches"]),
            "continuity": float(mot_res["idf1"]),
            "location_rmse_px": None,
            "velocity_error_mps": vel_err_mps,
        },
    }
    (eval_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (eval_dir / "source.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[{detector_name}] frames={n_frames} dets={len(flat_dets)} F1={f1:.3f} AP@0.5={det_res['ap']:.3f} FA/f={det_res['fa_per_frame']:.2f}")
    return metrics_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a v2.0 causal detector on one sequence.")
    parser.add_argument("--sequence-dir", required=True)
    parser.add_argument("--detector", choices=list_detectors(), default="baseline")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args()

    run_sequence_detection(
        seq_dir=Path(args.sequence_dir),
        detector_name=args.detector,
        output_dir=Path(args.output_dir),
        match_iou=args.match_iou,
        max_frames=args.max_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
