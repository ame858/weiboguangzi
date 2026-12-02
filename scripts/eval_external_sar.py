#!/usr/bin/env python3
"""Cross-sensor real SAR evaluation on local VSDFormer & ICEYE videos.

Evaluates causal detectors on external real Video-SAR footage under strict
domain isolation:
1. ``real_blind_eval``: empty-scene false-alarm rate (FA/frame) on unlabelled
   real VSDFormer (720x720) and ICEYE (central 768x768 crop) sequences.
2. ``synthetic_ablation``: ``VideoSARSimulator`` weak-shadow injection onto
   real empty-road frames extracted from those external SAR scenes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.config import MWPConfig, RadarConfig, SimulationConfig, VideoSARConfig
from videosar.detectors import get_detector
from videosar.experiment import ExperimentRunner
from videosar.metrics import evaluate_pixel_mask_metrics
from videosar.simulation import VideoSARSimulator
from videosar.tracker import SOTrackTracker, interpolate_track_gaps


def _read_mp4_gray(path: Path, max_frames: int = 40, crop_size: int = 720) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    frames: List[np.ndarray] = []
    try:
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            h, w = gray.shape[:2]
            if h > crop_size or w > crop_size:
                y0 = max(0, (h - crop_size) // 2)
                x0 = max(0, (w - crop_size) // 2)
                gray = gray[y0 : y0 + min(crop_size, h), x0 : x0 + min(crop_size, w)]
            frames.append(gray.astype(np.float32) / 255.0)
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError(f"Video too short ({len(frames)} frames): {path}")
    return np.stack(frames, axis=0)


def _track(dets, num_frames: int):
    scores = [d.score for d in dets]
    hi = float(np.percentile(scores, 35)) if scores else 0.35
    lo = min(0.18, hi * 0.6)
    tr = SOTrackTracker(high_thresh=max(0.22, hi), low_thresh=lo, min_hits=2, min_disp_px=1.0)
    by_f = {}
    for d in dets:
        by_f.setdefault(d.frame_id, []).append(d)
    raw = []
    for fid in range(1, num_frames + 1):
        raw.extend(tr.update(fid, by_f.get(fid, [])))
    return interpolate_track_gaps(raw, max_gap=3)


def main() -> int:
    p = argparse.ArgumentParser(description="Cross-sensor real SAR empty-scene & injection benchmark")
    p.add_argument("--external-root", type=Path, default=REPO_ROOT / "runs/snl-causal-study/external-sar")
    p.add_argument("--iceye-dir", type=Path, default=None, help="Optional override directory containing *_VID.mp4 scenes.")
    p.add_argument("--max-iceye", type=int, default=2, help="Maximum ICEYE *_VID.mp4 files to benchmark.")
    p.add_argument("--skip-vsd", action="store_true", help="Evaluate only ICEYE scenes without VSDFormer.")
    p.add_argument("--detector", default="yolo11_p2_registered")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--max-frames", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "deliverables/external-sar-eval")
    args = p.parse_args()

    videos = []
    if not args.skip_vsd:
        vsd_dir = args.external_root / "vsdformer"
        for name in ("Noisy_Qatar.mp4", "Noisy_Australia.mp4", "Noisy_Rotterdam.mp4"):
            p_mp4 = vsd_dir / name
            if p_mp4.is_file():
                videos.append((f"vsd_{p_mp4.stem.lower()}", p_mp4))
    iceye_dir = args.iceye_dir if args.iceye_dir is not None else (args.external_root / "iceye-open")
    if iceye_dir.is_dir():
        for p_mp4 in sorted(iceye_dir.glob("*_VID.mp4"))[: args.max_iceye]:
            videos.append((f"iceye_{p_mp4.stem[:12].lower()}", p_mp4))

    if not videos:
        raise FileNotFoundError(f"No external SAR videos found under {args.external_root}")

    det_kwargs = {}
    if args.weights is not None:
        det_kwargs["weights_path"] = str(args.weights)
    det_main = get_detector(args.detector, **det_kwargs)
    det_base = get_detector("baseline")

    cfg = VideoSARConfig(experiment_name="external_sar_cross_domain", seed=args.seed, output_dir=str(args.output_dir))
    runner = ExperimentRunner(cfg, run_dir=args.output_dir)
    rows: List[Dict[str, object]] = []

    for scene_id, mp4_path in videos:
        frames = _read_mp4_gray(mp4_path, max_frames=args.max_frames, crop_size=720)
        n_frames = int(frames.shape[0])

        # 1. Real unlabelled scene false-alarm audit (empty_scene=True, zero NaNs)
        for tag, det in (("baseline", det_base), (args.detector, det_main)):
            t0 = time.perf_counter()
            preds = [d for fd in det.predict_sequence(frames) for d in fd]
            ms = (time.perf_counter() - t0) * 1000.0 / max(n_frames, 1)
            res = runner.evaluate_split(
                split_name=f"{scene_id}_{tag}", domain="real",
                predictions=preds, ground_truths=[], num_frames=n_frames,
                tracked_predictions=_track(preds, n_frames),
                condition_tag=f"real_unlabelled_{tag}", avg_frame_time_ms=ms,
            )
            rows.append({
                "scene": scene_id, "domain": "real", "method": tag,
                "num_frames": n_frames, "num_gt": 0, "num_pred": res["num_pred"],
                "fa_per_frame": res["fa_per_frame_50"], "map_50": res["map_50"],
                "map_30": res["map_30"], "ms_per_frame": ms,
            })

        # 2. Controlled real-background weak-shadow injection ablation (synthetic_ablation)
        bg_med = np.median(frames[: min(16, n_frames)], axis=0)
        bg_path = args.output_dir / f"_tmp_{scene_id}_bg.png"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(bg_path), np.clip(bg_med * 255.0, 0, 255).astype(np.uint8))
        sim_cfg = SimulationConfig(
            height=384, width=384, num_frames=24,
            target_scale_preset="snl_small",
            shadow_contrast_range=(0.72, 0.90),
            seed=args.seed, background_image_path=str(bg_path),
        )
        seq = VideoSARSimulator(sim_cfg, RadarConfig(), MWPConfig(enabled=False)).generate_sequence(
            sequence_id=f"inj_{scene_id}", seed=args.seed,
        )
        bg_path.unlink(missing_ok=True)

        for tag, det in (("baseline", det_base), (args.detector, det_main)):
            t0 = time.perf_counter()
            preds = [d for fd in det.predict_sequence(seq.frames) for d in fd]
            ms = (time.perf_counter() - t0) * 1000.0 / max(seq.frames.shape[0], 1)
            res = runner.evaluate_split(
                split_name=f"inj_{scene_id}_{tag}", domain="synthetic",
                predictions=preds, ground_truths=seq.ground_truths,
                num_frames=seq.frames.shape[0],
                tracked_predictions=_track(preds, seq.frames.shape[0]),
                condition_tag=f"weak_inj_{tag}", avg_frame_time_ms=ms,
            )
            rows.append({
                "scene": f"inj_{scene_id}", "domain": "synthetic", "method": tag,
                "num_frames": seq.frames.shape[0], "num_gt": res["num_gt"], "num_pred": res["num_pred"],
                "fa_per_frame": res["fa_per_frame_50"], "map_50": res["map_50"],
                "map_30": res["map_30"], "ms_per_frame": ms,
            })

    runner.save_artifacts()
    (args.output_dir / "external_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = [
        "# 跨传感器外部实测 SAR 视频评测（VSDFormer + ICEYE）",
        "",
        "| 场景 | 域 | 方法 | 帧数 | GT 框 | 预测框 | FA/帧 | mAP@0.5 | mAP@0.3 | ms/帧 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md.append(
            f"| {r['scene']} | {r['domain']} | {r['method']} | {r['num_frames']} | {r['num_gt']} | "
            f"{r['num_pred']} | {float(r['fa_per_frame']):.2f} | {float(r['map_50']):.4f} | "
            f"{float(r['map_30']):.4f} | {float(r['ms_per_frame']):.1f} |"
        )
    (args.output_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[external-sar] wrote {args.output_dir/'REPORT.md'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
