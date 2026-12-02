#!/usr/bin/env python3
"""Phase 3: Coherent Pulse-Domain Microwave Photonics (MWP) Link Degradation Ablation.

Sweeps photonic transceiver impairments (laser linewidth, MZM modulation index /
bias drift, optical power) under ``backend="coherent_pulse"`` so that MWP
phase walk and nonlinearity degrade coherent azimuth focusing before detection.
Evaluates both shadow contrast degradation and object-level FROC / Recall@1FA.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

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


def _measure_shadow_contrast(frames: np.ndarray, masks: np.ndarray) -> float:
    """Mean local shadow attenuation (background - shadow) / background across frames."""
    contrasts = []
    for t in range(frames.shape[0]):
        fg = masks[t] > 127
        bg = ~fg
        if np.any(fg) and np.any(bg):
            fg_m = float(np.mean(frames[t][fg]))
            bg_m = float(np.mean(frames[t][bg]))
            if bg_m > 1e-6:
                contrasts.append((bg_m - fg_m) / bg_m)
    return float(np.mean(contrasts)) if contrasts else 0.0


def main() -> int:
    p = argparse.ArgumentParser(description="Coherent pulse-domain MWP link ablation")
    p.add_argument("--detector", default="baseline")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--num-seqs", type=int, default=6)
    p.add_argument("--num-frames", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "deliverables/mwp-coherent-ablation")
    args = p.parse_args()

    arms = [
        ("ka_ideal_no_mwp", MWPConfig(enabled=False)),
        ("mwp_narrow_50hz", MWPConfig(enabled=True, laser_linewidth_hz=50.0, mzm_modulation_index=0.25, optical_power_mw=10.0)),
        ("mwp_mid_250hz", MWPConfig(enabled=True, laser_linewidth_hz=250.0, mzm_modulation_index=0.45, mzm_bias_drift_rad=0.04, optical_power_mw=6.0)),
        ("mwp_high_1khz", MWPConfig(enabled=True, laser_linewidth_hz=1.0e3, mzm_modulation_index=0.65, mzm_bias_drift_rad=0.08, optical_power_mw=4.0)),
        ("mwp_severe_20khz", MWPConfig(enabled=True, laser_linewidth_hz=2.0e4, mzm_modulation_index=0.85, mzm_bias_drift_rad=0.15, optical_power_mw=2.0)),
    ]

    det_kwargs = {"weights_path": str(args.weights)} if args.weights is not None else {}
    detector = get_detector(args.detector, **det_kwargs)

    cfg = VideoSARConfig(
        experiment_name="coherent_mwp_ablation",
        seed=args.seed,
        output_dir=str(args.output_dir),
    )
    runner = ExperimentRunner(cfg, run_dir=args.output_dir)
    rows: List[Dict[str, object]] = []

    for arm_name, mwp_cfg in arms:
        evms: List[float] = []
        contrasts: List[float] = []
        all_preds = []
        all_gts = []
        all_tracked = []
        frame_offset = 0

        for s_idx in range(args.num_seqs):
            seq_seed = args.seed * 1000 + s_idx * 97
            sim_cfg = SimulationConfig(
                backend="coherent_pulse",
                height=256,
                width=256,
                num_frames=args.num_frames,
                target_scale_preset="snl_small",
                seed=seq_seed,
            )
            seq = VideoSARSimulator(sim_cfg, RadarConfig(), mwp_cfg).generate_sequence(
                sequence_id=f"{arm_name}_{s_idx:02d}", seed=seq_seed,
            )
            evms.append(float(seq.metadata.get("mwp_mean_evm_rms", 0.0)))
            contrasts.append(_measure_shadow_contrast(seq.frames, seq.shadow_masks))

            per_f = detector.predict_sequence(seq.frames)
            fd_flat = [d for fd in per_f for d in fd]
            scores = [d.score for d in fd_flat]
            hi = float(np.percentile(scores, 35)) if scores else 0.35
            tr = SOTrackTracker(high_thresh=max(0.22, hi), low_thresh=min(0.18, hi * 0.6), min_hits=2, min_disp_px=1.0)
            tr_raw = []
            for t_idx, fdets in enumerate(per_f):
                tr_raw.extend(tr.update(t_idx + 1, fdets))
                for d in fdets:
                    all_preds.append(type(d)(d.frame_id + frame_offset, d.x1, d.y1, d.x2, d.y2, d.score, d.class_id, d.track_id, d.cx, d.cy))
            for d in interpolate_track_gaps(tr_raw, max_gap=3):
                all_tracked.append(type(d)(d.frame_id + frame_offset, d.x1, d.y1, d.x2, d.y2, d.score, d.class_id, d.track_id, d.cx, d.cy))
            for g in seq.ground_truths:
                all_gts.append(type(g)(g.frame_id + frame_offset, g.x1, g.y1, g.x2, g.y2, g.score, g.class_id, g.track_id))
            frame_offset += args.num_frames

        res = runner.evaluate_split(
            split_name=arm_name, domain="synthetic",
            predictions=all_preds, ground_truths=all_gts,
            num_frames=frame_offset, tracked_predictions=all_tracked,
            condition_tag=arm_name,
        )
        rows.append({
            "arm": arm_name,
            "linewidth_hz": mwp_cfg.laser_linewidth_hz if mwp_cfg.enabled else 0.0,
            "mzm_index": mwp_cfg.mzm_modulation_index if mwp_cfg.enabled else 0.0,
            "mean_evm_rms": float(np.mean(evms)),
            "shadow_contrast": float(np.mean(contrasts)),
            "map_50": float(res["map_50"]),
            "map_30": float(res["map_30"]),
            "recall_at_1_fa": float(res["recall_at_fa_50"].get("recall_at_1_fa", 0.0)),
            "fa_per_frame": float(res["fa_per_frame_50"]),
            "hota": float(res["mot"]["hota"]),
        })
        print(
            f"[mwp-ablation] {arm_name}: evm={rows[-1]['mean_evm_rms']:.4f} "
            f"contrast={rows[-1]['shadow_contrast']:.4f} mAP50={rows[-1]['map_50']:.4f} "
            f"R@1FA={rows[-1]['recall_at_1_fa']:.4f}",
            flush=True,
        )

    runner.save_artifacts()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "mwp_ablation.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (args.output_dir / "mwp_ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    md = [
        "# 相干脉冲域微波光子（MWP）链路退化消融报告",
        "",
        f"> 仿真后端：`coherent_pulse`（慢时间脉冲域施加线宽相噪 / MZM 非线性 / 散粒噪声后再行方位聚焦） · 检测器：`{args.detector}`",
        "",
        "| 工况 | 激光线宽 (Hz) | MZM 调制深度 | 实测 EVM | 阴影对比度 | mAP@0.5 | mAP@0.3 | Recall@1FA | FA/帧 | HOTA |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md.append(
            f"| {r['arm']} | {r['linewidth_hz']:.0f} | {r['mzm_index']:.2f} | {r['mean_evm_rms']:.4f} | "
            f"{r['shadow_contrast']:.4f} | {r['map_50']:.4f} | {r['map_30']:.4f} | "
            f"{r['recall_at_1_fa']:.4f} | {r['fa_per_frame']:.2f} | {r['hota']:.3f} |"
        )
    (args.output_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[mwp-ablation] wrote {args.output_dir/'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
