#!/usr/bin/env python3
"""Phase 2 (P2): Ka-band MAPS Multi-Aperture Sampling, Calibration, Ghost Suppression
& Downstream Video-SAR Shadow Detection / Kinematics Benchmark.

Evaluates:
1. Signal-domain Ka-band MAPS system tradeoffs (SNR loss vs AASR across nonuniformity
   & Tikhonov/DoA regularization), blind channel calibration accuracy (MNIS & L1 across
   gain/phase/time-delay mismatches), and moving-target azimuth ghost suppression (GSSR).
2. Downstream object-level Video-SAR detection (mAP@0.5, mAP@0.3, Recall@1FA, FA/frame),
   MOT tracking (HOTA), and polynomial trajectory kinematics (speed & heading MAE)
   under uncalibrated, calibrated, ghost-suppressed, and MWP-coupled conditions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / "runs" / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "runs" / ".matplotlib"))
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

from videosar.config import MAPSConfig, MWPConfig, RadarConfig, SimulationConfig, VideoSARConfig
from videosar.detectors import get_detector
from videosar.experiment import ExperimentRunner
from videosar.maps import ChannelErrors, MAPSProcessor, analyze_point_target_maps
from videosar.metrics import BoxDetection, evaluate_kinematics_error
from videosar.simulation import VideoSARSimulator
from videosar.tracker import SOTrackTracker, interpolate_track_gaps


def _measure_shadow_contrast(frames: np.ndarray, masks: np.ndarray) -> float:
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


def _run_signal_domain_benchmarks(seed: int) -> Dict[str, object]:
    """Run Ka-band MAPS system matrix, calibration, and ghost suppression checks."""
    rad = RadarConfig()
    snr_aasr_rows: List[Dict[str, float]] = []
    for nu in (0.0, 0.22, 0.35):
        for gamma in (1e-5, 1e-3, 1e-2, 1e-1):
            p = MAPSProcessor(MAPSConfig(enabled=True, nonuniformity_ratio=nu, reg_gamma=gamma), rad)
            m = p.compute_system_metrics(n_sub=86)
            snr_aasr_rows.append({
                "nonuniformity_ratio": float(nu),
                "reg_gamma": float(gamma),
                **m,
            })

    # Calibration sweep across 5 seeded error draws on point target & 256x256 SAR clutter
    cal_rows: List[Dict[str, object]] = []
    base_cfg = MAPSConfig(enabled=True, nonuniformity_ratio=0.22, reg_gamma=1e-4)
    proc = MAPSProcessor(base_cfg, rad)
    sim = VideoSARSimulator(
        SimulationConfig(backend="real_bg_injection", height=256, width=256, num_frames=4, seed=seed),
        rad,
    )
    for method in ("none", "mnis", "l1", "oracle"):
        pt_phase_errs, pt_delay_errs, pt_gain_errs, pt_pslrs, pt_ghosts = [], [], [], [], []
        cl_phase_errs, cl_delay_errs, cl_gain_errs = [], [], []
        for k in range(5):
            rng = np.random.default_rng(seed + k * 37)
            errs = proc.sample_channel_errors(rng)
            pt = analyze_point_target_maps(
                base_cfg, rad, channel_errors=errs, calibration_method=method,
                suppress_ghosts=False, noise_std=1e-3, seed=seed + k,
            )
            pt_phase_errs.append(pt["phase_rmse_rad"])
            pt_delay_errs.append(pt["delay_rmse_bins"])
            pt_gain_errs.append(pt["gain_mae"])
            pt_pslrs.append(pt["pslr_db"])
            pt_ghosts.append(pt["max_ghost_ratio_db"])

            # Extended 256x256 terrain clutter check
            base = sim._apply_static_distractors(
                sim._load_or_synthesize_background(rng),
                sim._sample_static_distractors(rng),
            )
            iq = np.sqrt(base) * np.exp(1j * rng.uniform(-np.pi, np.pi, size=base.shape))
            y_spec, _, _ = proc.forward_multichannel(iq, errors=errs, channel_noise_std=0.005, rng=rng)
            _, cal_res, _ = proc.calibrate_and_reconstruct(
                y_spec, method=method, oracle_errors=errs, suppress_ghosts=False
            )
            dp = (cal_res.estimated_phases_rad[1:] - errs.phase_errors_rad[1:] + np.pi) % (2.0 * np.pi) - np.pi
            dd = cal_res.estimated_delays_bins[1:] - errs.delay_errors_bins[1:]
            dg = cal_res.estimated_gains[1:] - errs.amplitude_gains[1:]
            cl_phase_errs.append(float(np.sqrt(np.mean(dp ** 2))))
            cl_delay_errs.append(float(np.sqrt(np.mean(dd ** 2))))
            cl_gain_errs.append(float(np.mean(np.abs(dg))))

        cal_rows.append({
            "method": method,
            "pt_phase_rmse_rad": float(np.mean(pt_phase_errs)),
            "pt_delay_rmse_bins": float(np.mean(pt_delay_errs)),
            "pt_gain_mae": float(np.mean(pt_gain_errs)),
            "pt_pslr_db": float(np.mean(pt_pslrs)),
            "pt_max_ghost_db": float(np.mean(pt_ghosts)),
            "clutter_phase_rmse_rad": float(np.mean(cl_phase_errs)),
            "clutter_delay_rmse_bins": float(np.mean(cl_delay_errs)),
            "clutter_gain_mae": float(np.mean(cl_gain_errs)),
        })

    # Moving-target ghost suppression across radial velocities
    ghost_rows: List[Dict[str, object]] = []
    for v_r in (0.6, 1.2, 2.0):
        for sg in (False, True):
            r = analyze_point_target_maps(
                base_cfg, rad, radial_velocity_mps=v_r,
                calibration_method="oracle", suppress_ghosts=sg, noise_std=1e-3, seed=seed,
            )
            ghost_rows.append({
                "radial_velocity_mps": float(v_r),
                "ghost_suppression": sg,
                "peak_error_px": abs(float(r["peak_idx"]) - float(r["target_idx"])),
                "pslr_db": float(r["pslr_db"]),
                "max_ghost_ratio_db": float(r["max_ghost_ratio_db"]),
                "ghost_clusters_detected": float(r["ghost_clusters_detected"]),
            })

    return {
        "snr_aasr_tradeoff": snr_aasr_rows,
        "channel_calibration": cal_rows,
        "moving_target_ghost": ghost_rows,
    }


def _default_detectors_list(
    detector_name: str,
    weights: Path | None,
) -> tuple[str, dict]:
    det_kwargs: dict = {}
    if detector_name == "spd_unet_causal":
        if weights is not None:
            det_kwargs["settings_path"] = str(weights)
    elif weights is not None:
        det_kwargs["weights_path"] = str(weights)
    elif detector_name == "yolo11_p2_tracked":
        default_w = REPO_ROOT / "runs/snl_phase2/weights/snl_plus_aug/weights/best.pt"
        if default_w.is_file():
            det_kwargs["weights_path"] = str(default_w)
    return detector_name, det_kwargs


def _shift_frame_det(d: BoxDetection, offset: int) -> BoxDetection:
    return BoxDetection(
        frame_id=d.frame_id + offset,
        x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
        score=d.score, class_id=d.class_id, track_id=d.track_id,
        cx=d.cx, cy=d.cy,
    )


def _short_tag(det_name: str) -> str:
    if det_name == "spd_unet_causal":
        return "spd"
    if det_name == "yolo11_p2_tracked":
        return "yolo"
    return det_name


def main() -> int:
    p = argparse.ArgumentParser(description="P2 Ka-band MAPS Video-SAR ablation benchmark")
    p.add_argument("--detector", default="spd_unet_causal")
    p.add_argument(
        "--detectors",
        nargs="+",
        default=None,
        help="Optional list of detectors to evaluate on the shared simulated MAPS arms.",
    )
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--num-seqs", type=int, default=6)
    p.add_argument("--num-frames", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "deliverables/maps-p2-spd")
    args = p.parse_args()

    print("[maps-p2] Running Ka-band MAPS signal-domain physics benchmarks...", flush=True)
    physics = _run_signal_domain_benchmarks(args.seed)

    det_names: List[str] = list(args.detectors) if args.detectors else [args.detector]
    detectors_loaded: List[tuple[str, object, Path]] = []
    for dname in det_names:
        resolved_name, det_kwargs = _default_detectors_list(
            dname, args.weights if len(det_names) == 1 else None
        )
        out_dir = (
            args.output_dir
            if len(det_names) == 1
            else (REPO_ROOT / "deliverables" / f"maps-p2-{_short_tag(resolved_name)}")
        )
        detectors_loaded.append((resolved_name, get_detector(resolved_name, **det_kwargs), out_dir))

    arms = [
        ("maps_uncalibrated_err", MAPSConfig(enabled=True, nonuniformity_ratio=0.22, calibration_method="none", ghost_suppression=False), MWPConfig(enabled=False)),
        ("maps_mnis_cal_noghost", MAPSConfig(enabled=True, nonuniformity_ratio=0.22, calibration_method="mnis", ghost_suppression=False), MWPConfig(enabled=False)),
        ("maps_l1_cal_noghost", MAPSConfig(enabled=True, nonuniformity_ratio=0.22, calibration_method="l1", ghost_suppression=False), MWPConfig(enabled=False)),
        ("maps_mnis_deghost", MAPSConfig(enabled=True, nonuniformity_ratio=0.22, calibration_method="mnis", ghost_suppression=True), MWPConfig(enabled=False)),
        ("maps_oracle_deghost", MAPSConfig(enabled=True, nonuniformity_ratio=0.22, calibration_method="oracle", ghost_suppression=True), MWPConfig(enabled=False)),
        ("maps_deghost_mwp_1khz", MAPSConfig(enabled=True, nonuniformity_ratio=0.22, calibration_method="mnis", ghost_suppression=True), MWPConfig(enabled=True, laser_linewidth_hz=1.0e3, mzm_modulation_index=0.65, mzm_bias_drift_rad=0.08, optical_power_mw=4.0)),
    ]

    rad_cfg = RadarConfig()
    runners: Dict[str, ExperimentRunner] = {}
    rows_by_det: Dict[str, List[Dict[str, object]]] = {}
    for dname, _det, out_dir in detectors_loaded:
        cfg = VideoSARConfig(
            experiment_name=f"maps_p2_{dname}",
            seed=args.seed,
            output_dir=str(out_dir),
        )
        runners[dname] = ExperimentRunner(cfg, run_dir=out_dir)
        rows_by_det[dname] = []

    for arm_name, maps_cfg, mwp_cfg in arms:
        evms: List[float] = []
        contrasts: List[float] = []
        ghost_clusters: List[float] = []
        arm_seqs = []

        for s_idx in range(args.num_seqs):
            seq_seed = args.seed * 1000 + s_idx * 97
            sim_cfg = SimulationConfig(
                backend="maps_coherent",
                height=256,
                width=256,
                num_frames=args.num_frames,
                target_scale_preset="snl_small",
                seed=seq_seed,
            )
            seq = VideoSARSimulator(sim_cfg, rad_cfg, mwp_cfg, maps_cfg).generate_sequence(
                sequence_id=f"{arm_name}_{s_idx:02d}",
                seed=seq_seed,
            )
            evms.append(float(seq.metadata.get("mwp_mean_evm_rms", 0.0)))
            contrasts.append(_measure_shadow_contrast(seq.frames, seq.shadow_masks))
            ghost_clusters.append(float(seq.metadata.get("maps", {}).get("ghost_clusters_total", 0.0)))
            arm_seqs.append((s_idx, seq))

        for dname, detector, _out_dir in detectors_loaded:
            all_preds: List[BoxDetection] = []
            all_gts: List[BoxDetection] = []
            all_tracked: List[BoxDetection] = []
            all_kin_gt: List[Dict[str, object]] = []
            frame_offset = 0

            for s_idx, seq in arm_seqs:
                per_f = detector.predict_sequence(seq.frames)
                fd_flat = [d for fd in per_f for d in fd]
                scores = [d.score for d in fd_flat]
                hi = float(np.percentile(scores, 35)) if scores else 0.35
                tr = SOTrackTracker(
                    high_thresh=max(0.22, hi),
                    low_thresh=min(0.18, hi * 0.6),
                    min_hits=2,
                    min_disp_px=1.0,
                )
                tr_raw: List[BoxDetection] = []
                for t_idx, fdets in enumerate(per_f):
                    tr_raw.extend(tr.update(t_idx + 1, fdets))
                    for d in fdets:
                        all_preds.append(_shift_frame_det(d, frame_offset))
                for d in interpolate_track_gaps(tr_raw, max_gap=3):
                    shifted = _shift_frame_det(d, frame_offset)
                    shifted.track_id = int(d.track_id) + s_idx * 1000
                    all_tracked.append(shifted)
                for g in seq.ground_truths:
                    sg = _shift_frame_det(g, frame_offset)
                    sg.track_id = int(g.track_id) + s_idx * 1000
                    all_gts.append(sg)
                for krow in seq.kinematics:
                    kr = dict(krow)
                    kr["frame_id"] = int(krow["frame_id"]) + frame_offset
                    kr["track_id"] = int(krow["track_id"]) + s_idx * 1000
                    all_kin_gt.append(kr)
                frame_offset += args.num_frames

            kin_eval = evaluate_kinematics_error(
                all_tracked,
                all_kin_gt,
                pixel_spacing_m=rad_cfg.pixel_spacing_m,
                frame_rate_hz=rad_cfg.frame_rate_hz,
                method="poly2",
            )
            res = runners[dname].evaluate_split(
                split_name=arm_name,
                domain="synthetic",
                predictions=all_preds,
                ground_truths=all_gts,
                num_frames=frame_offset,
                tracked_predictions=all_tracked,
                kinematics_metrics=kin_eval,
                condition_tag=arm_name,
            )
            row = {
                "arm": arm_name,
                "calibration": maps_cfg.calibration_method,
                "ghost_suppression": maps_cfg.ghost_suppression,
                "mwp_enabled": mwp_cfg.enabled,
                "mean_evm_rms": float(np.mean(evms)),
                "shadow_contrast": float(np.mean(contrasts)),
                "ghost_clusters_total": float(np.sum(ghost_clusters)),
                "map_50": float(res["map_50"]),
                "map_30": float(res["map_30"]),
                "recall_at_1_fa": float(res["recall_at_fa_50"].get("recall_at_1_fa", 0.0)),
                "fa_per_frame": float(res["fa_per_frame_50"]),
                "mota": float(res["mot"]["mota"]),
                "idf1": float(res["mot"]["idf1"]),
                "hota": float(res["mot"]["hota"]),
                "speed_mae_mps": float(kin_eval.get("speed_mae_mps", 0.0)),
                "heading_mae_deg": float(kin_eval.get("heading_mae_deg", 0.0)),
            }
            rows_by_det[dname].append(row)
            print(
                f"[maps-p2:{dname}] {arm_name:23s} mAP@0.5={row['map_50']:.4f} "
                f"mAP@0.3={row['map_30']:.4f} FA/f={row['fa_per_frame']:.2f} "
                f"HOTA={row['hota']:.3f} vMAE={row['speed_mae_mps']:.2f}m/s",
                flush=True,
            )

    for det_name, _detector, out_dir in detectors_loaded:
        runner = runners[det_name]
        rows = rows_by_det[det_name]
        artifacts = runner.save_artifacts()
        for key in ("config", "metrics"):
            p_art = Path(artifacts[key])
            payload = json.loads(p_art.read_text(encoding="utf-8"))
            payload["detector"] = det_name
            p_art.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "maps_p2_ablation.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        (out_dir / "maps_p2_physics.json").write_text(
            json.dumps(physics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "maps_p2_ablation.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        md: List[str] = [
            f"# P2 Ka 频段 MAPS 多孔径采样、通道校准与鬼影抑制评测报告（`{det_name}`）",
            "",
            "## 一、信号级 MAPS 系统折中、盲校准与动目标鬼影抑制",
            "",
            "### 1. 非均匀采样与正则化 DoA（SNR vs AASR）折中",
            "",
            "| 非均匀度 $\\eta$ | 正则化 $\\gamma$ | 平均条件数 $\\kappa(H)$ | SNR 损失 (dB) | AASR (dB) |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in physics["snr_aasr_tradeoff"]:
            md.append(
                f"| {r['nonuniformity_ratio']:.2f} | {r['reg_gamma']:.0e} | {r['condition_number_mean']:.3f} | "
                f"{r['snr_loss_db']:.3f} | {r['aasr_db']:.2f} |"
            )

        md.extend([
            "",
            "### 2. 通道幅相/时延盲校准精度（5 组随机误差均值）",
            "",
            "| 校准方法 | 点目标相位 RMSE (rad) | 点目标时延 RMSE (bin) | 点目标增益 MAE | 点目标 PSLR (dB) | 杂波相位 RMSE (rad) | 杂波时延 RMSE (bin) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in physics["channel_calibration"]:
            md.append(
                f"| `{r['method']}` | {r['pt_phase_rmse_rad']:.4f} | {r['pt_delay_rmse_bins']:.4f} | "
                f"{r['pt_gain_mae']:.4f} | {r['pt_pslr_db']:.2f} | {r['clutter_phase_rmse_rad']:.4f} | "
                f"{r['clutter_delay_rmse_bins']:.4f} |"
            )

        md.extend([
            "",
            "### 3. 动目标径向速度引起的方位鬼影抑制",
            "",
            "| 径向速度 $v_r$ (m/s) | 鬼影抑制 | 峰值定位误差 (px) | PSLR (dB) | 最大鬼影/主峰比 (dB) | 检测鬼影簇 |",
            "| ---: | :---: | ---: | ---: | ---: | ---: |",
        ])
        for r in physics["moving_target_ghost"]:
            md.append(
                f"| {r['radial_velocity_mps']:.1f} | {'开启' if r['ghost_suppression'] else '关闭'} | "
                f"{r['peak_error_px']:.1f} | {r['pslr_db']:.2f} | {r['max_ghost_ratio_db']:.2f} | "
                f"{r['ghost_clusters_detected']:.0f} |"
            )

        md.extend([
            "",
            f"## 二、端到端视频 SAR 阴影检测与运动反演消融（`{det_name}`，6 序列×24 帧）",
            "",
            "| 工况 | 校准 | 鬼影抑制 | MWP | 阴影对比度 | mAP@0.5 | mAP@0.3 | R@1FA | FA/帧 | HOTA | 测速 MAE (m/s) | 航向 MAE (°) |",
            "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in rows:
            md.append(
                f"| `{r['arm']}` | `{r['calibration']}` | {'Y' if r['ghost_suppression'] else 'N'} | "
                f"{'1kHz' if r['mwp_enabled'] else 'N'} | {r['shadow_contrast']:.4f} | "
                f"{r['map_50']:.4f} | {r['map_30']:.4f} | {r['recall_at_1_fa']:.4f} | "
                f"{r['fa_per_frame']:.2f} | {r['hota']:.3f} | {r['speed_mae_mps']:.2f} | {r['heading_mae_deg']:.1f} |"
            )

        (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"[maps-p2] wrote {out_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
