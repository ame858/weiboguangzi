#!/usr/bin/env python3
"""Publish Phase 1-3 benchmark deliverables and visual sequences to the Web UI.

Populates:
1. ``outputs/`` with the 4 standard v2.0 benchmark bundles (Phase 2 full SNL
   617..899, External SAR cross-domain, Coherent MWP ablation YOLO & baseline)
   so the Web UI v2.0 Dashboard & interactive FROC curves work out of the box.
2. ``runs/gui/`` with 3 multi-method visual comparison sequences:
   - ``snl_blind_test_617_736`` (real SNL 120-frame blind slice, 3 methods)
   - ``mwp_coherent_1khz_degraded`` (coherent_pulse 1 kHz MWP degradation)
   - ``external_iceye_6qe022_inj`` (external ICEYE weak-shadow injection)
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / "runs" / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "runs" / ".matplotlib"))
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

from videosar.config import MAPSConfig, MWPConfig, RadarConfig, SimulationConfig
from videosar.datasets.snl import SNLDataset
from videosar.detectors import YOLORegisteredTileDetector, get_detector
from videosar.metrics import BoxDetection, evaluate_detection_and_froc, evaluate_pixel_mask_metrics
from videosar.simulation import VideoSARSimulator
from videosar.tracker import ByteTrackLite, SOTrackTracker, interpolate_track_gaps

V2_ARTIFACTS = ("config.json", "metrics.json", "summary.csv", "froc_curve.csv")


def _publish_v2_outputs() -> List[Path]:
    mapping = [
        ("deliverables/external-sar-eval-rot-hr-tbd", "outputs/external_sar_rot_hr_tbd", "external_sar_rot_hr_tbd"),
        ("deliverables/external-sar-eval-rot-soft-tbd", "outputs/external_sar_rot_soft_tbd", "external_sar_rot_soft_tbd"),
        ("deliverables/external-sar-eval-rot-soft-tbd-tracked", "outputs/external_sar_rot_soft_tbd_tracked", "external_sar_rot_soft_tbd_tracked"),
        ("deliverables/external-sar-eval-rot-p2-tbd", "outputs/external_sar_rot_p2_tbd", "external_sar_rot_p2_tbd"),
        ("deliverables/mwp-coherent-ablation-rot-soft-tbd", "outputs/mwp_coherent_ablation_rot_soft_tbd", "mwp_coherent_rot_soft_tbd"),
        ("deliverables/mwp-coherent-ablation-rot-soft-tbd-tracked", "outputs/mwp_coherent_ablation_rot_soft_tbd_tracked", "mwp_coherent_rot_soft_tbd_tracked"),
        ("deliverables/maps-p2-rot-soft-tbd", "outputs/maps_p2_rot_soft_tbd", "maps_p2_rot_soft_tbd"),
        ("deliverables/maps-p2-rot-soft-tbd-tracked", "outputs/maps_p2_rot_soft_tbd_tracked", "maps_p2_rot_soft_tbd_tracked"),
        ("deliverables/snl-center-v2", "outputs/snl_center_v2_benchmark", "snl_center_v2_eval-snl"),
        ("deliverables/snl-phase2", "outputs/snl_phase2_benchmark", "snl_phase2_eval-snl"),
        ("deliverables/unet-causal-v2", "outputs/unet_causal_v2_benchmark", "unet_causal_v2_benchmark"),
        ("deliverables/spd-unet-v1", "outputs/spd_unet_v1_benchmark", "spd_unet_v1_benchmark"),
        ("deliverables/spd-unet-p3", "outputs/spd_unet_p3_benchmark", "spd_unet_p3_benchmark"),
        ("deliverables/mwp-coherent-ablation-spd", "outputs/mwp_coherent_ablation_spd", "mwp_coherent_spd_simulate"),
        ("deliverables/external-sar-eval-spd", "outputs/external_sar_cross_domain_spd", "external_sar_spd_eval"),
        ("deliverables/external-iceye-open-spd", "outputs/external_iceye_open_spd", "external_iceye_open_spd"),
        ("deliverables/external-iceye-open-yolo", "outputs/external_iceye_open_yolo", "external_iceye_open_yolo"),
        ("deliverables/maps-p2-spd", "outputs/maps_p2_spd", "maps_p2_spd_ablation"),
        ("deliverables/maps-p2-yolo", "outputs/maps_p2_yolo", "maps_p2_yolo_ablation"),
        ("deliverables/maps-p2-baseline", "outputs/maps_p2_baseline", "maps_p2_baseline_ablation"),
        ("deliverables/external-sar-eval", "outputs/external_sar_cross_domain", "external_sar_eval-snl"),
        ("deliverables/mwp-coherent-ablation-yolo", "outputs/mwp_coherent_ablation_yolo", "mwp_coherent_yolo_simulate"),
        ("deliverables/mwp-coherent-ablation-baseline", "outputs/mwp_coherent_ablation_baseline", "mwp_coherent_baseline_simulate"),
    ]
    published: List[Path] = []
    for src_rel, dst_rel, exp_name in mapping:
        src = REPO_ROOT / src_rel
        dst = REPO_ROOT / dst_rel
        if not (src / "config.json").is_file() or not (src / "metrics.json").is_file():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for fname in V2_ARTIFACTS:
            fsrc = src / fname
            if fsrc.is_file():
                shutil.copy2(fsrc, dst / fname)
        # Update experiment_name slightly for clearer UI badge if needed
        cfg_p = dst / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["experiment_name"] = exp_name
        cfg_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        published.append(dst)
    return published


def _rasterize_boxes(
    boxes_by_frame: Dict[int, Sequence[BoxDetection]],
    num_frames: int,
    height: int,
    width: int,
) -> np.ndarray:
    masks = np.zeros((num_frames, height, width), dtype=np.uint8)
    for fid in range(1, num_frames + 1):
        for b in boxes_by_frame.get(fid, ()):
            x1 = max(0, min(width - 1, int(np.floor(b.x1))))
            y1 = max(0, min(height - 1, int(np.floor(b.y1))))
            x2 = max(x1 + 1, min(width, int(np.ceil(b.x2))))
            y2 = max(y1 + 1, min(height, int(np.ceil(b.y2))))
            masks[fid - 1, y1:y2, x1:x2] = 255
    return masks


def _write_method_bundle(
    seq_dir: Path,
    method_dir_name: str,
    per_frame_preds: List[List[BoxDetection]],
    gt_by_frame: Dict[int, List[BoxDetection]],
    gt_masks: np.ndarray,
    frame_rate_hz: float = 5.0,
    raw_masks: np.ndarray | None = None,
) -> None:
    num_frames, height, width = gt_masks.shape
    out_dir = seq_dir / method_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    by_frame: Dict[int, List[BoxDetection]] = {
        idx + 1: list(fdets) for idx, fdets in enumerate(per_frame_preds)
    }
    pred_masks = (np.asarray(raw_masks) > 0).astype(np.uint8) * 255 if raw_masks is not None else _rasterize_boxes(by_frame, num_frames, height, width)
    np.save(out_dir / "predictions.npy", pred_masks)

    flat_preds = [d for fd in per_frame_preds for d in fd]
    flat_gts = [g for gts in gt_by_frame.values() for g in gts]
    det_res = evaluate_detection_and_froc(flat_preds, flat_gts, num_frames, iou_threshold=0.5)
    pix_res = evaluate_pixel_mask_metrics(pred_masks, gt_masks)

    p, r = float(det_res["precision"]), float(det_res["recall"])
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0

    # Tracks CSV + JSON for GUI track overlay (SOTrack + gap interpolation)
    scores_all = [d.score for d in flat_preds]
    hi_thr = float(np.percentile(scores_all, 35)) if scores_all else 0.35
    lo_thr = min(0.18, hi_thr * 0.6)
    tracker = SOTrackTracker(high_thresh=max(0.22, hi_thr), low_thresh=lo_thr, min_hits=2, min_disp_px=1.0)
    raw_tracked: List[BoxDetection] = []
    per_frame_hits: List[int] = []
    for fid in range(1, num_frames + 1):
        fdets = by_frame.get(fid, [])
        per_frame_hits.append(len(fdets))
        raw_tracked.extend(tracker.update(fid, fdets))
    filled = interpolate_track_gaps(raw_tracked, max_gap=3)
    tracked_by_f: Dict[int, List[BoxDetection]] = {}
    for b in filled:
        tracked_by_f.setdefault(b.frame_id, []).append(b)
    track_rows = []
    for fid in range(1, num_frames + 1):
        tr_list = tracked_by_f.get(fid, [])
        if tr_list:
            best = max(tr_list, key=lambda b: b.score)
            cx, cy = best.center_xy()
            track_rows.append([fid - 1, round((fid - 1) / frame_rate_hz, 3), round(cx, 2), round(cy, 2), "measured", int(best.track_id)])
        else:
            track_rows.append([fid - 1, round((fid - 1) / frame_rate_hz, 3), "", "", "missing", ""])

    with (out_dir / "tracks.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "x_px", "y_px", "source", "segment"])
        w.writerows(track_rows)

    (out_dir / "tracks.json").write_text(
        json.dumps({"frame_interval_s": 1.0 / frame_rate_hz, "num_frames": num_frames}, indent=2),
        encoding="utf-8",
    )
    ui_metrics = {
        "match_iou": 0.50,
        "detection": {
            "precision": p,
            "recall": r,
            "target_f1": f1,
            "iou": float(pix_res["region_iou"]),
            "false_positive_per_frame": float(det_res["fa_per_frame"]),
            "matched": int(det_res["tp"]),
            "missed": int(det_res["fn"]),
            "false_positive": int(det_res["fp"]),
            "frames": per_frame_hits,
        },
        "tracking": {
            "continuity": None,
            "location_rmse_px": None,
            "velocity_error_mps": None,
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(ui_metrics, indent=2), encoding="utf-8")
    (out_dir / "source.json").write_text(
        json.dumps({"sequence": str(seq_dir.resolve())}, indent=2),
        encoding="utf-8",
    )


def _export_sequence_with_methods(
    seq_dir: Path,
    frames_u8: np.ndarray,
    gt_by_frame: Dict[int, List[BoxDetection]],
    metadata: dict,
    detectors: List[tuple[str, object]],
    frame_rate_hz: float = 5.0,
) -> None:
    if seq_dir.exists():
        shutil.rmtree(seq_dir)
    seq_dir.mkdir(parents=True, exist_ok=True)
    n_frames, height, width = frames_u8.shape
    gt_masks = _rasterize_boxes(gt_by_frame, n_frames, height, width)

    np.save(seq_dir / "frames.npy", frames_u8.astype(np.float32))
    np.save(seq_dir / "masks.npy", gt_masks)
    (seq_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    for method_name, det in detectors:
        if hasattr(det, "predict_sequence_with_masks"):
            per_f, raw_m = det.predict_sequence_with_masks(frames_u8)
        else:
            per_f, raw_m = det.predict_sequence(frames_u8), None
        _write_method_bundle(seq_dir, method_name, per_f, gt_by_frame, gt_masks, frame_rate_hz=frame_rate_hz, raw_masks=raw_m)


def _clear_server_index_cache() -> None:
    cache_dir = Path(tempfile.gettempdir()) / "videosar-workbench"
    if cache_dir.is_dir():
        for p in cache_dir.glob("runs-index-*.json"):
            p.unlink(missing_ok=True)


def main() -> int:
    v2_only = "--v2-only" in sys.argv[1:]
    published = _publish_v2_outputs()
    print(f"[frontend] published {len(published)} v2 runs -> outputs/")
    if v2_only:
        _clear_server_index_cache()
        print("[frontend] cleared workbench index cache (--v2-only)")
        return 0

    w_aug = REPO_ROOT / "runs/snl_phase2/weights/snl_plus_aug/weights/best.pt"
    w_snl = REPO_ROOT / "runs/snl_phase2/weights/snl_train/weights/best.pt"
    spd_p3 = REPO_ROOT / "runs/spd_unet_p3/weights/spd_unet_causal.json"
    spd_json = spd_p3 if spd_p3.is_file() else (REPO_ROOT / "runs/spd_unet_v1/weights/spd_unet_causal.json")
    center_json = REPO_ROOT / "runs/snl_center_v2/weights/radar_center_causal.json"
    det_base = get_detector("baseline")
    det_center = get_detector("radar_center_causal") if center_json.is_file() else None
    det_spd = get_detector("spd_unet_causal") if spd_json.is_file() else None
    det_tracked = get_detector("yolo11_p2_tracked") if w_snl.is_file() else None
    det_aug = YOLORegisteredTileDetector(weights_path=w_aug, conf_thresh=0.05) if w_aug.is_file() else None
    det_snl = YOLORegisteredTileDetector(weights_path=w_snl, conf_thresh=0.05) if w_snl.is_file() else None

    gui_root = REPO_ROOT / "runs/gui"

    # 1. Real SNL blind test slice 617..736 (120 frames, with 30-frame warmup trimmed or direct)
    snl_root = REPO_ROOT / "data/snl_v2_aligned"
    if (snl_root / "frames").is_dir():
        ds = SNLDataset(
            snl_root, split="all",
            train_start_frame=617, train_end_frame=735,
            guard_gap_frames=0, test_end_frame=736, normalize_db=False,
        )
        frames = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in ds.sequences[0].frame_paths], axis=0)
        gt_by_f = {int(k): list(v) for k, v in ds.sequences[0].annotations_by_frame.items()}
        methods = []
        if det_center is not None:
            methods.append(("00_radar-center-causal", det_center))
        if det_spd is not None:
            methods.append(("01_spd-unet-causal", det_spd))
        if det_tracked is not None:
            methods.append(("02_yolo11s-p2-tracked", det_tracked))
        if det_aug is not None:
            methods.append(("03_yolo11s-p2-snl-plus-aug", det_aug))
        if det_snl is not None:
            methods.append(("04_yolo11s-p2-snl-train", det_snl))
        methods.append(("05_median-baseline", det_base))
        _export_sequence_with_methods(
            gui_root / "snl_blind_test_617_736",
            frames, gt_by_f,
            {"title": "SNL Eubank Gate 盲测切片 (617-736)", "domain": "real", "pixel_spacing_m": 0.25, "frame_interval_s": 0.2},
            methods,
        )
        print("[frontend] exported runs/gui/snl_blind_test_617_736")

    # 2. Coherent pulse-domain MWP 1kHz sequence
    sim_cfg = SimulationConfig(
        backend="coherent_pulse", height=256, width=256, num_frames=24,
        target_scale_preset="snl_small", seed=42000,
    )
    mwp_cfg = MWPConfig(enabled=True, laser_linewidth_hz=1.0e3, mzm_modulation_index=0.65, mzm_bias_drift_rad=0.08, optical_power_mw=4.0)
    seq_mwp = VideoSARSimulator(sim_cfg, RadarConfig(), mwp_cfg).generate_sequence("mwp_1khz_ui", seed=42000)
    gt_mwp: Dict[int, List[BoxDetection]] = {}
    for g in seq_mwp.ground_truths:
        gt_mwp.setdefault(g.frame_id, []).append(g)
    frames_mwp_u8 = np.clip(np.rint(seq_mwp.frames * 255.0), 0, 255).astype(np.uint8)
    methods_mwp = []
    if det_spd is not None:
        methods_mwp.append(("00_spd-unet-causal", det_spd))
    if det_tracked is not None:
        methods_mwp.append(("01_yolo11s-p2-tracked", det_tracked))
    if det_aug is not None:
        methods_mwp.append(("02_yolo11s-p2-snl-plus-aug", det_aug))
    methods_mwp.append(("04_median-baseline", det_base))
    _export_sequence_with_methods(
        gui_root / "mwp_coherent_1khz_degraded",
        frames_mwp_u8, gt_mwp,
        {"title": "相干脉冲域 MWP 1kHz 相噪退化演示", "domain": "synthetic", "mwp_evm_rms": seq_mwp.metadata.get("mwp_mean_evm_rms")},
        methods_mwp,
    )
    print("[frontend] exported runs/gui/mwp_coherent_1khz_degraded")

    # 2b. Ka-band MAPS multi-aperture MNIS calibrated + deghosted sequence
    maps_sim_cfg = SimulationConfig(
        backend="maps_coherent", height=256, width=256, num_frames=24,
        target_scale_preset="snl_small", seed=42000,
    )
    maps_cfg = MAPSConfig(enabled=True, nonuniformity_ratio=0.22, calibration_method="mnis", ghost_suppression=True)
    seq_maps = VideoSARSimulator(maps_sim_cfg, RadarConfig(), MWPConfig(enabled=False), maps_cfg).generate_sequence("maps_p2_ui", seed=42000)
    gt_maps: Dict[int, List[BoxDetection]] = {}
    for g in seq_maps.ground_truths:
        gt_maps.setdefault(g.frame_id, []).append(g)
    frames_maps_u8 = np.clip(np.rint(seq_maps.frames * 255.0), 0, 255).astype(np.uint8)
    _export_sequence_with_methods(
        gui_root / "maps_p2_mnis_deghost",
        frames_maps_u8, gt_maps,
        {"title": "P2 Ka频段 MAPS MNIS校准+鬼影抑制演示", "domain": "synthetic", "maps": seq_maps.metadata.get("maps")},
        methods_mwp,
    )
    print("[frontend] exported runs/gui/maps_p2_mnis_deghost")

    # 3. External ICEYE 6qe022 weak-shadow injection
    iceye_dir = REPO_ROOT / "runs/snl-causal-study/external-sar/iceye-open"
    iceye_files = sorted(iceye_dir.glob("*6QE022*_VID.mp4")) or sorted(iceye_dir.glob("*_VID.mp4"))
    if iceye_files:
        cap = cv2.VideoCapture(str(iceye_files[0]))
        ok, bgr = cap.read()
        cap.release()
        if ok:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            h, w = gray.shape[:2]
            y0, x0 = max(0, (h - 720) // 2), max(0, (w - 720) // 2)
            crop_bg = gray[y0 : y0 + 720, x0 : x0 + 720]
            bg_tmp = gui_root / "_tmp_iceye_bg.png"
            bg_tmp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(bg_tmp), crop_bg)
            ext_cfg = SimulationConfig(
                height=384, width=384, num_frames=24,
                target_scale_preset="snl_small", shadow_contrast_range=(0.72, 0.90),
                seed=42, background_image_path=str(bg_tmp),
            )
            seq_ext = VideoSARSimulator(ext_cfg, RadarConfig(), MWPConfig(enabled=False)).generate_sequence("ext_iceye_ui", seed=42)
            bg_tmp.unlink(missing_ok=True)
            gt_ext: Dict[int, List[BoxDetection]] = {}
            for g in seq_ext.ground_truths:
                gt_ext.setdefault(g.frame_id, []).append(g)
            frames_ext_u8 = np.clip(np.rint(seq_ext.frames * 255.0), 0, 255).astype(np.uint8)
            methods_ext = []
            if det_spd is not None:
                methods_ext.append(("00_spd-unet-causal", det_spd))
            if det_tracked is not None:
                methods_ext.append(("01_yolo11s-p2-tracked", det_tracked))
            if det_aug is not None:
                methods_ext.append(("02_yolo11s-p2-snl-plus-aug", det_aug))
            methods_ext.append(("04_median-baseline", det_base))
            _export_sequence_with_methods(
                gui_root / "external_iceye_6qe022_inj",
                frames_ext_u8, gt_ext,
                {"title": f"外部 ICEYE 底图弱阴影注入 ({iceye_files[0].stem})", "domain": "synthetic"},
                methods_ext,
            )
            print("[frontend] exported runs/gui/external_iceye_6qe022_inj")

    _clear_server_index_cache()
    print("[frontend] cleared workbench index cache")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
