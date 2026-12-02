#!/usr/bin/env python3
"""Train & benchmark 8-channel Causal Registered SPD-UNet + SOTrack + Polynomial Kinematics.

Architecture & Method (per Module 3 & 4 of Video-SAR Shadow Survey):
- Strictly causal subpixel registration + multi-interval diffs (1, 3, 5)
  + causal 15-frame q75 background deficit + local ring contrasts (3x9, 5x15)
  + local 25x25 z-score deficit.
- Space-to-Depth (SPD-Conv) lossless downsampling encoder-decoder with
  Focal + Dice mask loss + multi-target Gaussian CenterNet heatmap supervision.
- Training includes foreground tiles AND hard-negative static-shadow tiles
  so static distractors and clutter false alarms are explicitly suppressed.
- Strict leakage-free protocol:
  * Real SNL train: frames 1..520 (stats fitted on train only)
  * Real SNL val:   frames 521..600 (threshold calibration)
  * Guard gap:      frames 601..616 (excluded)
  * Real SNL test:  frames 617..899 (283 frames / 1415 GT, blind)
  * Synthetic train/val/test: proposal_v2_snl520 id_train / id_val / id_test
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from hashlib import sha256
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.config import VideoSARConfig
from videosar.datasets.base import compute_tile_grid
from videosar.datasets.snl import SNLDataset
from videosar.datasets.vsmb import parse_mot_or_darklabel_gt
from videosar.detectors import CausalTrackConfirmFilter
from videosar.experiment import ExperimentRunner
from videosar.metrics import (
    BoxDetection,
    evaluate_detection_and_froc,
    evaluate_kinematics_error,
    evaluate_pixel_mask_metrics,
)
from videosar.spd_seg import (
    FEATURE_CHANNELS,
    build_spd_shadow_model,
    compute_channel_stats,
    decode_spd_outputs,
    extract_causal_multiscale_features,
    make_box_supervision_targets,
    make_center_and_wh_targets,
    normalize_features,
    spd_loss,
)
from videosar.tracker import SOTrackTracker, interpolate_track_gaps

TRAIN_START, TRAIN_END = 1, 600
VAL_START, VAL_END = 521, 600
GUARD_GAP = 16
TEST_START, TEST_END = 617, 899
TILE = 256


def _read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32) / 255.0


def _snl_frame_map(snl_root: Path) -> Dict[int, Path]:
    frames_dir = snl_root / "frames" if (snl_root / "frames").is_dir() else snl_root
    out: Dict[int, Path] = {}
    for p in sorted(frames_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            digits = "".join(ch for ch in p.stem if ch.isdigit())
            if digits:
                out[int(digits)] = p
    return out


def _boxes_to_ellipses(shape: Tuple[int, int], boxes: List[BoxDetection]) -> np.ndarray:
    """Rasterize GT boxes as inscribed ellipses for crisp pixel shadow masks."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    for b in boxes:
        cx = 0.5 * (b.x1 + b.x2)
        cy = 0.5 * (b.y1 + b.y2)
        rx = max(1.5, 0.48 * (b.x2 - b.x1))
        ry = max(1.5, 0.48 * (b.y2 - b.y1))
        cv2.ellipse(
            mask,
            (int(round(cx)), int(round(cy))),
            (max(1, int(round(rx))), max(1, int(round(ry)))),
            0.0, 0.0, 360.0, 1.0, -1,
        )
    return mask


def _boxes_to_rects(shape: Tuple[int, int], boxes: List[BoxDetection]) -> np.ndarray:
    """Rasterize full GT boxes for CenterNet WH size target extraction."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    for b in boxes:
        x0 = max(0, min(w - 1, int(np.floor(b.x1))))
        y0 = max(0, min(h - 1, int(np.floor(b.y1))))
        x1 = max(x0 + 1, min(w, int(np.ceil(b.x2))))
        y1 = max(y0 + 1, min(h, int(np.ceil(b.y2))))
        mask[y0:y1, x0:x1] = 1.0
    return mask


def _read_kinematics_csv(path: Path) -> List[Dict[str, object]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append({
                "frame_id": int(float(row["frame_id"])),
                "track_id": int(float(row["track_id"])),
                "x_px": float(row["x_px"]),
                "y_px": float(row["y_px"]),
                "v_mps": float(row["v_mps"]),
                "theta_rad": float(row["theta_rad"]),
            })
    return rows


def _clip_boxes_to_tile(
    boxes: List[BoxDetection], x0: int, y0: int, x1: int, y1: int, min_vis_px: float = 2.0
) -> List[BoxDetection]:
    out: List[BoxDetection] = []
    for b in boxes:
        cx1 = max(float(b.x1), float(x0)) - float(x0)
        cy1 = max(float(b.y1), float(y0)) - float(y0)
        cx2 = min(float(b.x2), float(x1)) - float(x0)
        cy2 = min(float(b.y2), float(y1)) - float(y0)
        if (cx2 - cx1) >= min_vis_px and (cy2 - cy1) >= min_vis_px:
            out.append(
                BoxDetection(
                    frame_id=b.frame_id,
                    x1=cx1, y1=cy1, x2=cx2, y2=cy2,
                    score=1.0, class_id=b.class_id, track_id=b.track_id,
                )
            )
    return out


def _collect_snl_feature_tiles(
    frames: np.ndarray,
    ann_per_idx: Sequence[List[BoxDetection]],
    *,
    stride_t: int,
    max_fg_tiles: int,
    max_bg_tiles: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal cycle-registered features on the block, then extract exact per-box targets."""
    feats = extract_causal_multiscale_features(frames, register=True)
    _, _, h, w = feats.shape
    tiles = compute_tile_grid(h, w, tile_size=TILE, overlap=64) if (h > TILE or w > TILE) else [(0, 0, w, h)]
    fg_items, bg_items = [], []
    zero_m = np.zeros((TILE, TILE), dtype=np.float32)
    zero_2 = np.zeros((2, TILE, TILE), dtype=np.float32)

    for t in range(5, len(frames), stride_t):
        frame_boxes = ann_per_idx[t]
        for x0, y0, x1, y1 in tiles:
            fh, fw = y1 - y0, x1 - x0
            f_sub = feats[t, :, y0:y1, x0:x1]
            if fh < TILE or fw < TILE:
                fp = np.zeros((FEATURE_CHANNELS, TILE, TILE), dtype=np.float32)
                fp[:, :fh, :fw] = f_sub
            else:
                fp = f_sub

            tile_boxes = _clip_boxes_to_tile(frame_boxes, x0, y0, x1, y1)
            if tile_boxes:
                m_b, c_b, wh_b, off_b = make_box_supervision_targets((TILE, TILE), [tile_boxes])
                fg_items.append((fp, m_b[0], c_b[0], wh_b[0], off_b[0]))
            else:
                # Only treat as pure hard-negative if NO full box touches the tile edge either
                raw_touch = any(
                    float(b.x2) > x0 and float(b.x1) < x1 and float(b.y2) > y0 and float(b.y1) < y1
                    for b in frame_boxes
                )
                if not raw_touch:
                    bg_items.append((fp, zero_m, zero_m, zero_2, zero_2))

    if len(fg_items) > max_fg_tiles:
        idx = rng.choice(len(fg_items), size=max_fg_tiles, replace=False)
        fg_items = [fg_items[i] for i in idx]
    if len(bg_items) > max_bg_tiles:
        idx = rng.choice(len(bg_items), size=max_bg_tiles, replace=False)
        bg_items = [bg_items[i] for i in idx]

    items = fg_items + bg_items
    return (
        np.stack([it[0] for it in items], axis=0),
        np.stack([it[1] for it in items], axis=0),
        np.stack([it[2] for it in items], axis=0),
        np.stack([it[3] for it in items], axis=0),
        np.stack([it[4] for it in items], axis=0),
    )


def _collect_sim_feature_tiles(
    sim_root: Path,
    manifest: dict,
    split_name: str,
    max_seq: int,
    stride_t: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ms, cs, whs, offs = [], [], [], [], []
    for rec in manifest["splits"].get(split_name, [])[:max_seq]:
        seq_dir = sim_root / rec["rel_path"]
        imgs = sorted((seq_dir / "img1").glob("*.png"))
        if len(imgs) < 6:
            continue
        frames = np.stack([_read_gray(p) for p in imgs], axis=0)
        feats = extract_causal_multiscale_features(frames, register=True)
        gt_m = parse_mot_or_darklabel_gt(seq_dir / "gt" / "gt.txt")
        h, w = frames.shape[1:]
        t_indices = list(range(3, len(imgs), stride_t))
        boxes_seq = [gt_m.get(t + 1, []) for t in t_indices]
        m_arr, c_arr, wh_arr, off_arr = make_box_supervision_targets((h, w), boxes_seq)
        for k, t in enumerate(t_indices):
            xs.append(feats[t])
            ms.append(m_arr[k])
            cs.append(c_arr[k])
            whs.append(wh_arr[k])
            offs.append(off_arr[k])
    return (
        np.stack(xs, axis=0),
        np.stack(ms, axis=0),
        np.stack(cs, axis=0),
        np.stack(whs, axis=0),
        np.stack(offs, axis=0),
    )


def _collect_mwp_coherent_tiles(
    *,
    num_seqs: int = 16,
    num_frames: int = 18,
    stride_t: int = 2,
    seed_base: int = 9000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly disjoint coherent-pulse MWP sequences with per-box targets."""
    from videosar.config import MWPConfig, RadarConfig, SimulationConfig
    from videosar.simulation import VideoSARSimulator

    mwp_arms = [
        MWPConfig(enabled=False),
        MWPConfig(enabled=True, laser_linewidth_hz=120.0, mzm_modulation_index=0.35, optical_power_mw=8.0),
        MWPConfig(enabled=True, laser_linewidth_hz=1.0e3, mzm_modulation_index=0.65, mzm_bias_drift_rad=0.08, optical_power_mw=4.0),
        MWPConfig(enabled=True, laser_linewidth_hz=1.5e4, mzm_modulation_index=0.80, mzm_bias_drift_rad=0.12, optical_power_mw=2.5),
    ]
    xs, ms, cs, whs, offs = [], [], [], [], []
    for idx in range(num_seqs):
        s = seed_base + idx * 31
        sim_cfg = SimulationConfig(
            backend="coherent_pulse", height=256, width=256, num_frames=num_frames,
            target_scale_preset="snl_small", seed=s,
        )
        mwp_cfg = mwp_arms[idx % len(mwp_arms)]
        seq = VideoSARSimulator(sim_cfg, RadarConfig(), mwp_cfg).generate_sequence(f"mwp_tr_{idx:02d}", seed=s)
        feats = extract_causal_multiscale_features(seq.frames, register=True)
        gt_by_f: Dict[int, List[BoxDetection]] = {}
        for g in seq.ground_truths:
            gt_by_f.setdefault(g.frame_id, []).append(g)
        t_indices = list(range(3, num_frames, stride_t))
        boxes_seq = [gt_by_f.get(t + 1, []) for t in t_indices]
        m_arr, c_arr, wh_arr, off_arr = make_box_supervision_targets((256, 256), boxes_seq)
        for k, t in enumerate(t_indices):
            xs.append(feats[t])
            ms.append(m_arr[k])
            cs.append(c_arr[k])
            whs.append(wh_arr[k])
            offs.append(off_arr[k])
    return (
        np.stack(xs, axis=0),
        np.stack(ms, axis=0),
        np.stack(cs, axis=0),
        np.stack(whs, axis=0),
        np.stack(offs, axis=0),
    )


def _collect_disjoint_iceye_tiles(
    external_root: Path,
    *,
    stride_t: int = 3,
    seed: int = 9500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample hard-negative empty real ICEYE clips + synthetic weak injections ONLY from non-test ICEYE IDs.

    Strictly excludes ``6MC5KR`` and ``6QE022`` (reserved blind for ``eval_external_sar.py``)
    and all VSDFormer scenes.
    """
    from videosar.config import MWPConfig, RadarConfig, SimulationConfig
    from videosar.simulation import VideoSARSimulator

    iceye_dir = external_root / "iceye-open"
    if not iceye_dir.is_dir():
        return (
            np.zeros((0, FEATURE_CHANNELS, TILE, TILE), dtype=np.float32),
            np.zeros((0, TILE, TILE), dtype=np.float32),
            np.zeros((0, TILE, TILE), dtype=np.float32),
            np.zeros((0, 2, TILE, TILE), dtype=np.float32),
            np.zeros((0, 2, TILE, TILE), dtype=np.float32),
        )

    train_prefixes = ("ICEYE_9G3MZC", "ICEYE_9XJ64F", "ICEYE_GCVEE1")
    mp4s = [p for p in sorted(iceye_dir.glob("*_VID.mp4")) if any(p.name.startswith(pref) for pref in train_prefixes)]
    xs, ms, cs, whs, offs = [], [], [], [], []
    zero_tile = np.zeros((TILE, TILE), dtype=np.float32)
    zero_2 = np.zeros((2, TILE, TILE), dtype=np.float32)

    for idx, p_mp4 in enumerate(mp4s):
        cap = cv2.VideoCapture(str(p_mp4))
        frames = []
        while len(frames) < 20:
            ok, bgr = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            h, w = gray.shape[:2]
            y0 = max(0, (h - 512) // 2)
            x0 = max(0, (w - 512) // 2)
            crop = gray[y0 : y0 + min(512, h), x0 : x0 + min(512, w)]
            frames.append(crop.astype(np.float32) / 255.0)
        cap.release()
        if len(frames) < 8:
            continue
        arr = np.stack(frames, axis=0)
        feats = extract_causal_multiscale_features(arr, register=True)
        _, _, ch, cw = feats.shape
        cy0, cx0 = max(0, (ch - TILE) // 2), max(0, (cw - TILE) // 2)
        for t in range(4, len(arr), stride_t):
            xs.append(feats[t, :, cy0 : cy0 + TILE, cx0 : cx0 + TILE])
            ms.append(zero_tile)
            cs.append(zero_tile)
            whs.append(zero_2)
            offs.append(zero_2)

        bg_med = np.median(arr[:12], axis=0)
        bg_tmp = external_root / f"_tmp_p3_iceye_{idx}.png"
        cv2.imwrite(str(bg_tmp), np.clip(bg_med * 255.0, 0, 255).astype(np.uint8))
        sim_cfg = SimulationConfig(
            height=TILE, width=TILE, num_frames=18,
            target_scale_preset="snl_small", shadow_contrast_range=(0.72, 0.90),
            seed=seed + idx * 17, background_image_path=str(bg_tmp),
        )
        seq = VideoSARSimulator(sim_cfg, RadarConfig(), MWPConfig(enabled=False)).generate_sequence(
            f"iceye_tr_{idx}", seed=seed + idx * 17,
        )
        bg_tmp.unlink(missing_ok=True)
        s_feats = extract_causal_multiscale_features(seq.frames, register=True)
        gt_by_f: Dict[int, List[BoxDetection]] = {}
        for g in seq.ground_truths:
            gt_by_f.setdefault(g.frame_id, []).append(g)
        t_indices = list(range(3, 18, stride_t))
        boxes_seq = [gt_by_f.get(t + 1, []) for t in t_indices]
        m_arr, c_arr, wh_arr, off_arr = make_box_supervision_targets((TILE, TILE), boxes_seq)
        for k, t in enumerate(t_indices):
            xs.append(s_feats[t])
            ms.append(m_arr[k])
            cs.append(c_arr[k])
            whs.append(wh_arr[k])
            offs.append(off_arr[k])

    if not xs:
        return (
            np.zeros((0, FEATURE_CHANNELS, TILE, TILE), dtype=np.float32),
            np.zeros((0, TILE, TILE), dtype=np.float32),
            np.zeros((0, TILE, TILE), dtype=np.float32),
            np.zeros((0, 2, TILE, TILE), dtype=np.float32),
            np.zeros((0, 2, TILE, TILE), dtype=np.float32),
        )
    return (
        np.stack(xs, axis=0),
        np.stack(ms, axis=0),
        np.stack(cs, axis=0),
        np.stack(whs, axis=0),
        np.stack(offs, axis=0),
    )


def _predict_sequence_probs(
    torch_mod,
    model,
    settings: dict,
    frames: np.ndarray,
    device: str,
    batch_size: int = 8,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    import torch.nn.functional as F

    feats = extract_causal_multiscale_features(
        frames,
        register=bool(settings.get("register", True)),
        bg_window=int(settings.get("bg_window", 15)),
        lags=tuple(settings.get("lags", (1, 3, 5))),
    )
    feats_n = normalize_features(feats, settings["mean"], settings["std"])
    n_frames, _, h, w = feats_n.shape
    m_probs = np.zeros((n_frames, h, w), dtype=np.float32)
    c_probs = np.zeros((n_frames, h, w), dtype=np.float32)
    wh_out = np.zeros((n_frames, 2, h, w), dtype=np.float32) if bool(settings.get("box_wh_head", False)) else None
    off_out = np.zeros((n_frames, 2, h, w), dtype=np.float32) if bool(settings.get("offset_head", False)) else None
    eff_bs = min(batch_size, 2) if max(h, w) > 384 else batch_size
    use_amp = str(device).startswith("cuda")
    model.eval()
    with torch_mod.inference_mode():
        for i in range(0, n_frames, eff_bs):
            xb = torch_mod.from_numpy(feats_n[i : i + eff_bs]).to(device)
            with torch_mod.amp.autocast("cuda", enabled=use_amp):
                out = model(xb)
            m_probs[i : i + eff_bs] = out[:, 0].sigmoid().float().cpu().numpy()
            if out.shape[1] >= 2:
                c_probs[i : i + eff_bs] = out[:, 1].sigmoid().float().cpu().numpy()
            if wh_out is not None and out.shape[1] >= 4:
                wh_out[i : i + eff_bs] = (F.softplus(out[:, 2:4]) + 1.0).float().cpu().numpy()
            if off_out is not None and out.shape[1] >= 6:
                off_out[i : i + eff_bs] = (4.0 * torch_mod.tanh(out[:, 4:6])).float().cpu().numpy()
    return m_probs, c_probs, wh_out, off_out


def _confirm_motion(per_frame_dets: List[List[BoxDetection]], high_thr: float, low_thr: float) -> List[List[BoxDetection]]:
    tf = CausalTrackConfirmFilter(
        high_conf=high_thr, low_conf=low_thr, min_hits=2, min_disp_px=1.2, max_dist_px=16.0,
    )
    return [tf.update(t + 1, fd) for t, fd in enumerate(per_frame_dets)]


def _sotrack(per_frame_dets: List[List[BoxDetection]], high_thr: float, low_thr: float) -> List[BoxDetection]:
    tr = SOTrackTracker(
        high_thresh=high_thr,
        low_thresh=low_thr,
        match_iou_thresh=0.15,
        max_dist_px=16.0,
        max_age=6,
        min_hits=2,
        min_disp_px=1.5,
    )
    raw: List[BoxDetection] = []
    for fid, fd in enumerate(per_frame_dets, start=1):
        raw.extend(tr.update(fid, fd))
    return interpolate_track_gaps(raw, max_gap=3)


def main() -> int:
    p = argparse.ArgumentParser(description="Train & evaluate 8-ch Causal SPD-UNet")
    p.add_argument("--snl-root", default="data/snl_v2_aligned")
    p.add_argument("--dataset-manifest", default="data/proposal_v2_snl520/dataset_manifest.json")
    p.add_argument("--work-dir", default="runs/spd_unet_v1")
    p.add_argument("--output-dir", default="deliverables/spd-unet-v1")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--p3-multidomain", action="store_true", help="Include coherent_pulse MWP & disjoint ICEYE clutter/injection clips in train/val.")
    p.add_argument("--external-root", default="runs/snl-causal-study/external-sar")
    p.add_argument("--eval-only", action="store_true", help="Skip training and calibrate/evaluate existing checkpoint in --work-dir.")
    args = p.parse_args()

    import torch

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    snl_root = Path(args.snl_root)
    idx_map = _snl_frame_map(snl_root)
    snl_tr_ds = SNLDataset(
        snl_root, split="train",
        train_start_frame=TRAIN_START, train_end_frame=TRAIN_END,
        guard_gap_frames=GUARD_GAP, test_end_frame=TEST_END,
    )
    ann_abs: Dict[int, List[BoxDetection]] = {
        TRAIN_START + nf - 1: boxes for nf, boxes in snl_tr_ds.sequences[0].annotations_by_frame.items()
    }

    manifest_path = Path(args.dataset_manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sim_root = manifest_path.parent

    w_dir = Path(args.work_dir) / "weights"
    w_dir.mkdir(parents=True, exist_ok=True)
    pt_path = w_dir / "spd_unet_causal.pt"
    json_path = w_dir / "spd_unet_causal.json"

    val_fids = [t for t in range(VAL_START, VAL_END + 1) if t in idx_map]
    val_frames = np.stack([_read_gray(idx_map[t]) for t in val_fids], axis=0)

    if args.eval_only:
        from videosar.spd_seg import load_spd_checkpoint

        settings = json.loads(json_path.read_text(encoding="utf-8"))
        model = load_spd_checkpoint(pt_path, settings, device=args.device)
        n_params = int(settings.get("trainable_parameters", sum(p_.numel() for p_ in model.parameters())))
        best_epoch = int(settings.get("best_epoch", 0))
        train_s = 0.0
    else:
        print("[spd-unet] building causal cycle-registered multi-interval train/val tiles ...", flush=True)
        snl_tr_fids = [t for t in range(TRAIN_START, VAL_START) if t in idx_map]
        snl_tr_frames = np.stack([_read_gray(idx_map[t]) for t in snl_tr_fids], axis=0)
        snl_tr_ann = [ann_abs.get(t, []) for t in snl_tr_fids]
        x_snl_tr, y_snl_tr, c_snl_tr, wh_snl_tr, off_snl_tr = _collect_snl_feature_tiles(
            snl_tr_frames, snl_tr_ann, stride_t=1, max_fg_tiles=1150, max_bg_tiles=650, rng=rng,
        )

        val_ann = [ann_abs.get(t, []) for t in val_fids]
        x_snl_va, y_snl_va, c_snl_va, wh_snl_va, off_snl_va = _collect_snl_feature_tiles(
            val_frames, val_ann, stride_t=2, max_fg_tiles=220, max_bg_tiles=120, rng=rng,
        )

        x_sim_tr, y_sim_tr, c_sim_tr, wh_sim_tr, off_sim_tr = _collect_sim_feature_tiles(
            sim_root, manifest, "id_train", max_seq=36, stride_t=2
        )
        x_sim_va, y_sim_va, c_sim_va, wh_sim_va, off_sim_va = _collect_sim_feature_tiles(
            sim_root, manifest, "id_val", max_seq=8, stride_t=3
        )

        # Track which training tiles come from isotropic domains (eligible for D4 90-deg swap)
        x_tr_parts = [x_snl_tr, x_sim_tr]
        y_tr_parts = [y_snl_tr, y_sim_tr]
        c_tr_parts = [c_snl_tr, c_sim_tr]
        wh_tr_parts = [wh_snl_tr, wh_sim_tr]
        off_tr_parts = [off_snl_tr, off_sim_tr]
        iso_parts = [np.zeros(len(x_snl_tr), dtype=bool), np.ones(len(x_sim_tr), dtype=bool)]

        x_va_parts = [x_snl_va, x_sim_va]
        y_va_parts = [y_snl_va, y_sim_va]
        c_va_parts = [c_snl_va, c_sim_va]
        wh_va_parts = [wh_snl_va, wh_sim_va]
        off_va_parts = [off_snl_va, off_sim_va]

        if args.p3_multidomain:
            print("[spd-unet] P3 multidomain: adding coherent_pulse MWP + disjoint ICEYE hard-neg/injection clips ...", flush=True)
            xm_tr, ym_tr, cm_tr, whm_tr, offm_tr = _collect_mwp_coherent_tiles(
                num_seqs=16, num_frames=18, stride_t=2, seed_base=9000
            )
            xm_va, ym_va, cm_va, whm_va, offm_va = _collect_mwp_coherent_tiles(
                num_seqs=4, num_frames=18, stride_t=3, seed_base=9700
            )
            xi_tr, yi_tr, ci_tr, whi_tr, offi_tr = _collect_disjoint_iceye_tiles(
                Path(args.external_root), stride_t=3, seed=9500
            )
            x_tr_parts.extend([xm_tr, xi_tr])
            y_tr_parts.extend([ym_tr, yi_tr])
            c_tr_parts.extend([cm_tr, ci_tr])
            wh_tr_parts.extend([whm_tr, whi_tr])
            off_tr_parts.extend([offm_tr, offi_tr])
            iso_parts.extend([np.ones(len(xm_tr), dtype=bool), np.ones(len(xi_tr), dtype=bool)])

            x_va_parts.append(xm_va)
            y_va_parts.append(ym_va)
            c_va_parts.append(cm_va)
            wh_va_parts.append(whm_va)
            off_va_parts.append(offm_va)
            print(f"[spd-unet] P3 extra tiles: mwp_tr={len(xm_tr)} mwp_va={len(xm_va)} iceye_tr={len(xi_tr)}", flush=True)

        x_tr = np.concatenate(x_tr_parts, axis=0)
        y_tr = np.concatenate(y_tr_parts, axis=0)
        c_tr = np.concatenate(c_tr_parts, axis=0)
        wh_tr = np.concatenate(wh_tr_parts, axis=0)
        off_tr = np.concatenate(off_tr_parts, axis=0)
        iso_tr = np.concatenate(iso_parts, axis=0)

        x_va = np.concatenate(x_va_parts, axis=0)
        y_va = np.concatenate(y_va_parts, axis=0)
        c_va = np.concatenate(c_va_parts, axis=0)
        wh_va = np.concatenate(wh_va_parts, axis=0)
        off_va = np.concatenate(off_va_parts, axis=0)
        print(
            f"[spd-unet] tiles: snl_tr={len(x_snl_tr)} sim_tr={len(x_sim_tr)} | "
            f"snl_va={len(x_snl_va)} sim_va={len(x_sim_va)}",
            flush=True,
        )

        # Strictly train-only normalization statistics (in-place float32 normalization to save RAM)
        mean, std = compute_channel_stats([x_tr])
        m_b = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1, 1)
        s_b = np.maximum(np.asarray(std, dtype=np.float32).reshape(1, -1, 1, 1), 1e-5)
        x_tr -= m_b
        x_tr /= s_b
        x_va -= m_b
        x_va /= s_b
        x_tr_n = torch.from_numpy(x_tr)
        x_va_n = torch.from_numpy(x_va)
        y_tr_t = torch.from_numpy(y_tr)
        y_va_t = torch.from_numpy(y_va)
        c_tr_t = torch.from_numpy(c_tr)
        c_va_t = torch.from_numpy(c_va)
        wh_tr_t = torch.from_numpy(wh_tr)
        wh_va_t = torch.from_numpy(wh_va)
        off_tr_t = torch.from_numpy(off_tr)
        off_va_t = torch.from_numpy(off_va)
        iso_tr_t = torch.from_numpy(iso_tr)

        model = build_spd_shadow_model(
            in_channels=FEATURE_CHANNELS, base_ch=32, center_head=True, box_wh_head=True, offset_head=True
        ).to(args.device)
        n_params = sum(par.numel() for par in model.parameters() if par.requires_grad)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=8e-5)
        use_amp = args.device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        t0 = time.perf_counter()
        best_val = float("inf")
        best_epoch = 0
        best_state = None
        for ep in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(x_tr_n))
            tr_loss = 0.0
            for i in range(0, len(order), args.batch):
                idx = order[i : i + args.batch]
                xb = x_tr_n[idx].to(args.device)
                yb = y_tr_t[idx].to(args.device)
                cb = c_tr_t[idx].to(args.device)
                wb = wh_tr_t[idx].to(args.device)
                ob = off_tr_t[idx].to(args.device)
                ib = iso_tr_t[idx].to(args.device)
                if rng.random() < 0.5:
                    xb, yb, cb = xb.flip(-1), yb.flip(-1), cb.flip(-1)
                    wb = wb.flip(-1)
                    ob = ob.flip(-1).clone()
                    ob[:, 0] = -ob[:, 0]
                if rng.random() < 0.5:
                    xb, yb, cb = xb.flip(-2), yb.flip(-2), cb.flip(-2)
                    wb = wb.flip(-2)
                    ob = ob.flip(-2).clone()
                    ob[:, 1] = -ob[:, 1]
                # 90-degree spatial swap on isotropic synthetic tiles closes horizontal vs vertical car gap
                if bool(ib.any()) and rng.random() < 0.5:
                    sw = ib
                    xb_s = xb[sw].transpose(-2, -1)
                    yb_s = yb[sw].transpose(-2, -1)
                    cb_s = cb[sw].transpose(-2, -1)
                    wb_s = wb[sw].transpose(-2, -1)[:, [1, 0]]
                    ob_s = ob[sw].transpose(-2, -1)[:, [1, 0]]
                    xb, yb, cb, wb, ob = xb.clone(), yb.clone(), cb.clone(), wb.clone(), ob.clone()
                    xb[sw], yb[sw], cb[sw], wb[sw], ob[sw] = xb_s, yb_s, cb_s, wb_s, ob_s

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(xb)
                    loss = spd_loss(out, yb, cb, wb, ob)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.detach()) * len(idx)

            model.eval()
            va_loss = 0.0
            with torch.inference_mode():
                for i in range(0, len(x_va_n), args.batch):
                    xb = x_va_n[i : i + args.batch].to(args.device)
                    yb = y_va_t[i : i + args.batch].to(args.device)
                    cb = c_va_t[i : i + args.batch].to(args.device)
                    wb = wh_va_t[i : i + args.batch].to(args.device)
                    ob = off_va_t[i : i + args.batch].to(args.device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        va_loss += float(spd_loss(model(xb), yb, cb, wb, ob)) * len(xb)
            tr_loss /= max(len(x_tr_n), 1)
            va_loss /= max(len(x_va_n), 1)
            scheduler.step()
            if va_loss < best_val - 1e-4:
                best_val = va_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep % 5 == 0 or ep == 1 or ep == best_epoch:
                print(f"[spd-unet] ep {ep:02d}/{args.epochs} train={tr_loss:.4f} val={va_loss:.4f} (best={best_epoch})", flush=True)
            if ep - best_epoch >= 10:
                break

        train_s = time.perf_counter() - t0
        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()

        settings = {
            "format_version": 3,
            "architecture": "SPDShadowNet",
            "in_channels": FEATURE_CHANNELS,
            "base_ch": 32,
            "center_head": True,
            "box_wh_head": True,
            "offset_head": True,
            "register": True,
            "bg_window": 15,
            "lags": [1, 3, 6],
            "mean": mean.tolist(),
            "std": std.tolist(),
            "best_epoch": best_epoch,
            "trainable_parameters": int(n_params),
        }
        torch.save(model.state_dict(), pt_path)
        settings["path"] = pt_path.name
        settings["weight_sha256"] = sha256(pt_path.read_bytes()).hexdigest()

        del x_tr, y_tr, c_tr, wh_tr, off_tr, iso_tr
        del x_va, y_va, c_va, wh_va, off_va
        del x_tr_n, x_va_n, y_tr_t, y_va_t, c_tr_t, c_va_t, wh_tr_t, wh_va_t, off_tr_t, off_va_t, iso_tr_t
        del x_tr_parts, y_tr_parts, c_tr_parts, wh_tr_parts, off_tr_parts, iso_parts
        del x_va_parts, y_va_parts, c_va_parts, wh_va_parts, off_va_parts
        gc.collect()

    # Calibrate operating thresholds strictly on val splits
    val_gt = [
        BoxDetection(pos, b.x1, b.y1, b.x2, b.y2, 1.0, 0, b.track_id)
        for pos, t in enumerate(val_fids, start=1)
        for b in ann_abs.get(t, [])
    ]
    val_mp, val_cp, val_wh, val_off = _predict_sequence_probs(torch, model, settings, val_frames, args.device)
    best_snl_thr, best_snl_cthr, best_snl_f1 = 0.35, 0.16, -1.0
    for thr in (0.25, 0.30, 0.35, 0.42, 0.50):
        for cthr in (0.12, 0.16, 0.22, 0.28, 0.34):
            fdets, _ = decode_spd_outputs(
                val_mp, val_cp, box_wh=val_wh, box_offsets=val_off,
                mask_thresh=thr, center_thresh=cthr, min_area=8, require_center=True,
            )
            fdets_c = _confirm_motion(fdets, high_thr=min(0.88, max(0.50, thr + 0.08)), low_thr=min(thr, cthr))
            dets = [d for fd in fdets_c for d in fd]
            res = evaluate_detection_and_froc(dets, val_gt, len(val_frames), iou_threshold=0.5)
            pv, rv = float(res["precision"]), float(res["recall"])
            f1v = (2 * pv * rv / (pv + rv)) if (pv + rv) > 0 else 0.0
            if f1v > best_snl_f1:
                best_snl_f1, best_snl_thr, best_snl_cthr = f1v, thr, cthr

    sim_val_bundles = []
    for rec in manifest["splits"].get("id_val", [])[:4]:
        seq_dir = sim_root / rec["rel_path"]
        imgs = sorted((seq_dir / "img1").glob("*.png"))
        fr = np.stack([_read_gray(p_img) for p_img in imgs], axis=0)
        gt_m = parse_mot_or_darklabel_gt(seq_dir / "gt" / "gt.txt")
        gt_f = [b for bs in gt_m.values() for b in bs]
        mp, cp, wh_v, off_v = _predict_sequence_probs(torch, model, settings, fr, args.device)
        sim_val_bundles.append((mp, cp, wh_v, off_v, gt_f, len(imgs)))

    best_sim_thr, best_sim_cthr, best_sim_f1 = 0.50, 0.30, -1.0
    for thr in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        for cthr in (0.22, 0.28, 0.35, 0.42):
            all_d, all_g, tot_f = [], [], 0
            for mp, cp, wh_v, off_v, gf, nf in sim_val_bundles:
                fdets, _ = decode_spd_outputs(
                    mp, cp, box_wh=wh_v, box_offsets=off_v,
                    mask_thresh=thr, center_thresh=cthr, min_area=10, require_center=True,
                )
                fdets_c = _confirm_motion(fdets, high_thr=min(0.88, max(0.52, thr + 0.08)), low_thr=min(thr, cthr))
                for fd in fdets_c:
                    for d in fd:
                        all_d.append(BoxDetection(d.frame_id + tot_f, d.x1, d.y1, d.x2, d.y2, d.score, 0, -1, d.cx, d.cy))
                for g in gf:
                    all_g.append(BoxDetection(g.frame_id + tot_f, g.x1, g.y1, g.x2, g.y2, 1.0, 0, g.track_id))
                tot_f += nf
            res = evaluate_detection_and_froc(all_d, all_g, tot_f, iou_threshold=0.5)
            pv, rv = float(res["precision"]), float(res["recall"])
            f1v = (2 * pv * rv / (pv + rv)) if (pv + rv) > 0 else 0.0
            if f1v > best_sim_f1:
                best_sim_f1, best_sim_thr, best_sim_cthr = f1v, thr, cthr

    settings["val_snl_threshold"] = best_snl_thr
    settings["val_snl_center_threshold"] = best_snl_cthr
    settings["val_sim_threshold"] = best_sim_thr
    settings["val_sim_center_threshold"] = best_sim_cthr
    settings["default_threshold"] = round(0.5 * (best_snl_thr + best_sim_thr), 2)
    settings["center_threshold"] = round(0.5 * (best_snl_cthr + best_sim_cthr), 2)
    json_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(
        f"[spd-unet] params={n_params / 1e6:.2f}M train={train_s:.1f}s (best_ep={best_epoch}) | "
        f"val_snl=({best_snl_thr:.2f},{best_snl_cthr:.2f},F1={best_snl_f1:.3f}) | "
        f"val_sim=({best_sim_thr:.2f},{best_sim_cthr:.2f},F1={best_sim_f1:.3f})",
        flush=True,
    )

    # Evaluate cleanly on isolated blind tests
    cfg = VideoSARConfig(experiment_name="spd_unet_v1_benchmark", seed=args.seed, output_dir=args.output_dir)
    runner = ExperimentRunner(cfg, run_dir=Path(args.output_dir))

    test_ds = SNLDataset(
        snl_root, split="test",
        train_start_frame=TRAIN_START, train_end_frame=TRAIN_END,
        guard_gap_frames=GUARD_GAP, test_end_frame=TEST_END,
    )
    test_frames = np.stack([_read_gray(p_img) for p_img in test_ds.sequences[0].frame_paths], axis=0)
    test_gt = [b for boxes in test_ds.sequences[0].annotations_by_frame.values() for b in boxes]
    gt_ell = np.stack([_boxes_to_ellipses(test_frames.shape[1:], test_ds.sequences[0].annotations_by_frame.get(fid, [])) for fid in range(1, len(test_frames) + 1)], axis=0) > 0.5

    t1 = time.perf_counter()
    test_mp, test_cp, test_wh, test_off = _predict_sequence_probs(torch, model, settings, test_frames, args.device)
    avg_ms = (time.perf_counter() - t1) * 1000.0 / max(len(test_frames), 1)

    low_fdets, _ = decode_spd_outputs(
        test_mp, test_cp, box_wh=test_wh, box_offsets=test_off,
        mask_thresh=0.25, center_thresh=0.16, min_area=8, require_center=True,
    )
    op_fdets_raw, op_pmasks = decode_spd_outputs(
        test_mp, test_cp, box_wh=test_wh, box_offsets=test_off,
        mask_thresh=best_snl_thr, center_thresh=best_snl_cthr, min_area=8, require_center=True,
    )
    op_fdets = _confirm_motion(op_fdets_raw, high_thr=min(0.88, max(0.50, best_snl_thr + 0.08)), low_thr=min(best_snl_thr, best_snl_cthr))
    froc_dets = [d for fd in low_fdets for d in fd]
    op_dets = [d for fd in op_fdets for d in fd]
    snl_px = evaluate_pixel_mask_metrics(op_pmasks, gt_ell)
    snl_tracked = _sotrack(low_fdets, high_thr=best_snl_thr, low_thr=max(0.20, best_snl_thr * 0.55))
    snl_res = runner.evaluate_split(
        split_name="snl_617_899_spd_unet", domain="real",
        predictions=froc_dets, ground_truths=test_gt, num_frames=len(test_frames),
        tracked_predictions=snl_tracked,
        condition_tag=f"spd_unet_cycle_thr{best_snl_thr:.2f}",
        avg_frame_time_ms=avg_ms,
        pixel_metrics=snl_px,
    )
    snl_op_eval = evaluate_detection_and_froc(op_dets, test_gt, len(test_frames), iou_threshold=0.5)
    snl_op30 = evaluate_detection_and_froc(op_dets, test_gt, len(test_frames), iou_threshold=0.3)
    snl_f1 = (2 * snl_op_eval["precision"] * snl_op_eval["recall"] / max(snl_op_eval["precision"] + snl_op_eval["recall"], 1e-9))

    # Evaluate synthetic proposal_v2 id_test + pixel BER + sliding-window polynomial kinematics
    sim_froc, sim_op, sim_gts, sim_tracked = [], [], [], []
    sim_pm_list, sim_gm_list = [], []
    kin_poly_acc, kin_diff_acc = [], []
    tot_f = 0
    for rec in manifest["splits"].get("id_test", [])[:8]:
        seq_dir = sim_root / rec["rel_path"]
        imgs = sorted((seq_dir / "img1").glob("*.png"))
        fr = np.stack([_read_gray(p_img) for p_img in imgs], axis=0)
        gt_m = parse_mot_or_darklabel_gt(seq_dir / "gt" / "gt.txt")
        mp, cp, wh_t, off_t = _predict_sequence_probs(torch, model, settings, fr, args.device)
        lfd, _ = decode_spd_outputs(
            mp, cp, box_wh=wh_t, box_offsets=off_t,
            mask_thresh=0.25, center_thresh=0.16, min_area=10, require_center=True,
        )
        ofd_raw, opm = decode_spd_outputs(
            mp, cp, box_wh=wh_t, box_offsets=off_t,
            mask_thresh=best_sim_thr, center_thresh=best_sim_cthr, min_area=10, require_center=True,
        )
        ofd = _confirm_motion(ofd_raw, high_thr=min(0.88, max(0.58, best_sim_thr + 0.10)), low_thr=min(best_sim_thr, best_sim_cthr))
        tr_seq = _sotrack(lfd, high_thr=best_sim_thr, low_thr=max(0.22, best_sim_thr * 0.55))

        for fd in lfd:
            for d in fd:
                sim_froc.append(BoxDetection(d.frame_id + tot_f, d.x1, d.y1, d.x2, d.y2, d.score, 0, -1, d.cx, d.cy))
        for fd in ofd:
            for d in fd:
                sim_op.append(BoxDetection(d.frame_id + tot_f, d.x1, d.y1, d.x2, d.y2, d.score, 0, -1, d.cx, d.cy))
        for d in tr_seq:
            sim_tracked.append(BoxDetection(d.frame_id + tot_f, d.x1, d.y1, d.x2, d.y2, d.score, 0, d.track_id + tot_f * 100, d.cx, d.cy))
        for bs in gt_m.values():
            for g in bs:
                sim_gts.append(BoxDetection(g.frame_id + tot_f, g.x1, g.y1, g.x2, g.y2, 1.0, 0, g.track_id + tot_f * 100))

        mdir = seq_dir / "masks"
        gm = np.stack([
            (cv2.imread(str(mdir / imgs[k].name), cv2.IMREAD_GRAYSCALE) > 127)
            for k in range(len(imgs))
        ], axis=0)
        sim_pm_list.append(opm > 0)
        sim_gm_list.append(gm)

        kin_rows = [r for r in _read_kinematics_csv(seq_dir / "kinematics.csv") if float(r["v_mps"]) > 0.05]
        if kin_rows:
            meta = json.loads((seq_dir / "meta.json").read_text(encoding="utf-8")) if (seq_dir / "meta.json").is_file() else {}
            ps = float(meta.get("pixel_spacing_m", 0.25))
            fps = float(meta.get("frame_rate_hz", 5.0))
            kp = evaluate_kinematics_error(tr_seq, kin_rows, pixel_spacing_m=ps, frame_rate_hz=fps, method="poly2")
            kd = evaluate_kinematics_error(tr_seq, kin_rows, pixel_spacing_m=ps, frame_rate_hz=fps, method="diff")
            if kp["matched_velocity_samples"] > 0:
                kin_poly_acc.append(kp)
                kin_diff_acc.append(kd)
        tot_f += len(imgs)

    sim_px = evaluate_pixel_mask_metrics(np.concatenate(sim_pm_list, axis=0), np.concatenate(sim_gm_list, axis=0))
    sim_kin_poly = {
        "speed_mae_mps": float(np.mean([k["speed_mae_mps"] for k in kin_poly_acc])) if kin_poly_acc else 0.0,
        "heading_mae_deg": float(np.mean([k["heading_mae_deg"] for k in kin_poly_acc])) if kin_poly_acc else 0.0,
        "matched_velocity_samples": float(sum(k["matched_velocity_samples"] for k in kin_poly_acc)),
    }
    sim_kin_diff = {
        "speed_mae_mps": float(np.mean([k["speed_mae_mps"] for k in kin_diff_acc])) if kin_diff_acc else 0.0,
        "heading_mae_deg": float(np.mean([k["heading_mae_deg"] for k in kin_diff_acc])) if kin_diff_acc else 0.0,
    }
    sim_res = runner.evaluate_split(
        split_name="proposal_v2_id_test_spd_unet", domain="synthetic",
        predictions=sim_froc, ground_truths=sim_gts, num_frames=tot_f,
        tracked_predictions=sim_tracked,
        condition_tag=f"sim_spd_unet_thr{best_sim_thr:.2f}",
        pixel_metrics=sim_px,
        kinematics_metrics=sim_kin_poly,
    )
    sim_op_eval = evaluate_detection_and_froc(sim_op, sim_gts, tot_f, iou_threshold=0.5)
    sim_f1 = (2 * sim_op_eval["precision"] * sim_op_eval["recall"] / max(sim_op_eval["precision"] + sim_op_eval["recall"], 1e-9))

    runner.save_artifacts()
    out_dir = Path(args.output_dir)
    md = [
        "# P1：8 通道配准多步长帧差 + SPD-Conv 轻量分割 + SOTrack + 多项式测速报告",
        "",
        f"> 模型参数：`{n_params / 1e6:.2f}M` · `best_epoch={best_epoch}` · 训练耗时={train_s:.1f}s · 推理={avg_ms:.2f} ms/帧",
        "",
        "| 评测集 | 域 | val阈值 | mAP@0.5 | mAP@0.3 | P@0.5 | R@0.5 | F1@0.5 | FA/帧 | Recall@1FA | Pixel F1 | BER | MOTA | HOTA |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| SNL 617–899 | real | {best_snl_thr:.2f} | {snl_res['map_50']:.4f} | {snl_res['map_30']:.4f} | "
        f"{snl_op_eval['precision']:.3f} | {snl_op_eval['recall']:.3f} | {snl_f1:.3f} | {snl_op_eval['fa_per_frame']:.2f} | "
        f"{snl_res['recall_at_fa_50'].get('recall_at_1_fa', 0.0):.4f} | {snl_px['pixel_f1']:.3f} | {snl_px['ber']:.4f} | "
        f"{snl_res['mot']['mota']:.3f} | {snl_res['mot']['hota']:.3f} |",
        f"| proposal_v2 id_test | synthetic | {best_sim_thr:.2f} | {sim_res['map_50']:.4f} | {sim_res['map_30']:.4f} | "
        f"{sim_op_eval['precision']:.3f} | {sim_op_eval['recall']:.3f} | {sim_f1:.3f} | {sim_op_eval['fa_per_frame']:.2f} | "
        f"{sim_res['recall_at_fa_50'].get('recall_at_1_fa', 0.0):.4f} | {sim_px['pixel_f1']:.3f} | {sim_px['ber']:.4f} | "
        f"{sim_res['mot']['mota']:.3f} | {sim_res['mot']['hota']:.3f} |",
        "",
        "## 运动参数反演消融（synthetic `proposal_v2 id_test`）",
        "",
        f"- **相邻两帧中心差分 (`diff`)**：Speed MAE = `{sim_kin_diff['speed_mae_mps']:.3f} m/s` · Heading MAE = `{sim_kin_diff['heading_mae_deg']:.2f}°`",
        f"- **滑动窗口加权二阶多项式拟合 + 加权质心 (`poly2`)**：Speed MAE = `{sim_kin_poly['speed_mae_mps']:.3f} m/s` · Heading MAE = `{sim_kin_poly['heading_mae_deg']:.2f}°` (`n={int(sim_kin_poly['matched_velocity_samples'])}`)",
        f"- 注：SNL 617–899 在 `IoU>=0.3` 下的工作点 P={snl_op30['precision']:.3f}, R={snl_op30['recall']:.3f}, FA/f={snl_op30['fa_per_frame']:.2f}。",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[spd-unet] SNL 617-899: mAP@0.5={snl_res['map_50']:.4f} mAP@0.3={snl_res['map_30']:.4f} | op(P={snl_op_eval['precision']:.3f}, R={snl_op_eval['recall']:.3f}, F1={snl_f1:.3f}, FA/f={snl_op_eval['fa_per_frame']:.2f}) | BER={snl_px['ber']:.4f} | MOTA={snl_res['mot']['mota']:.3f} HOTA={snl_res['mot']['hota']:.3f}")
    print(f"[spd-unet] proposal_v2 id_test: mAP@0.5={sim_res['map_50']:.4f} mAP@0.3={sim_res['map_30']:.4f} | op(P={sim_op_eval['precision']:.3f}, R={sim_op_eval['recall']:.3f}, F1={sim_f1:.3f}, FA/f={sim_op_eval['fa_per_frame']:.2f}) | BER={sim_px['ber']:.4f} | poly2 speed_MAE={sim_kin_poly['speed_mae_mps']:.3f} m/s heading_MAE={sim_kin_poly['heading_mae_deg']:.2f} deg (vs diff {sim_kin_diff['speed_mae_mps']:.3f} m/s, {sim_kin_diff['heading_mae_deg']:.2f} deg)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
