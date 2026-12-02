#!/usr/bin/env python3
"""Train & benchmark 5-channel Causal Temporal U-Net (Step 2).

Uses ``videosar.unet`` with ``temporal=True, history_frames=5, local_contrast=True``
(log power, 1-frame diff, 5-frame causal median residual, 3x9 & 5x15 ring contrast)
and ``weight_small_shadows=True``.

Training data (strictly leakage-free):
- Real SNL aligned frames ``1..520`` (elliptical/core GT shadow masks)
- Weak-contrast real-bg & synthetic ``proposal_v2_snl520`` ``id_train`` sequences

Validation & threshold calibration:
- Strictly on SNL ``val (521..600)`` + ``proposal_v2_snl520`` ``id_val``

Frozen blind evaluation (real vs synthetic strictly isolated):
- Real SNL blind test ``617..899`` (283 frames / 1415 GT)
- Synthetic ``proposal_v2_snl520`` ``id_test`` sequences
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from hashlib import sha256
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar import unet
from videosar.config import VideoSARConfig
from videosar.datasets.base import compute_tile_grid
from videosar.datasets.snl import SNLDataset
from videosar.experiment import ExperimentRunner
from videosar.metrics import BoxDetection, evaluate_detection_and_froc
from videosar.tracker import ByteTrackLite

TRAIN_START, TRAIN_END = 1, 600
VAL_START, VAL_END = 521, 600
GUARD_GAP = 16
TEST_START, TEST_END = 617, 899
HISTORY_FRAMES = 5
TILE = 256
WINDOW = 7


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


def _boxes_to_soft_ellipses(shape: Tuple[int, int], boxes: List[BoxDetection]) -> np.ndarray:
    """Rasterize GT boxes as filled inscribed ellipses so small shadows align cleanly at IoU>=0.5."""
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


def _tile_clip(
    frames: np.ndarray,
    masks: np.ndarray,
    tile: int = TILE,
    window: int = WINDOW,
    stride_t: int = 5,
    require_fg: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    t_len, h, w = frames.shape
    tiles = compute_tile_grid(h, w, tile_size=tile, overlap=32) if (h > tile or w > tile) else [(0, 0, w, h)]
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for x0, y0, x1, y1 in tiles:
        fh, fw = y1 - y0, x1 - x0
        for t0 in range(0, t_len, stride_t):
            t1 = min(t0 + window, t_len)
            if t1 - t0 < HISTORY_FRAMES + 1:
                continue
            m_sub = masks[t0:t1, y0:y1, x0:x1]
            if require_fg and float(m_sub[HISTORY_FRAMES:].sum()) < 10.0:
                continue
            f_pad = np.zeros((t1 - t0, tile, tile), dtype=np.float32)
            m_pad = np.zeros((t1 - t0, tile, tile), dtype=np.float32)
            f_pad[:, :fh, :fw] = frames[t0:t1, y0:y1, x0:x1]
            m_pad[:, :fh, :fw] = m_sub
            out.append((f_pad, m_pad))
    return out


def _collect_snl_clips(
    idx_map: Dict[int, Path],
    ann_abs: Dict[int, List[BoxDetection]],
    f_start: int,
    f_end: int,
    stride_t: int,
    max_clips: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    fids = [t for t in range(f_start, f_end + 1) if t in idx_map]
    frames = np.stack([_read_gray(idx_map[t]) for t in fids], axis=0)
    h, w = frames.shape[1:]
    masks = np.stack([_boxes_to_soft_ellipses((h, w), ann_abs.get(t, [])) for t in fids], axis=0)
    clips = _tile_clip(frames, masks, tile=TILE, window=WINDOW, stride_t=stride_t, require_fg=True)
    return clips[:max_clips]


def _collect_sim_clips(
    sim_root: Path,
    manifest: dict,
    split_name: str,
    max_clips: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    clips: List[Tuple[np.ndarray, np.ndarray]] = []
    for rec in manifest["splits"].get(split_name, []):
        seq_dir = sim_root / rec["rel_path"]
        imgs = sorted((seq_dir / "img1").glob("*.png"))
        if len(imgs) < HISTORY_FRAMES + 2:
            continue
        frames = np.stack([_read_gray(p) for p in imgs], axis=0)
        h, w = frames.shape[1:]
        masks = np.zeros((len(imgs), h, w), dtype=np.float32)
        mdir = seq_dir / "masks"
        for i, p in enumerate(imgs):
            mp = mdir / p.name
            if mp.is_file():
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    masks[i] = (m > 127).astype(np.float32)
        # Sim frames are already 256x256
        for t0 in range(0, len(imgs), 10):
            t1 = min(t0 + WINDOW, len(imgs))
            if t1 - t0 < HISTORY_FRAMES + 1:
                continue
            clips.append((frames[t0:t1], masks[t0:t1]))
            if len(clips) >= max_clips:
                return clips
    return clips


def _predict_full_sequence(
    torch_mod,
    model,
    settings: dict,
    frames_u8_or_f32: np.ndarray,
    device: str,
    batch_size: int = 8,
) -> np.ndarray:
    arr = np.asarray(frames_u8_or_f32, dtype=np.float32)
    if arr.size and float(arr.max()) > 1.5:
        arr = arr / 255.0
    feats = unet.input_features(
        arr,
        temporal=bool(settings["temporal"]),
        history_frames=int(settings.get("history_frames", 5)),
        local_contrast=bool(settings.get("local_contrast", True)),
    )
    feats = unet.normalize(feats, settings["mean"], settings["std"])
    probs = np.zeros(arr.shape, dtype=np.float32)
    model.eval()
    with torch_mod.inference_mode():
        for i in range(0, len(feats), batch_size):
            x = torch_mod.from_numpy(feats[i : i + batch_size]).to(device)
            logit = unet.logits(torch_mod, model, x, int(settings.get("input_scale", 1)))
            probs[i : i + batch_size] = logit.sigmoid().float().cpu().numpy()
    return probs


def _probs_to_boxes(
    probs: np.ndarray,
    thresh: float,
    min_area: int = 8,
    max_area: int = 1600,
) -> List[List[BoxDetection]]:
    per_frame: List[List[BoxDetection]] = [[] for _ in range(probs.shape[0])]
    for t in range(probs.shape[0]):
        prob = probs[t]
        binary = (prob >= thresh).astype(np.uint8)
        if binary.max() == 0:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for lbl in range(1, n):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            sub_l = labels[y : y + bh, x : x + bw] == lbl
            score = float(prob[y : y + bh, x : x + bw][sub_l].max())
            per_frame[t].append(
                BoxDetection(t + 1, float(x), float(y), float(x + bw), float(y + bh), score, 0, -1)
            )
    return per_frame


def _track(dets: List[BoxDetection], n_frames: int) -> List[BoxDetection]:
    tr = ByteTrackLite()
    by_f: Dict[int, List[BoxDetection]] = {}
    for d in dets:
        by_f.setdefault(d.frame_id, []).append(d)
    out: List[BoxDetection] = []
    for fid in range(1, n_frames + 1):
        out.extend(tr.update(fid, by_f.get(fid, [])))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Train & evaluate 5-ch Causal Temporal U-Net")
    p.add_argument("--snl-root", default="data/snl_v2_aligned")
    p.add_argument("--dataset-manifest", default="data/proposal_v2_snl520/dataset_manifest.json")
    p.add_argument("--work-dir", default="runs/unet_causal_v2")
    p.add_argument("--output-dir", default="deliverables/unet-causal-v2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import torch
    import segmentation_models_pytorch as smp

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

    print("[unet-v2] building causal 5-channel train/val clips ...", flush=True)
    snl_tr = _collect_snl_clips(idx_map, ann_abs, TRAIN_START, VAL_START - 1, stride_t=10, max_clips=140)
    snl_va = _collect_snl_clips(idx_map, ann_abs, VAL_START, VAL_END, stride_t=10, max_clips=36)
    sim_tr = _collect_sim_clips(sim_root, manifest, "id_train", max_clips=80)
    sim_va = _collect_sim_clips(sim_root, manifest, "id_val", max_clips=24)
    print(f"[unet-v2] clips: snl_tr={len(snl_tr)} sim_tr={len(sim_tr)} snl_va={len(snl_va)} sim_va={len(sim_va)}", flush=True)

    train_clips = snl_tr + sim_tr
    val_clips = snl_va + sim_va

    t0 = time.perf_counter()
    model, settings = unet.fit(
        torch, smp, train_clips, val_clips,
        temporal=True, augment_noise=True, epochs=args.epochs, seed=args.seed,
        device=args.device, batch_size=args.batch, learning_rate=args.lr,
        architecture=unet.UNET, input_scale=1, history_frames=HISTORY_FRAMES,
        weight_small_shadows=True, local_contrast=True, center_head=False,
    )
    train_s = time.perf_counter() - t0
    print(f"[unet-v2] trained in {train_s:.1f}s (best_epoch={settings['best_epoch']})", flush=True)

    w_dir = Path(args.work_dir) / "weights"
    w_dir.mkdir(parents=True, exist_ok=True)
    pt_path = w_dir / "unet_temporal_causal.pt"
    json_path = w_dir / "unet_temporal_causal.json"
    torch.save(model.state_dict(), pt_path)
    settings["path"] = pt_path.name
    settings["weight_sha256"] = sha256(pt_path.read_bytes()).hexdigest()
    settings["detection_mode"] = "segmentation"

    # Calibrate probability threshold strictly on real SNL val (521..600)
    val_frames = np.stack([_read_gray(idx_map[t]) for t in range(VAL_START, VAL_END + 1)], axis=0)
    val_gt = [
        BoxDetection(pos, b.x1, b.y1, b.x2, b.y2, 1.0, 0, b.track_id)
        for pos, t in enumerate(range(VAL_START, VAL_END + 1), start=1)
        for b in ann_abs.get(t, [])
    ]
    val_probs = _predict_full_sequence(torch, model, settings, val_frames, args.device)
    best_snl_thr, best_snl_f1 = 0.45, -1.0
    for thr in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        dets = [d for fd in _probs_to_boxes(val_probs, thr, min_area=8) for d in fd]
        res = evaluate_detection_and_froc(dets, val_gt, val_frames.shape[0], iou_threshold=0.5)
        p_v, r_v = float(res["precision"]), float(res["recall"])
        f1_v = (2.0 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0 else 0.0
        if f1_v > best_snl_f1:
            best_snl_f1, best_snl_thr = f1_v, thr

    # Also calibrate operating threshold on synthetic id_val
    sim_val_probs_gt = []
    for rec in manifest["splits"].get("id_val", [])[:4]:
        seq_dir = sim_root / rec["rel_path"]
        imgs = sorted((seq_dir / "img1").glob("*.png"))
        fr = np.stack([_read_gray(p_img) for p_img in imgs], axis=0)
        from videosar.datasets.vsmb import parse_mot_or_darklabel_gt
        gt_m = parse_mot_or_darklabel_gt(seq_dir / "gt" / "gt.txt")
        gt_f = [b for bs in gt_m.values() for b in bs]
        sim_val_probs_gt.append((_predict_full_sequence(torch, model, settings, fr, args.device), gt_f, len(imgs)))
    best_sim_thr, best_sim_f1 = 0.50, -1.0
    for thr in (0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        all_d, all_g, tot_f = [], [], 0
        for pr, gf, nf in sim_val_probs_gt:
            for d in [x for fd in _probs_to_boxes(pr, thr, min_area=12) for x in fd]:
                all_d.append(BoxDetection(d.frame_id + tot_f, d.x1, d.y1, d.x2, d.y2, d.score, 0, -1))
            for g in gf:
                all_g.append(BoxDetection(g.frame_id + tot_f, g.x1, g.y1, g.x2, g.y2, 1.0, 0, g.track_id))
            tot_f += nf
        res = evaluate_detection_and_froc(all_d, all_g, tot_f, iou_threshold=0.5)
        p_v, r_v = float(res["precision"]), float(res["recall"])
        f1_v = (2.0 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0 else 0.0
        if f1_v > best_sim_f1:
            best_sim_f1, best_sim_thr = f1_v, thr

    settings["val_snl_threshold"] = best_snl_thr
    settings["val_sim_threshold"] = best_sim_thr
    settings["default_threshold"] = best_sim_thr
    json_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"[unet-v2] calibrated thresholds: real_snl={best_snl_thr:.2f} (val_F1={best_snl_f1:.3f}) | sim={best_sim_thr:.2f} (val_F1={best_sim_f1:.3f})", flush=True)

    # Evaluate cleanly on isolated real SNL blind test (617..899) & synthetic id_test
    cfg = VideoSARConfig(experiment_name="unet_causal_v2_benchmark", seed=args.seed, output_dir=args.output_dir)
    runner = ExperimentRunner(cfg, run_dir=Path(args.output_dir))

    test_ds = SNLDataset(
        snl_root, split="test",
        train_start_frame=TRAIN_START, train_end_frame=TRAIN_END,
        guard_gap_frames=GUARD_GAP, test_end_frame=TEST_END,
    )
    test_frames = np.stack([_read_gray(p_img) for p_img in test_ds.sequences[0].frame_paths], axis=0)
    test_gt = [b for boxes in test_ds.sequences[0].annotations_by_frame.values() for b in boxes]
    t1 = time.perf_counter()
    test_probs = _predict_full_sequence(torch, model, settings, test_frames, args.device)
    avg_ms = (time.perf_counter() - t1) * 1000.0 / max(len(test_frames), 1)
    # FROC over low threshold 0.20, operating at val-calibrated threshold
    froc_dets = [d for fd in _probs_to_boxes(test_probs, 0.20, min_area=8) for d in fd]
    op_dets = [d for fd in _probs_to_boxes(test_probs, best_snl_thr, min_area=8) for d in fd]
    snl_res = runner.evaluate_split(
        split_name="snl_617_899_unet_causal", domain="real",
        predictions=froc_dets, ground_truths=test_gt, num_frames=len(test_frames),
        tracked_predictions=_track(op_dets, len(test_frames)),
        condition_tag=f"unet_5ch_thr{best_snl_thr:.2f}", avg_frame_time_ms=avg_ms,
    )
    op_eval = evaluate_detection_and_froc(op_dets, test_gt, len(test_frames), iou_threshold=0.5)
    op_f1 = (2 * op_eval["precision"] * op_eval["recall"] / max(op_eval["precision"] + op_eval["recall"], 1e-9))

    # Synthetic id_test (e.g. proposal_v2_snl520 id_test)
    sim_test_dets, sim_test_gts, sim_n_f = [], [], 0
    for rec in manifest["splits"].get("id_test", [])[:6]:
        seq_dir = sim_root / rec["rel_path"]
        imgs = sorted((seq_dir / "img1").glob("*.png"))
        fr = np.stack([_read_gray(p_img) for p_img in imgs], axis=0)
        from videosar.datasets.vsmb import parse_mot_or_darklabel_gt
        gt_m = parse_mot_or_darklabel_gt(seq_dir / "gt" / "gt.txt")
        pr = _predict_full_sequence(torch, model, settings, fr, args.device)
        for d in [x for fd in _probs_to_boxes(pr, 0.20, min_area=12) for x in fd]:
            sim_test_dets.append(BoxDetection(d.frame_id + sim_n_f, d.x1, d.y1, d.x2, d.y2, d.score, 0, -1))
        for bs in gt_m.values():
            for g in bs:
                sim_test_gts.append(BoxDetection(g.frame_id + sim_n_f, g.x1, g.y1, g.x2, g.y2, 1.0, 0, g.track_id))
        sim_n_f += len(imgs)
    sim_op = [d for d in sim_test_dets if d.score >= best_sim_thr]
    sim_res = runner.evaluate_split(
        split_name="proposal_v2_id_test_unet_causal", domain="synthetic",
        predictions=sim_test_dets, ground_truths=sim_test_gts, num_frames=sim_n_f,
        tracked_predictions=_track(sim_op, sim_n_f),
        condition_tag=f"sim_unet_5ch_thr{best_sim_thr:.2f}",
    )
    sim_op_eval = evaluate_detection_and_froc(sim_op, sim_test_gts, sim_n_f, iou_threshold=0.5)
    sim_op_f1 = (2 * sim_op_eval["precision"] * sim_op_eval["recall"] / max(sim_op_eval["precision"] + sim_op_eval["recall"], 1e-9))

    runner.save_artifacts()
    out_dir = Path(args.output_dir)
    md = [
        "# Phase 4 / Step 2：5 通道因果时序 U-Net 评测报告",
        "",
        f"> 权重：`{pt_path}` · best_epoch={settings['best_epoch']} · 耗时={train_s:.1f}s · 推理={avg_ms:.1f} ms/帧",
        "",
        "| 评测集 | 域 | val阈值 | mAP@0.5 | mAP@0.3 | P@0.5 | R@0.5 | F1@0.5 | FA/帧 | Recall@1FA | HOTA |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| SNL 617–899 | real | {best_snl_thr:.2f} | {snl_res['map_50']:.4f} | {snl_res['map_30']:.4f} | "
        f"{op_eval['precision']:.3f} | {op_eval['recall']:.3f} | {op_f1:.3f} | {op_eval['fa_per_frame']:.2f} | "
        f"{snl_res['recall_at_fa_50'].get('recall_at_1_fa', 0.0):.4f} | {snl_res['mot']['hota']:.3f} |",
        f"| proposal_v2 id_test | synthetic | {best_sim_thr:.2f} | {sim_res['map_50']:.4f} | {sim_res['map_30']:.4f} | "
        f"{sim_op_eval['precision']:.3f} | {sim_op_eval['recall']:.3f} | {sim_op_f1:.3f} | {sim_op_eval['fa_per_frame']:.2f} | "
        f"{sim_res['recall_at_fa_50'].get('recall_at_1_fa', 0.0):.4f} | {sim_res['mot']['hota']:.3f} |",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[unet-v2] SNL 617-899: mAP@0.5={snl_res['map_50']:.4f} mAP@0.3={snl_res['map_30']:.4f} | op(P={op_eval['precision']:.3f}, R={op_eval['recall']:.3f}, F1={op_f1:.3f}, FA/f={op_eval['fa_per_frame']:.2f}) | R@1FA={snl_res['recall_at_fa_50'].get('recall_at_1_fa', 0.0):.4f}")
    print(f"[unet-v2] proposal_v2 id_test: mAP@0.5={sim_res['map_50']:.4f} | op(P={sim_op_eval['precision']:.3f}, R={sim_op_eval['recall']:.3f}, F1={sim_op_f1:.3f}, FA/f={sim_op_eval['fa_per_frame']:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
