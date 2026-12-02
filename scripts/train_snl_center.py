"""Train & validate RadarCenterNet (STRIDE=2 causal center + LK-RANSAC alignment) strictly on SNL 1..520 -> val 521..600."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.center_causal import (
    ALIGNED_LAGS,
    CENTER_STRIDE,
    CausalAffineStack,
    RadarCenterNet,
    center_detection_loss,
    decode_center_map,
    extract_causal_affine_stack,
    fuse_center_maps,
    local_gain_view,
    save_center_checkpoint,
)
from videosar.datasets.snl import SNLDataset
from videosar.metrics import BoxDetection, compute_iou_matrix, evaluate_detection_and_froc
from videosar.snl_causal import TrackFilter

TILE = 192


def _boxes_in_tile(boxes: np.ndarray, left: int, top: int, tile: int = TILE) -> np.ndarray:
    if not len(boxes):
        return np.empty((0, 4), dtype=np.float32)
    ctr = 0.5 * (boxes[:, :2] + boxes[:, 2:])
    inside = (
        (ctr[:, 0] >= left)
        & (ctr[:, 0] < left + tile)
        & (ctr[:, 1] >= top)
        & (ctr[:, 1] < top + tile)
    )
    if not inside.any():
        return np.empty((0, 4), dtype=np.float32)
    out = boxes[inside].copy()
    out[:, [0, 2]] = np.clip(out[:, [0, 2]] - left, 0.0, float(tile))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]] - top, 0.0, float(tile))
    valid = (out[:, 2] - out[:, 0] >= 1.5) & (out[:, 3] - out[:, 1] >= 1.5)
    return out[valid]


def _draw_positive_tile(
    boxes: np.ndarray, width: int, height: int, rng: np.random.Generator, weights: np.ndarray | None = None
) -> Tuple[int, int]:
    if not len(boxes):
        left = int(rng.integers(0, width - TILE + 1))
        top = int(rng.integers(0, height - TILE + 1))
        return left, top
    idx = int(rng.choice(len(boxes), p=weights)) if weights is not None else int(rng.integers(len(boxes)))
    box = boxes[idx]
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    jitter = rng.uniform(-0.38 * TILE, 0.38 * TILE, size=2)
    left = int(np.clip(np.rint(cx - 0.5 * TILE + jitter[0]), 0, width - TILE))
    top = int(np.clip(np.rint(cy - 0.5 * TILE + jitter[1]), 0, height - TILE))
    return left, top


def _draw_negative_tile(
    boxes: np.ndarray, width: int, height: int, rng: np.random.Generator
) -> Tuple[int, int] | None:
    for _ in range(24):
        left = int(rng.integers(0, width - TILE + 1))
        top = int(rng.integers(0, height - TILE + 1))
        if not len(_boxes_in_tile(boxes, left, top)):
            return left, top
    return None


def _apply_d4(
    patch: np.ndarray, boxes: np.ndarray, k_rot: int, flip_h: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact D4 dihedral augmentation on (C, H, W) tensor and (N, 4) xyxy boxes."""
    _, h, w = patch.shape
    out = patch
    b = boxes.copy()
    if k_rot:
        out = np.rot90(out, k=k_rot, axes=(-2, -1))
        for _ in range(k_rot):
            # 90 deg CCW: (x, y) -> (y, w - x) on current (h_cur, w_cur)
            x0, y0, x1, y1 = b[:, 0].copy(), b[:, 1].copy(), b[:, 2].copy(), b[:, 3].copy()
            b = np.stack((y0, w - x1, y1, w - x0), axis=1) if len(b) else b
            h, w = w, h
    if flip_h:
        out = out[..., ::-1]
        if len(b):
            b[:, [0, 2]] = w - b[:, [2, 0]]
    return np.ascontiguousarray(out), np.ascontiguousarray(b)


def _build_chip_bank(
    train_stack: np.ndarray,
    boxes_by_fid: Dict[int, np.ndarray],
    train_start: int,
    width: int,
    height: int,
    margin: int = 6,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    chips: List[Tuple[np.ndarray, np.ndarray]] = []
    for fid in range(max(32, train_start), len(train_stack) + 1):
        arr = boxes_by_fid.get(fid, np.empty((0, 4), dtype=np.float32))
        for box in arr:
            x0, y0, x1, y1 = box
            l = max(0, int(np.floor(x0)) - margin)
            t = max(0, int(np.floor(y0)) - margin)
            r = min(width, int(np.ceil(x1)) + margin)
            b = min(height, int(np.ceil(y1)) + margin)
            if r - l < 10 or b - t < 10:
                continue
            patch = np.array(train_stack[fid - 1, :, t:b, l:r], dtype=np.float32) * (1.0 / 255.0)
            rel = box - np.array([l, t, l, t], dtype=np.float32)
            chips.append((patch, rel))
    return chips


def _paste_residual_chips(
    patch_f: np.ndarray,
    boxes: np.ndarray,
    chips: Sequence[Tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend temporal-aligned car chips onto empty regions by matching border medians (zero seam)."""
    if not chips or rng.random() >= 0.55:
        return patch_f, boxes
    c, th, tw = patch_f.shape
    out = patch_f.copy()
    cur_boxes = list(boxes) if len(boxes) else []
    n_paste = int(rng.integers(1, 4))
    for _ in range(n_paste):
        src, rel = chips[int(rng.integers(len(chips)))]
        _, ch, cw = src.shape
        if ch >= th - 4 or cw >= tw - 4:
            continue
        for _try in range(8):
            x_dst = int(rng.integers(2, tw - cw - 2))
            y_dst = int(rng.integers(2, th - ch - 2))
            cand = rel + np.array([x_dst, y_dst, x_dst, y_dst], dtype=np.float32)
            if cur_boxes:
                ex = np.asarray(cur_boxes, dtype=np.float32)
                inter_x = np.maximum(0.0, np.minimum(ex[:, 2], cand[2]) - np.maximum(ex[:, 0], cand[0]))
                inter_y = np.maximum(0.0, np.minimum(ex[:, 3], cand[3]) - np.maximum(ex[:, 1], cand[1]))
                if np.any(inter_x * inter_y > 0.0):
                    continue
            ys = np.arange(ch, dtype=np.float32)[:, None]
            xs = np.arange(cw, dtype=np.float32)[None, :]
            dist_edge = np.minimum(np.minimum(xs, cw - 1 - xs), np.minimum(ys, ch - 1 - ys))
            alpha = np.clip((dist_edge + 0.5) / 4.0, 0.0, 1.0)[None, :, :]
            ring = dist_edge <= 1.5
            dst_win = out[:, y_dst : y_dst + ch, x_dst : x_dst + cw]
            # Shift source chip per-channel to match destination local background level
            src_med = np.median(src[:, ring], axis=1)[:, None, None]
            dst_med = np.median(dst_win[:, ring], axis=1)[:, None, None]
            shifted = np.clip(src + (dst_med - src_med), 0.0, 1.0)
            out[:, y_dst : y_dst + ch, x_dst : x_dst + cw] = (1.0 - alpha) * dst_win + alpha * shifted
            cur_boxes.append(cand)
            break
    new_boxes = np.asarray(cur_boxes, dtype=np.float32).reshape(-1, 4) if cur_boxes else boxes
    return out, new_boxes


def _weaken_box_shadows(
    patch_u8: np.ndarray, boxes: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Randomly weaken frame-0 dark shadow contrast toward local surroundings so strong 1..296 cars look like weak 300..600 cars."""
    if not len(boxes) or rng.random() >= 0.45:
        return patch_u8
    out = patch_u8.copy()
    frac = float(rng.uniform(0.25, 0.70))
    cur = out[0]
    h, w = cur.shape
    for x0, y0, x1, y1 in np.rint(boxes).astype(int):
        l, t = max(0, x0 - 4), max(0, y0 - 4)
        r, b = min(w, x1 + 4), min(h, y1 + 4)
        if r <= l + 2 or b <= t + 2:
            continue
        reg = cur[t:b, l:r]
        xs = np.arange(l, r)[None, :]
        ys = np.arange(t, b)[:, None]
        dx = np.maximum(np.maximum(x0 - xs, xs - (x1 - 1)), 0)
        dy = np.maximum(np.maximum(y0 - ys, ys - (y1 - 1)), 0)
        dist = np.hypot(dx, dy)
        outside, core = reg[dist >= 2.5], reg[dist == 0]
        if len(outside) and len(core):
            diff = float(np.median(outside) - np.median(core))
            if diff > 0:
                op = np.clip(1.0 - dist / 2.5, 0.0, 1.0)
                reg[:] = np.clip(np.rint(reg + op * (frac * diff)), 0, 255).astype(np.uint8)
    return out


def _load_or_build_stack_cache(
    frames: np.ndarray, cache_path: Path, use_affine: bool
) -> np.memmap | np.ndarray:
    shape = (frames.shape[0], 1 + len(ALIGNED_LAGS), frames.shape[1], frames.shape[2])
    if cache_path.is_file():
        arr = np.load(cache_path, mmap_mode="r", allow_pickle=False)
        if arr.shape == shape and arr.dtype == np.uint8:
            print(f"[cache] loaded {cache_path} shape={arr.shape}", flush=True)
            return arr
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".partial.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    aligner = CausalAffineStack(lags=ALIGNED_LAGS, use_affine=use_affine)
    t0 = time.perf_counter()
    for t in range(frames.shape[0]):
        st = aligner.push(frames[t])
        mm[t] = np.clip(np.rint(st * 255.0), 0, 255).astype(np.uint8)
    mm.flush()
    del mm
    tmp.replace(cache_path)
    dt = time.perf_counter() - t0
    print(f"[cache] built {cache_path} ({frames.shape[0]} frames, use_affine={use_affine}) in {dt:.2f}s", flush=True)
    return np.load(cache_path, mmap_mode="r", allow_pickle=False)


def _evaluate_val_stack(
    model: RadarCenterNet,
    val_stack_f32: np.ndarray,
    val_gts: List[BoxDetection],
    val_gt_by_frame: Dict[int, List[BoxDetection]],
    device: torch.device,
) -> Dict[str, object]:
    """Run full-frame val inference once across gain views, then sweep thresholds + TrackFilter."""
    t_len, _, h, w = val_stack_f32.shape
    model.eval()
    maps_g1: List[torch.Tensor] = []
    maps_g135: List[torch.Tensor] = []
    with torch.inference_mode():
        for t in range(t_len):
            ten = torch.from_numpy(val_stack_f32[t : t + 1]).to(device)
            maps_g1.append(model(ten)[0].cpu())
            maps_g135.append(model(local_gain_view(ten, 1.35))[0].cpu())

    best = {"score_key": (-1.0, -1.0), "map50": 0.0, "f1_50": 0.0}
    for use_tta in (False, True):
        out_maps = [
            fuse_center_maps((m1[None], m2[None]))[0] if use_tta else m1
            for m1, m2 in zip(maps_g1, maps_g135, strict=True)
        ]
        # Decode candidates at min threshold 0.05 once per TTA mode
        cands = []
        for out_m in out_maps:
            b, s = decode_center_map(model, out_m, h, w, score_thresh=0.05, nms_iou=0.35, max_candidates=200)
            cands.append((b, s))

        for conf in (0, 1, 2, 3):
            for th in (0.10, 0.14, 0.18, 0.22, 0.26, 0.32, 0.40, 0.48):
                low = max(0.05, th - 0.12)
                tf = TrackFilter(th, low, match_iou=0.20, max_age=6, confirmations=conf) if conf >= 1 and th > 0.10 else None
                preds: List[BoxDetection] = []
                for t, (b, s) in enumerate(cands):
                    fid = t + 1
                    if tf is not None:
                        fb, fs, tids = tf.update(t, b, s)
                    else:
                        keep = s >= th
                        fb, fs = b[keep], s[keep]
                        tids = np.full(len(fb), -1, dtype=int)
                    for box, sc, tid in zip(fb, fs, tids, strict=True):
                        preds.append(
                            BoxDetection(
                                fid,
                                float(box[0]),
                                float(box[1]),
                                float(box[2]),
                                float(box[3]),
                                float(sc),
                                0,
                                int(tid) if tid is not None else -1,
                            )
                        )
                m50 = evaluate_detection_and_froc(preds, val_gts, num_frames=t_len, iou_threshold=0.50)
                m30 = evaluate_detection_and_froc(preds, val_gts, num_frames=t_len, iou_threshold=0.30)
                tp, fp, fn = int(m50["tp"]), int(m50["fp"]), int(m50["fn"])
                f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
                ap50 = float(m50["ap"])
                ap30 = float(m30["ap"])
                # Prioritize mAP@0.50 + balanced F1@0.50 + mAP@0.30 with reasonable FA
                score_key = (round(ap50 + 0.5 * f1 + 0.25 * ap30, 6), ap50)
                if score_key > best["score_key"]:
                    best = {
                        "score_key": score_key,
                        "tta": use_tta,
                        "contrast_gain": 1.35 if use_tta else 0.0,
                        "threshold": float(th),
                        "low_threshold": float(low) if tf is not None else float(th),
                        "track_support": int(conf) if tf is not None else 0,
                        "map50": ap50,
                        "map30": ap30,
                        "f1_50": float(f1),
                        "precision": float(m50["precision"]),
                        "recall": float(m50["recall"]),
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "fa_per_frame": float(m50["fa_per_frame"]),
                    }
    return best


def _mine_hard_negative_tiles(
    model: RadarCenterNet,
    train_stack: np.ndarray,
    boxes_by_fid: Dict[int, np.ndarray],
    device: torch.device,
    width: int,
    height: int,
    max_per_epoch: int = 180,
) -> List[Tuple[int, int, int]]:
    model.eval()
    hard: List[Tuple[float, int, int, int]] = []
    with torch.inference_mode():
        for fid in range(30, len(train_stack) + 1, 2):
            gt = boxes_by_fid.get(fid, np.empty((0, 4), dtype=np.float32))
            ten = torch.from_numpy(train_stack[fid - 1 : fid].astype(np.float32) * (1.0 / 255.0)).to(device)
            b, s = decode_center_map(model, model(ten)[0], height, width, score_thresh=0.20, nms_iou=0.35, max_candidates=64)
            if not len(b):
                continue
            if len(gt):
                ious = compute_iou_matrix(b, gt).max(axis=1)
                fp_idx = np.where(ious < 0.05)[0]
            else:
                fp_idx = np.arange(len(b))
            for j in fp_idx[:2]:
                cx = 0.5 * (b[j, 0] + b[j, 2])
                cy = 0.5 * (b[j, 1] + b[j, 3])
                left = int(np.clip(np.rint(cx - 0.5 * TILE), 0, width - TILE))
                top = int(np.clip(np.rint(cy - 0.5 * TILE), 0, height - TILE))
                if not len(_boxes_in_tile(gt, left, top)):
                    hard.append((float(s[j]), fid, left, top))
    hard.sort(reverse=True, key=lambda x: x[0])
    return [(fid, left, top) for _, fid, left, top in hard[:max_per_epoch]]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train high-res aligned causal center detector on SNL -> val 521..600")
    parser.add_argument("--data-root", type=Path, default=Path("data/snl_v2_aligned"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/snl_center_v2"))
    parser.add_argument("--backbone", choices=["tiny", "tiny_wide", "resnet34_fpn", "mit_b0_fpn"], default="tiny_wide")
    parser.add_argument("--out-stride", type=int, choices=[1, 2], default=1)
    parser.add_argument("--train-start", type=int, default=150)
    parser.add_argument("--aug-mode", choices=["hflip", "hvflip", "d4"], default="hflip")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nwd-scale", type=float, default=6.0)
    parser.add_argument("--no-affine", action="store_true")
    parser.add_argument("--no-copy-paste", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--eval-interval", type=int, default=4)
    args = parser.parse_args()

    use_affine = not args.no_affine
    use_copy_paste = not args.no_copy_paste
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    # Strict zero-leakage protocol:
    # train = frames 1..520 (supervising labels from train_start..520)
    # val   = frames 521..600 ONLY (cold-started causally at frame 521!)
    ds_train = SNLDataset(
        args.data_root, split="train", train_start_frame=1, train_end_frame=520,
        guard_gap_frames=0, test_end_frame=600, normalize_db=False
    )
    ds_val = SNLDataset(
        args.data_root, split="test", train_start_frame=1, train_end_frame=520,
        guard_gap_frames=0, test_end_frame=600, normalize_db=False
    )
    seq_tr = ds_train.sequences[0]
    seq_val = ds_val.sequences[0]

    train_frames = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in seq_tr.frame_paths], axis=0)
    val_frames = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in seq_val.frame_paths], axis=0)
    _, height, width = train_frames.shape

    tag = f"{args.backbone}_s{args.out_stride}_{'aff' if use_affine else 'raw'}_{args.aug_mode}_tr{args.train_start}"
    cache_tag = "affine" if use_affine else "raw"
    train_stack = _load_or_build_stack_cache(
        train_frames, args.out_dir / f"cache_train_1_520_{cache_tag}.npy", use_affine=use_affine
    )
    val_stack_f32 = extract_causal_affine_stack(val_frames, lags=ALIGNED_LAGS, use_affine=use_affine)

    boxes_by_fid: Dict[int, np.ndarray] = {}
    contrast_weights: Dict[int, np.ndarray] = {}
    for fid in range(1, len(train_frames) + 1):
        gts = seq_tr.annotations_by_frame.get(fid, [])
        arr = np.asarray([[g.x1, g.y1, g.x2, g.y2] for g in gts], dtype=np.float32).reshape(-1, 4)
        boxes_by_fid[fid] = arr
        if len(arr):
            img_f = train_frames[fid - 1].astype(np.float32)
            bg_f = cv2.blur(img_f, (25, 25))
            w_list = []
            for x0, y0, x1, y1 in arr:
                p = (bg_f - img_f)[max(0, int(y0)) : min(height, int(np.ceil(y1))), max(0, int(x0)) : min(width, int(np.ceil(x1)))]
                dark = float(np.percentile(p, 75)) if p.size else 10.0
                w_list.append(2.0 if dark <= 8.5 else 1.0)
            w_arr = np.asarray(w_list, dtype=np.float64)
            contrast_weights[fid] = w_arr / w_arr.sum()

    val_gts = [g for fid in sorted(seq_val.annotations_by_frame) for g in seq_val.annotations_by_frame[fid]]
    val_gt_by_fid = {int(k): list(v) for k, v in seq_val.annotations_by_frame.items()}

    model = RadarCenterNet(
        backbone=args.backbone,
        pretrained_backbone=not args.no_pretrained,
        dense_offsets=True,
        line_context=True,
        out_stride=args.out_stride,
    ).to(device)

    enc_params, other_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone.encoder." in name:
            enc_params.append(param)
        else:
            other_params.append(param)
    param_groups = [{"params": other_params, "lr": args.lr}]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": 0.25 * args.lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.05 * args.lr)

    chips = _build_chip_bank(train_stack, boxes_by_fid, args.train_start, width, height) if use_copy_paste else []
    weights_dir = args.out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_val: Dict[str, object] = {"score_key": (-1.0, -1.0)}
    hard_tiles: List[Tuple[int, int, int]] = []
    history: List[Dict[str, object]] = []

    print(
        f"[train] {tag} backbone={args.backbone} train={args.train_start}..{len(train_frames)} val=521..600 "
        f"use_affine={use_affine} aug={args.aug_mode} stride={args.out_stride} cp={len(chips)} wd={args.weight_decay} device={device}",
        flush=True,
    )

    train_fids = np.arange(max(1, args.train_start), len(train_frames) + 1)
    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        records: List[Tuple[int, int, int]] = []
        for fid in train_fids:
            arr = boxes_by_fid[int(fid)]
            w_p = contrast_weights.get(int(fid))
            records.append((int(fid), *_draw_positive_tile(arr, width, height, rng, w_p)))
            records.append((int(fid), *_draw_positive_tile(arr, width, height, rng, w_p)))
            if fid >= 300:
                records.append((int(fid), *_draw_positive_tile(arr, width, height, rng, w_p)))
            neg = _draw_negative_tile(arr, width, height, rng)
            if neg is not None:
                records.append((int(fid), *neg))
        if hard_tiles:
            records.extend(hard_tiles)
        rng.shuffle(records)

        model.train()
        losses: List[float] = []
        for start in range(0, len(records), args.batch_size):
            chunk = records[start : start + args.batch_size]
            batch_x, batch_b = [], []
            for fid, left, top in chunk:
                patch_u8 = np.array(train_stack[fid - 1, :, top : top + TILE, left : left + TILE], copy=True)
                boxes = _boxes_in_tile(boxes_by_fid[fid], left, top)
                patch_u8 = _weaken_box_shadows(patch_u8, boxes, rng)
                patch_f = patch_u8.astype(np.float32) * (1.0 / 255.0)
                if chips:
                    patch_f, boxes = _paste_residual_chips(patch_f, boxes, chips, rng)
                if rng.random() < 0.15:
                    # Simulate causal cold-start lag truncation (frames 0..24)
                    avail_idx = int(rng.integers(1, patch_f.shape[0]))
                    patch_f[avail_idx + 1 :] = patch_f[avail_idx : avail_idx + 1]
                if args.aug_mode == "d4":
                    patch_f, boxes = _apply_d4(patch_f, boxes, int(rng.integers(4)), bool(rng.random() < 0.5))
                elif args.aug_mode == "hvflip":
                    patch_f, boxes = _apply_d4(patch_f, boxes, 2 * int(rng.integers(2)), bool(rng.random() < 0.5))
                elif rng.random() < 0.5:
                    patch_f, boxes = _apply_d4(patch_f, boxes, 0, True)
                batch_x.append(torch.from_numpy(patch_f))
                batch_b.append(boxes)

            images = torch.stack(batch_x, dim=0).to(device)
            levels = torch.from_numpy(rng.uniform(0.80, 1.20, len(chunk)).astype(np.float32)).to(device)
            bias = torch.from_numpy(rng.uniform(-0.06, 0.06, len(chunk)).astype(np.float32)).to(device)
            images = (images * levels[:, None, None, None] + bias[:, None, None, None]).clamp_(0.0, 1.0)
            if rng.random() < 0.65:
                gains = rng.uniform(0.65, 1.45, len(chunk)).astype(np.float32)
                gains[rng.random(len(chunk)) < 0.25] = 1.0
                loc = torch.nn.functional.avg_pool2d(images, 11, stride=1, padding=5, count_include_pad=False)
                g_ten = torch.from_numpy(gains).to(device)[:, None, None, None]
                images = torch.lerp(loc, images, g_ten).clamp_(0.0, 1.0)

            optimizer.zero_grad(set_to_none=True)
            out = model(images)
            loss = center_detection_loss(
                model, out, batch_b, nwd_scale=args.nwd_scale, rank_peaks=True, quality_focal=False
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        ep_loss = float(np.mean(losses))
        dt_ep = time.perf_counter() - t_ep
        row: Dict[str, object] = {"epoch": epoch, "loss": round(ep_loss, 4), "sec": round(dt_ep, 2)}

        if epoch >= 6 and epoch % 4 == 2:
            hard_tiles = _mine_hard_negative_tiles(
                model, train_stack, boxes_by_fid, device, width, height, max_per_epoch=260
            )

        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            val_res = _evaluate_val_stack(model, val_stack_f32, val_gts, val_gt_by_fid, device)
            row["val"] = {k: v for k, v in val_res.items() if k != "score_key"}
            print(
                f"epoch {epoch:2d}/{args.epochs} loss={ep_loss:.4f} ({dt_ep:.1f}s) | "
                f"VAL AP50={val_res['map50']:.4f} F1={val_res['f1_50']:.4f} "
                f"P={val_res['precision']:.3f} R={val_res['recall']:.3f} FA={val_res['fa_per_frame']:.2f} "
                f"AP30={val_res['map30']:.4f} (th={val_res['threshold']} sup={val_res['track_support']} tta={val_res['tta']})",
                flush=True,
            )
            if val_res["score_key"] > best_val["score_key"]:
                best_val = val_res
                meta = {
                    "architecture": "radar_center_causal",
                    "backbone": args.backbone,
                    "out_stride": args.out_stride,
                    "dense_offsets": True,
                    "line_context": True,
                    "use_affine": use_affine,
                    "aug_mode": args.aug_mode,
                    "train_start": args.train_start,
                    "lags": list(ALIGNED_LAGS),
                    "epoch": epoch,
                    "seed": args.seed,
                    "nwd_scale": args.nwd_scale,
                    "threshold": float(val_res["threshold"]),
                    "low_threshold": float(val_res["low_threshold"]),
                    "nms_iou": 0.35,
                    "contrast_gain": float(val_res["contrast_gain"]),
                    "occupancy_power": 0.0,
                    "track_support": int(val_res["track_support"]),
                    "train_frames": [1, 520],
                    "val_frames": [521, 600],
                    "val_metrics": {k: v for k, v in val_res.items() if k != "score_key"},
                }
                save_center_checkpoint(
                    model,
                    weights_dir / "radar_center_causal.pt",
                    weights_dir / "radar_center_causal.json",
                    meta,
                )
        else:
            print(f"epoch {epoch:2d}/{args.epochs} loss={ep_loss:.4f} ({dt_ep:.1f}s)", flush=True)
        history.append(row)

    summary_path = args.out_dir / f"train_summary_{tag}.json"
    summary_path.write_text(
        json.dumps(
            {
                "config": vars(args) | {"data_root": str(args.data_root), "out_dir": str(args.out_dir)},
                "best_val": {k: v for k, v in best_val.items() if k != "score_key"},
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[done] Best VAL: { {k: v for k, v in best_val.items() if k != 'score_key'} }", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
