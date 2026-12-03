"""Train P1 C4-equivariant RotCausalCenterNet with continuous SO(2) clips & NWD loss.

Strict zero-leakage protocol on SNL Eubank Gate (``data/snl_v2_aligned``):
  - train : frames 1..520 (supervised anchors 31..520 with causal history 1..520)
  - val   : frames 521..600 (80 frames / 657 GT, model selection & TBD calibration)
  - guard : frames 601..616 (untouched)
  - test  : frames 617..899 (NEVER accessed by this script)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.center_causal import (
    ALIGNED_LAGS,
    CausalAffineStack,
    CausalAffineTBDTracker,
    fuse_center_maps,
    local_gain_view,
)
from videosar.datasets.snl import SNLDataset
from videosar.gpu_ops import affine_stack_to_rgb_pair_torch, build_base_pixel_grid, resolve_torch_device
from videosar.metrics import BoxDetection, evaluate_detection_and_froc
from videosar.rot_center_net import (
    RotCausalCenterNet,
    _scale_affine_matrix,
    decode_rot_center_map,
    rot_center_nwd_loss,
    save_rot_center_checkpoint,
)


def _extract_stacks_and_steps(
    frame_paths: Sequence[Path],
    lags: Sequence[int],
    use_affine: bool,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build in-memory uint8 causal stacks ``(T, 1+K, H, W)`` and step matrices ``(T, 3, 3)``."""
    aligner = CausalAffineStack(lags=lags, use_affine=use_affine, device=device)
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_GRAYSCALE)
    if first is None:
        raise FileNotFoundError(f"Failed to read frame: {frame_paths[0]}")
    h, w = first.shape[:2]
    n = len(frame_paths)
    stacks_u8 = np.empty((n, 1 + len(lags), h, w), dtype=np.uint8)
    steps = np.empty((n, 3, 3), dtype=np.float64)
    for t, p in enumerate(frame_paths):
        img = first if t == 0 else cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Failed to read frame: {p}")
        st_t = aligner.push_tensor(img)
        stacks_u8[t] = torch.clamp(torch.round(st_t * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
        steps[t] = aligner.last_step_matrix
    return stacks_u8, steps


def _build_crop_aug_matrix(
    cx_src: float,
    cy_src: float,
    tile: int,
    angle_deg: float,
    scale: float,
    flip_h: bool,
) -> np.ndarray:
    """Return 3x3 affine matrix A mapping original image coords -> rotated/scaled/flipped tile."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad) * scale, math.sin(rad) * scale
    half = 0.5 * float(tile)
    # Translate center to origin -> rotate & scale -> optional horizontal flip -> translate to tile center
    t_to_origin = np.array([[1.0, 0.0, -cx_src], [0.0, 1.0, -cy_src], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot_s = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    flp = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64) if flip_h else np.eye(3, dtype=np.float64)
    t_to_tile = np.array([[1.0, 0.0, half], [0.0, 1.0, half], [0.0, 0.0, 1.0]], dtype=np.float64)
    return t_to_tile @ flp @ rot_s @ t_to_origin


def _transform_boxes_so2(
    boxes: np.ndarray,
    aug_mat: np.ndarray,
    angle_deg: float,
    scale: float,
    tile: int,
) -> np.ndarray:
    """Transform boxes with exact inscribed-ellipse size preservation under SO(2) rotation."""
    if not len(boxes):
        return np.empty((0, 4), dtype=np.float32)
    rad = math.radians(angle_deg)
    c2 = math.cos(rad) ** 2
    s2 = math.sin(rad) ** 2
    out: List[List[float]] = []
    for x0, y0, x1, y1 in boxes:
        cx = 0.5 * float(x0 + x1)
        cy = 0.5 * float(y0 + y1)
        bw = max(1.5, float(x1 - x0))
        bh = max(1.5, float(y1 - y0))
        pt = aug_mat @ np.array([cx, cy, 1.0], dtype=np.float64)
        nx, ny = float(pt[0]), float(pt[1])
        if nx < 2.0 or nx >= tile - 2.0 or ny < 2.0 or ny >= tile - 2.0:
            continue
        nw = scale * math.sqrt(bw * bw * c2 + bh * bh * s2)
        nh = scale * math.sqrt(bw * bw * s2 + bh * bh * c2)
        bx0 = max(0.0, nx - 0.5 * nw)
        by0 = max(0.0, ny - 0.5 * nh)
        bx1 = min(float(tile), nx + 0.5 * nw)
        by1 = min(float(tile), ny + 0.5 * nh)
        if bx1 - bx0 >= 2.0 and by1 - by0 >= 2.0:
            out.append([bx0, by0, bx1, by1])
    if not out:
        return np.empty((0, 4), dtype=np.float32)
    return np.asarray(out, dtype=np.float32)


def _build_copy_paste_clip_bank(
    stacks_u8: np.ndarray,
    boxes_by_fid: Dict[int, np.ndarray],
    train_start: int,
    clip_len: int,
    max_items: int = 1200,
    seed: int = 42,
) -> List[Tuple[np.ndarray, List[np.ndarray]]]:
    """Extract clip-consistent real moving-shadow patches strictly from train frames ``<= 520``."""
    rng = np.random.default_rng(seed)
    n_total, _, h_img, w_img = stacks_u8.shape
    bank: List[Tuple[np.ndarray, List[np.ndarray]]] = []
    min_end = max(train_start, clip_len)
    fids = list(range(min_end, n_total + 1))
    rng.shuffle(fids)
    for fid_end in fids:
        gt_end = boxes_by_fid.get(fid_end, np.empty((0, 4), dtype=np.float32))
        if not len(gt_end):
            continue
        for b_end in gt_end:
            cx_e = 0.5 * float(b_end[0] + b_end[2])
            cy_e = 0.5 * float(b_end[1] + b_end[3])
            # Trace backward across clip_len frames to match same moving shadow
            track_boxes: List[Optional[np.ndarray]] = [None] * clip_len
            track_boxes[-1] = b_end
            cur_cx, cur_cy = cx_e, cy_e
            ok_cnt = 1
            for k in range(clip_len - 2, -1, -1):
                fid_k = fid_end - (clip_len - 1) + k
                gt_k = boxes_by_fid.get(fid_k, np.empty((0, 4), dtype=np.float32))
                if not len(gt_k):
                    continue
                ctrs = 0.5 * (gt_k[:, :2] + gt_k[:, 2:])
                dists = np.hypot(ctrs[:, 0] - cur_cx, ctrs[:, 1] - cur_cy)
                j = int(np.argmin(dists))
                if dists[j] <= 18.0:
                    track_boxes[k] = gt_k[j]
                    cur_cx, cur_cy = float(ctrs[j, 0]), float(ctrs[j, 1])
                    ok_cnt += 1
            if ok_cnt < max(2, clip_len - 1):
                continue
            valid_bs = np.stack([b for b in track_boxes if b is not None], axis=0)
            pad = 6
            x0 = max(0, int(math.floor(float(valid_bs[:, 0].min()))) - pad)
            y0 = max(0, int(math.floor(float(valid_bs[:, 1].min()))) - pad)
            x1 = min(w_img, int(math.ceil(float(valid_bs[:, 2].max()))) + pad)
            y1 = min(h_img, int(math.ceil(float(valid_bs[:, 3].max()))) + pad)
            pw, ph = x1 - x0, y1 - y0
            if pw < 10 or ph < 10 or pw > 84 or ph > 84:
                continue
            patch_clip = np.empty((clip_len, stacks_u8.shape[1], ph, pw), dtype=np.uint8)
            rel_boxes: List[np.ndarray] = []
            for k in range(clip_len):
                fid_k = fid_end - (clip_len - 1) + k
                patch_clip[k] = stacks_u8[fid_k - 1, :, y0:y1, x0:x1]
                bk = track_boxes[k]
                if bk is not None:
                    rel_boxes.append(np.array([bk[0] - x0, bk[1] - y0, bk[2] - x0, bk[3] - y0], dtype=np.float32))
                else:
                    rel_boxes.append(np.empty((0,), dtype=np.float32))
            bank.append((patch_clip, rel_boxes))
            if len(bank) >= max_items:
                return bank
    return bank


def _paste_shadow_clips(
    clip_arr: np.ndarray,
    boxes_list: List[np.ndarray],
    bank: Sequence[Tuple[np.ndarray, List[np.ndarray]]],
    rng: np.random.Generator,
    max_pastes: int = 3,
) -> None:
    """Paste 1..max_pastes real moving-shadow clips onto a single ``(L, 7, tile, tile)`` clip."""
    if not bank:
        return
    clip_len, _, tile, _ = clip_arr.shape
    n_paste = int(rng.integers(1, max_pastes + 1))
    for _ in range(n_paste):
        p_clip_u8, rel_boxes = bank[int(rng.integers(len(bank)))]
        k_rot = int(rng.integers(0, 4))
        flip_h = bool(rng.random() < 0.5)
        p_f = p_clip_u8.astype(np.float32) * (1.0 / 255.0)
        ph, pw = p_f.shape[-2], p_f.shape[-1]
        if k_rot:
            p_f = np.rot90(p_f, k=k_rot, axes=(-2, -1))
        if flip_h:
            p_f = p_f[..., ::-1]
        ph_n, pw_n = p_f.shape[-2], p_f.shape[-1]
        if ph_n >= tile - 8 or pw_n >= tile - 8:
            continue

        # Smooth cosine feather alpha mask to avoid harsh rectangle seams
        wy = np.sin(np.linspace(0.0, math.pi, ph_n, dtype=np.float32))
        wx = np.sin(np.linspace(0.0, math.pi, pw_n, dtype=np.float32))
        alpha = np.clip(np.outer(wy, wx) * 1.6, 0.0, 1.0)[None, :, :]  # (1, ph_n, pw_n)

        tx = int(rng.integers(4, tile - pw_n - 4))
        ty = int(rng.integers(4, tile - ph_n - 4))

        # Check overlap with existing GT boxes on final frame
        cand_end = boxes_list[-1]
        if len(cand_end):
            cx_p, cy_p = tx + 0.5 * pw_n, ty + 0.5 * ph_n
            ctrs = 0.5 * (cand_end[:, :2] + cand_end[:, 2:])
            if float(np.hypot(ctrs[:, 0] - cx_p, ctrs[:, 1] - cy_p).min()) < 16.0:
                continue

        # Match local background mean to destination region while preserving temporal shadow deficit
        src_bg = float(np.median(p_f[:, 0]))
        dst_bg = float(np.median(clip_arr[:, 0, ty : ty + ph_n, tx : tx + pw_n]))
        delta_bg = dst_bg - src_bg

        for k in range(clip_len):
            shifted = np.clip(p_f[k] + delta_bg, 0.0, 1.0)
            clip_arr[k, :, ty : ty + ph_n, tx : tx + pw_n] = (
                (1.0 - alpha) * clip_arr[k, :, ty : ty + ph_n, tx : tx + pw_n] + alpha * shifted
            )
            rb = rel_boxes[k]
            if rb.size == 4:
                x0, y0, x1, y1 = float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3])
                ch, cw = ph, pw
                for _ in range(k_rot):
                    x0, y0, x1, y1 = y0, cw - x1, y1, cw - x0
                    ch, cw = cw, ch
                if flip_h:
                    x0, x1 = cw - x1, cw - x0
                nb = np.array([[tx + x0, ty + y0, tx + x1, ty + y1]], dtype=np.float32)
                boxes_list[k] = np.concatenate((boxes_list[k], nb), axis=0) if len(boxes_list[k]) else nb


def _sample_clip_batch(
    stacks_u8: np.ndarray,
    steps_mat: np.ndarray,
    boxes_by_fid: Dict[int, np.ndarray],
    train_start: int,
    batch_size: int,
    clip_len: int,
    tile: int,
    rng: np.random.Generator,
    so2_prob: float = 0.35,
    cp_bank: Sequence[Tuple[np.ndarray, List[np.ndarray]]] = (),
    cp_prob: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, List[List[np.ndarray]]]:
    """Sample ``(B, L, 7, tile, tile)`` causal clips: 65% sharp D4 (zero blur) + 35% bicubic SO(2) + Copy-Paste."""
    n_total, c_ch, h_img, w_img = stacks_u8.shape
    min_end = max(train_start, clip_len)
    fids = np.arange(min_end, n_total + 1, dtype=np.int64)
    weights = np.where(fids >= 150, 1.6, 1.0).astype(np.float64)
    weights /= weights.sum()

    clip_arr = np.empty((batch_size, clip_len, c_ch, tile, tile), dtype=np.float32)
    step_arr = np.empty((batch_size, clip_len, 2, 3), dtype=np.float32)
    boxes_per_step: List[List[np.ndarray]] = [[np.empty((0, 4), dtype=np.float32) for _ in range(batch_size)] for _ in range(clip_len)]

    margin = int(tile * 0.42)
    roi_half = int(math.ceil(0.5 * tile * 1.45 / 0.88)) + 4
    for bi in range(batch_size):
        fid_end = int(rng.choice(fids, p=weights))
        gt_end = boxes_by_fid.get(fid_end, np.empty((0, 4), dtype=np.float32))
        if len(gt_end) and rng.random() < 0.85:
            pick = gt_end[int(rng.integers(len(gt_end)))]
            cx = 0.5 * float(pick[0] + pick[2]) + float(rng.uniform(-0.30 * tile, 0.30 * tile))
            cy = 0.5 * float(pick[1] + pick[3]) + float(rng.uniform(-0.30 * tile, 0.30 * tile))
        else:
            cx = float(rng.uniform(margin, max(margin + 1, w_img - margin)))
            cy = float(rng.uniform(margin, max(margin + 1, h_img - margin)))

        use_so2 = bool(rng.random() < so2_prob)
        flip_h = bool(rng.random() < 0.5)

        if not use_so2:
            # Exact sharp D4 crop (ZERO bilinear interpolation -> preserves crisp native SAR speckle!)
            left = int(np.clip(math.floor(cx - 0.5 * tile), 0, w_img - tile))
            top = int(np.clip(math.floor(cy - 0.5 * tile), 0, h_img - tile))
            k_rot = int(rng.integers(0, 4))
            # Construct exact 3x3 matrix matching slice(left,top) -> rot90(k_rot CCW) -> flip_h
            t0 = np.array([[1.0, 0.0, -float(left)], [0.0, 1.0, -float(top)], [0.0, 0.0, 1.0]], dtype=np.float64)
            r_mat = np.eye(3, dtype=np.float64)
            for _ in range(k_rot):
                # (x, y) -> (y, tile - 1 - x)
                r90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, float(tile - 1)], [0.0, 0.0, 1.0]], dtype=np.float64)
                r_mat = r90 @ r_mat
            flp = np.array([[-1.0, 0.0, float(tile - 1)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64) if flip_h else np.eye(3, dtype=np.float64)
            aug_mat = flp @ r_mat @ t0
            aug_inv = np.linalg.inv(aug_mat)
            angle_deg = float(-90 * k_rot)
            scale = 1.0
        else:
            cx = float(np.clip(cx, 0.35 * tile, w_img - 0.35 * tile))
            cy = float(np.clip(cy, 0.35 * tile, h_img - 0.35 * tile))
            angle_deg = float(rng.uniform(0.0, 360.0))
            scale = float(rng.uniform(0.90, 1.10))
            aug_mat = _build_crop_aug_matrix(cx, cy, tile, angle_deg, scale, flip_h)
            aug_inv = np.linalg.inv(aug_mat)
            rx0 = max(0, int(math.floor(cx)) - roi_half)
            ry0 = max(0, int(math.floor(cy)) - roi_half)
            rx1 = min(w_img, int(math.ceil(cx)) + roi_half)
            ry1 = min(h_img, int(math.ceil(cy)) + roi_half)
            roi_shift = np.array([[1.0, 0.0, float(rx0)], [0.0, 1.0, float(ry0)], [0.0, 0.0, 1.0]], dtype=np.float64)
            aug_roi = (aug_mat @ roi_shift)[:2, :]

        # Consistent clip-level radiometric & contrast randomization
        gain = float(rng.uniform(0.82, 1.20))
        bias = float(rng.uniform(-0.04, 0.04))
        diff_gain = float(rng.uniform(0.75, 1.30))
        noise_std = float(rng.uniform(0.0, 0.010))

        cur_boxes_clip: List[np.ndarray] = []
        for k in range(clip_len):
            fid = fid_end - (clip_len - 1) + k
            if not use_so2:
                patch_u8 = stacks_u8[fid - 1, :, top : top + tile, left : left + tile]
                if k_rot:
                    patch_u8 = np.rot90(patch_u8, k=k_rot, axes=(-2, -1))
                if flip_h:
                    patch_u8 = patch_u8[..., ::-1]
                st_f = np.ascontiguousarray(patch_u8).astype(np.float32) * (1.0 / 255.0)
            else:
                roi_u8 = stacks_u8[fid - 1, :, ry0:ry1, rx0:rx1]
                st_hwc = np.ascontiguousarray(np.transpose(roi_u8, (1, 2, 0)))
                w0 = cv2.warpAffine(
                    st_hwc[..., :4],
                    aug_roi,
                    (tile, tile),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                w1 = cv2.warpAffine(
                    st_hwc[..., 4:],
                    aug_roi,
                    (tile, tile),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                warped_hwc = np.concatenate((w0, w1), axis=-1)
                st_f = np.transpose(warped_hwc, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)

            clip_arr[bi, k] = np.clip(st_f, 0.0, 1.0)
            m_conj = aug_mat @ steps_mat[fid - 1] @ aug_inv
            step_arr[bi, k] = _scale_affine_matrix(m_conj, 2)
            gt_k = boxes_by_fid.get(fid, np.empty((0, 4), dtype=np.float32))
            cur_boxes_clip.append(_transform_boxes_so2(gt_k, aug_mat, angle_deg, scale, tile))

        if cp_bank and rng.random() < cp_prob:
            _paste_shadow_clips(clip_arr[bi], cur_boxes_clip, cp_bank, rng, max_pastes=3)

        # Apply shared radiometric jitter after Copy-Paste so pasted & native shadows share contrast
        for k in range(clip_len):
            st_f = clip_arr[bi, k]
            cur = st_f[0:1]
            st_f[1:] = cur + diff_gain * (st_f[1:] - cur)
            st_f = st_f * gain + bias
            if noise_std > 0.0:
                st_f = st_f + rng.normal(0.0, noise_std, size=st_f.shape).astype(np.float32)
            clip_arr[bi, k] = np.clip(st_f, 0.0, 1.0)
            boxes_per_step[k][bi] = cur_boxes_clip[k]

    return clip_arr, step_arr, boxes_per_step


def _evaluate_val_streaming(
    model: RotCausalCenterNet,
    val_stacks_u8: np.ndarray,
    val_steps: np.ndarray,
    val_gts: List[BoxDetection],
    device: torch.device,
) -> Dict[str, object]:
    """Run streaming causal inference on val 521..600 comparing raw vs 1.35x gain fusion."""
    model.eval()
    n_val, _, h, w = val_stacks_u8.shape
    gh, gw = (h + 1) // model.out_stride, (w + 1) // model.out_stride
    s2_grid = build_base_pixel_grid(gh, gw, device, dtype=torch.float32)
    use_amp = device.type == "cuda"

    state: Optional[torch.Tensor] = None
    state_g: Optional[torch.Tensor] = None
    maps_raw: List[torch.Tensor] = []
    maps_gain: List[torch.Tensor] = []
    with torch.inference_mode():
        for t in range(n_val):
            st_t = (torch.from_numpy(val_stacks_u8[t]).to(device=device, dtype=torch.float32) * (1.0 / 255.0)).unsqueeze(0)
            b_in = torch.cat((st_t, local_gain_view(st_t, 1.35)), dim=0)
            step_m = _scale_affine_matrix(val_steps[t], model.out_stride)[None]
            prev_b = torch.cat((state, state_g), dim=0) if (state is not None and state_g is not None) else None
            step_b = np.concatenate((step_m, step_m), axis=0) if prev_b is not None else None
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_b, next_b = model.forward_step(
                    b_in,
                    prev_state=prev_b,
                    step_matrices_b23=step_b,
                    base_grid_hw3=s2_grid,
                )
            state, state_g = next_b[0:1], next_b[1:2]
            p0 = pred_b[0:1].float()
            p1 = pred_b[1:2].float()
            maps_raw.append(p0[0].cpu())
            maps_gain.append(fuse_center_maps([p0, p1])[0].cpu())

    best: Dict[str, object] = {"score_key": -1.0, "map50": 0.0, "map30": 0.0, "f1_50": 0.0, "threshold": 0.15, "contrast_gain": 0.0}
    for c_gain, mlist in ((0.0, maps_raw), (1.35, maps_gain)):
        cands = [decode_rot_center_map(model, pm.to(device), h, w, score_thresh=0.03, nms_iou=0.35, max_candidates=256) for pm in mlist]
        for th in (0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.26, 0.32, 0.38):
            preds: List[BoxDetection] = []
            for t, (b, s) in enumerate(cands):
                keep = s >= th
                for box, sc in zip(b[keep], s[keep]):
                    preds.append(BoxDetection(t + 1, float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc), 0, -1))
            m50 = evaluate_detection_and_froc(preds, val_gts, num_frames=n_val, iou_threshold=0.50)
            m30 = evaluate_detection_and_froc(preds, val_gts, num_frames=n_val, iou_threshold=0.30)
            tp, fp, fn = int(m50["tp"]), int(m50["fp"]), int(m50["fn"])
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            ap50 = float(m50["ap"])
            ap30 = float(m30["ap"])
            fa = float(m50["fa_per_frame"])
            r1 = float(m50.get("froc", {}).get("1.0", 0.0))
            fa_pen = max(0.0, fa - 12.0) * 0.002
            score_key = ap50 + 0.45 * f1 + 0.35 * ap30 + 0.25 * r1 - fa_pen
            if score_key > float(best["score_key"]):
                best = {
                    "score_key": score_key,
                    "contrast_gain": float(c_gain),
                    "threshold": float(th),
                    "map50": ap50,
                    "map30": ap30,
                    "f1_50": float(f1),
                    "precision": float(m50["precision"]),
                    "recall": float(m50["recall"]),
                    "fa_per_frame": fa,
                    "recall_1fa": r1,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "cands": cands,
                    "maps": mlist,
                }
    return best


def _calibrate_tbd_on_val(
    model: RotCausalCenterNet,
    val_stacks_u8: np.ndarray,
    val_steps: np.ndarray,
    val_cands: List[Tuple[np.ndarray, np.ndarray]],
    val_maps: List[torch.Tensor],
    val_gts: List[BoxDetection],
    device: torch.device,
) -> Dict[str, object]:
    """Calibrate CausalAffineTBDTracker strictly on val 521..600."""
    n_val, _, h, w = val_stacks_u8.shape
    shadow_maps_list: List[Tuple[np.ndarray, np.ndarray]] = []
    for t in range(n_val):
        st_t = torch.from_numpy(val_stacks_u8[t]).to(device=device, dtype=torch.float32) * (1.0 / 255.0)
        _, _, sm = affine_stack_to_rgb_pair_torch(st_t, need_unsigned=False, need_signed=False, return_shadow_maps=True)
        assert sm is not None
        shadow_maps_list.append(sm)

    best: Dict[str, object] = {"score_key": -1.0}
    for out_th in (0.06, 0.08, 0.10, 0.13, 0.16, 0.20):
        for vel_lead in (0.0, 0.35, 0.50):
            for coast in (0, 1):
                tbd = CausalAffineTBDTracker(
                    cand_min=0.03,
                    out_thresh=out_th,
                    init_gate_px=15.0,
                    track_gate_px=8.5,
                    max_age=4,
                    min_disp_gnd=2.5,
                    min_speed_gnd=0.6,
                    box_smooth=0.50,
                    vel_lead=vel_lead,
                    coast_frames=coast,
                    tbd_probe=True,
                    unconf_mult=0.60,
                    static_mult=0.25,
                    boost_coeff=0.05,
                    post_nms_iou=0.40,
                )
                preds: List[BoxDetection] = []
                for t in range(n_val):
                    b, s = val_cands[t]
                    ob, os_arr, tids = tbd.update(
                        val_steps[t],
                        b,
                        s,
                        h,
                        w,
                        shadow_maps=shadow_maps_list[t],
                        center_map=val_maps[t],
                        model=model,  # type: ignore[arg-type]
                    )
                    for box, sc, tid in zip(ob, os_arr, tids):
                        preds.append(BoxDetection(t + 1, float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc), 0, int(tid)))
                m50 = evaluate_detection_and_froc(preds, val_gts, num_frames=n_val, iou_threshold=0.50)
                m30 = evaluate_detection_and_froc(preds, val_gts, num_frames=n_val, iou_threshold=0.30)
                tp, fp, fn = int(m50["tp"]), int(m50["fp"]), int(m50["fn"])
                f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
                ap50 = float(m50["ap"])
                ap30 = float(m30["ap"])
                fa = float(m50["fa_per_frame"])
                r1 = float(m50.get("froc", {}).get("1.0", 0.0))
                fa_pen = max(0.0, fa - 10.0) * 0.003
                score_key = ap50 + 0.45 * f1 + 0.35 * ap30 + 0.30 * r1 - fa_pen
                if score_key > float(best["score_key"]):
                    best = {
                        "score_key": score_key,
                        "out_thresh": out_th,
                        "vel_lead": vel_lead,
                        "coast_frames": coast,
                        "map50": ap50,
                        "map30": ap30,
                        "f1_50": float(f1),
                        "precision": float(m50["precision"]),
                        "recall": float(m50["recall"]),
                        "fa_per_frame": fa,
                        "recall_1fa": r1,
                    }
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description="Train P1 C4-equivariant RotCausalCenterNet on SNL 1..520 -> val 521..600")
    parser.add_argument("--data-root", type=Path, default=Path("data/snl_v2_aligned"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/p1_rot_center"))
    parser.add_argument("--base-ori-ch", type=int, default=24)
    parser.add_argument("--no-gru", action="store_true")
    parser.add_argument("--no-copy-paste", action="store_true")
    parser.add_argument("--so2-prob", type=float, default=0.35)
    parser.add_argument("--train-start", type=int, default=31)
    parser.add_argument("--clip-len", type=int, default=4)
    parser.add_argument("--tile", type=int, default=208)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--steps-per-epoch", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--nwd-scale", type=float, default=6.0)
    parser.add_argument("--eval-interval", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = resolve_torch_device(args.device)
    print(f"[p1_train] device={dev}, base_ori_ch={args.base_ori_ch}, use_gru={not args.no_gru}, epochs={args.epochs}", flush=True)

    # Strict train (1..520) & val (521..600); 601..899 NEVER loaded
    ds_train = SNLDataset(
        args.data_root,
        split="train",
        train_start_frame=1,
        train_end_frame=520,
        guard_gap_frames=0,
        test_end_frame=600,
        normalize_db=False,
    )
    ds_val = SNLDataset(
        args.data_root,
        split="test",
        train_start_frame=1,
        train_end_frame=520,
        guard_gap_frames=0,
        test_end_frame=600,
        normalize_db=False,
    )
    seq_tr = ds_train.sequences[0]
    seq_val = ds_val.sequences[0]
    assert len(seq_tr.frame_paths) == 520 and len(seq_val.frame_paths) == 80

    t0 = time.perf_counter()
    train_stacks_u8, train_steps = _extract_stacks_and_steps(seq_tr.frame_paths, ALIGNED_LAGS, True, dev)
    val_stacks_u8, val_steps = _extract_stacks_and_steps(seq_val.frame_paths, ALIGNED_LAGS, True, dev)
    print(f"[p1_train] extracted causal affine stacks in {time.perf_counter() - t0:.1f}s (zero disk .npy)", flush=True)

    boxes_by_fid: Dict[int, np.ndarray] = {}
    for fid, gts in seq_tr.annotations_by_frame.items():
        boxes_by_fid[int(fid)] = np.asarray([[g.x1, g.y1, g.x2, g.y2] for g in gts], dtype=np.float32).reshape(-1, 4)
    val_gts: List[BoxDetection] = [g for gts in seq_val.annotations_by_frame.values() for g in gts]

    cp_bank = (
        []
        if args.no_copy_paste
        else _build_copy_paste_clip_bank(train_stacks_u8, boxes_by_fid, args.train_start, args.clip_len, seed=args.seed)
    )
    print(f"[p1_train] copy-paste clip bank: {len(cp_bank)} real moving-shadow clips (train<=520)", flush=True)

    model = RotCausalCenterNet(base_ori_ch=args.base_ori_ch, use_gru=not args.no_gru, use_dual_pool=True).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[p1_train] RotCausalCenterNet params={n_params / 1e6:.3f}M", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    s2_tile = args.tile // 2
    s2_grid = build_base_pixel_grid(s2_tile, s2_tile, dev, dtype=torch.float32)

    weights_dir = args.out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_val: Dict[str, object] = {"score_key": -1.0}
    best_state_dict = None
    history: List[Dict[str, object]] = []

    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(args.steps_per_epoch):
            clip_np, step_np, boxes_seq = _sample_clip_batch(
                train_stacks_u8,
                train_steps,
                boxes_by_fid,
                args.train_start,
                args.batch_size,
                args.clip_len,
                args.tile,
                rng,
                so2_prob=args.so2_prob,
                cp_bank=cp_bank,
                cp_prob=0.65 if cp_bank else 0.0,
            )
            clip_t = torch.from_numpy(clip_np).to(dev)  # (B, L, 7, tile, tile)
            optimizer.zero_grad(set_to_none=True)
            state: Optional[torch.Tensor] = None
            loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
            sup_steps = 0
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                for k in range(args.clip_len):
                    if k == 0 and args.clip_len >= 4:
                        with torch.no_grad():
                            _, state = model.forward_step(
                                clip_t[:, k],
                                prev_state=None,
                                step_matrices_b23=None,
                                base_grid_hw3=s2_grid,
                            )
                        state = state.detach()
                        continue
                    pred_k, state = model.forward_step(
                        clip_t[:, k],
                        prev_state=state,
                        step_matrices_b23=step_np[:, k] if state is not None else None,
                        base_grid_hw3=s2_grid,
                    )
                    if k >= max(0, args.clip_len - 3):
                        loss_k = rot_center_nwd_loss(
                            model,
                            pred_k.float(),
                            boxes_seq[k],
                            args.tile,
                            args.tile,
                            nwd_scale=args.nwd_scale,
                            rank_peaks=True,
                        )
                        loss_acc = loss_acc + loss_k
                        sup_steps += 1
                loss = loss_acc / float(max(1, sup_steps))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.detach().item())

        scheduler.step()
        mean_loss = ep_loss / float(args.steps_per_epoch)

        if ep % args.eval_interval == 0 or ep == args.epochs:
            val_res = _evaluate_val_streaming(model, val_stacks_u8, val_steps, val_gts, dev)
            rec = {
                "epoch": ep,
                "train_loss": round(mean_loss, 4),
                "val_map50": round(float(val_res["map50"]), 4),
                "val_map30": round(float(val_res["map30"]), 4),
                "val_f1_50": round(float(val_res["f1_50"]), 4),
                "val_fa": round(float(val_res["fa_per_frame"]), 2),
                "val_r1fa": round(float(val_res["recall_1fa"]), 4),
                "val_th": float(val_res["threshold"]),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }
            history.append(rec)
            print(
                f"[ep {ep:02d}/{args.epochs}] loss={mean_loss:.4f} | "
                f"val mAP@0.5={val_res['map50']:.4f} mAP@0.3={val_res['map30']:.4f} "
                f"F1={val_res['f1_50']:.4f} FA={val_res['fa_per_frame']:.2f} "
                f"R@1FA={val_res['recall_1fa']:.4f} th={val_res['threshold']:.2f}",
                flush=True,
            )
            if float(val_res["score_key"]) > float(best_val["score_key"]):
                best_val = {k: v for k, v in val_res.items() if k not in {"cands", "maps"}}
                best_val["best_epoch"] = ep
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_rot_center_checkpoint(
                    model,
                    weights_dir / "rot_center_causal.pt",
                    weights_dir / "rot_center_causal.json",
                    {
                        "threshold": float(val_res["threshold"]),
                        "contrast_gain": float(val_res.get("contrast_gain", 0.0)),
                        "nms_iou": 0.35,
                        "occupancy_power": 0.0,
                        "use_affine": True,
                        "lags": list(ALIGNED_LAGS),
                        "tbd_enabled": False,
                        "best_epoch": ep,
                        "val_metrics": best_val,
                        "train_frames": [1, 520],
                        "val_frames": [521, 600],
                    },
                )
        else:
            print(f"[ep {ep:02d}/{args.epochs}] loss={mean_loss:.4f} elapsed={time.perf_counter() - t_start:.1f}s", flush=True)

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        model.to(dev).eval()

    # Final val pass & TBD calibration strictly on val 521..600
    final_val = _evaluate_val_streaming(model, val_stacks_u8, val_steps, val_gts, dev)
    tbd_best = _calibrate_tbd_on_val(
        model,
        val_stacks_u8,
        val_steps,
        final_val["cands"],  # type: ignore[arg-type]
        final_val["maps"],   # type: ignore[arg-type]
        val_gts,
        dev,
    )
    print(
        f"[p1_tbd_val] out_th={tbd_best['out_thresh']:.2f} vel_lead={tbd_best['vel_lead']:.2f} "
        f"coast={tbd_best['coast_frames']} | val mAP@0.5={tbd_best['map50']:.4f} "
        f"mAP@0.3={tbd_best['map30']:.4f} F1={tbd_best['f1_50']:.4f} "
        f"FA={tbd_best['fa_per_frame']:.2f} R@1FA={tbd_best['recall_1fa']:.4f}",
        flush=True,
    )

    tbd_meta = {
        "weights": "rot_center_causal.pt",
        "architecture": "rot_center_causal",
        "base_ori_ch": model.base_ori_ch,
        "use_gru": model.use_gru,
        "use_dual_pool": model.use_dual_pool,
        "out_stride": model.out_stride,
        "threshold": float(tbd_best["out_thresh"]),
        "contrast_gain": float(final_val.get("contrast_gain", 0.0)),
        "nms_iou": 0.35,
        "occupancy_power": 0.0,
        "use_affine": True,
        "lags": list(ALIGNED_LAGS),
        "tbd_enabled": True,
        "tbd_config": {
            "cand_min": 0.03,
            "center_decode_thresh": 0.03,
            "out_thresh": float(tbd_best["out_thresh"]),
            "init_gate_px": 15.0,
            "track_gate_px": 8.5,
            "max_age": 4,
            "min_disp_gnd": 2.5,
            "min_speed_gnd": 0.6,
            "box_smooth": 0.50,
            "vel_lead": float(tbd_best["vel_lead"]),
            "coast_frames": int(tbd_best["coast_frames"]),
            "tbd_probe": True,
            "unconf_mult": 0.60,
            "static_mult": 0.25,
            "boost_coeff": 0.05,
            "post_nms_iou": 0.40,
        },
        "best_epoch": int(best_val.get("best_epoch", args.epochs)),
        "val_metrics_raw": best_val,
        "val_metrics_tbd": tbd_best,
        "train_frames": [1, 520],
        "val_frames": [521, 600],
    }
    (weights_dir / "rot_center_tbd.json").write_text(json.dumps(tbd_meta, indent=2), encoding="utf-8")
    (args.out_dir / "train_history.json").write_text(
        json.dumps({"history": history, "best_val_raw": best_val, "best_val_tbd": tbd_best}, indent=2),
        encoding="utf-8",
    )
    print(f"[p1_train] Done in {time.perf_counter() - t_start:.1f}s. Saved to {weights_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
