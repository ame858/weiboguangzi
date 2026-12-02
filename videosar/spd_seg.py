"""Causal registered multi-interval features & SPD-Conv lightweight shadow segmentation.

Implements Module 3 from the Video-SAR shadow survey:
1. Strictly causal subpixel registration + multi-interval frame differences
   ``lags=(1, 3, 5)`` + causal background residual + local ring contrasts.
2. Lossless Space-to-Depth (SPD-Conv, DSENet/DIE style) lightweight U-Net
   encoder-decoder preserving weak small moving-target shadows in early stages.
3. Imbalanced Focal + Dice segmentation loss paired with multi-target Gaussian
   center-heatmap supervision and probability-weighted centroid decoding.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import hashlib

import cv2
import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter, uniform_filter

from videosar.metrics import BoxDetection

MULTI_CONTRAST_WINDOWS: Tuple[Tuple[int, int], ...] = ((3, 9), (5, 15))
FEATURE_CHANNELS = 8


def _estimate_phase_shift(
    prev_spec_conj: np.ndarray,
    cur_spec: np.ndarray,
    shape: Tuple[int, int],
    max_shift: float = 3.5,
) -> Tuple[float, float]:
    """Estimate subpixel translation ``(dy, dx)`` moving ``prev`` onto ``cur``."""
    corr = fft.irfft2(cur_spec * prev_spec_conj, s=shape)
    h, w = shape
    win = int(min(4, max(1, min(h, w) // 8)))
    offs = np.arange(-win, win + 1)
    grid = corr[np.ix_(offs, offs)]
    best = np.array(np.unravel_index(int(np.argmax(grid)), grid.shape), dtype=np.int64) - win
    peak = float(corr[best[0] % h, best[1] % w])
    refined = best.astype(np.float64)
    for axis in range(2):
        step = np.zeros(2, dtype=np.int64)
        step[axis] = 1
        left = float(corr[(best[0] - step[0]) % h, (best[1] - step[1]) % w])
        right = float(corr[(best[0] + step[0]) % h, (best[1] + step[1]) % w])
        denom = left - 2.0 * peak + right
        if denom < -1e-8:
            refined[axis] += float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))
    dy, dx = float(refined[0]), float(refined[1])
    if abs(dy) > max_shift or abs(dx) > max_shift:
        return 0.0, 0.0
    return dy, dx


def _warp_shift(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    if abs(dy) < 1e-3 and abs(dx) < 1e-3:
        return img
    m = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    h, w = img.shape[:2]
    return cv2.warpAffine(
        img,
        m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def extract_causal_multiscale_features(
    frames: np.ndarray,
    *,
    register: bool = True,
    bg_window: int = 15,
    lags: Tuple[int, int, int] = (1, 3, 5),
) -> np.ndarray:
    """Build strictly causal 8-channel ``(T, 8, H, W)`` float32 feature tensor.

    Channels for frame ``t`` (computed solely from ``frames[0..t]``):
      0: ``log1p(5 * I_t) / log1p(5)`` normalized log intensity
      1: ``I_{t-lag1}^{reg} - I_t`` (fast target darkening)
      2: ``I_{t-lag2}^{reg} - I_t`` (medium-speed multi-interval diff)
      3: ``I_{t-lag3}^{reg} - I_t`` (slow-target multi-interval diff)
      4: ``q75(I_{t-W..t-1}^{reg}) - I_t`` (causal aligned background deficit)
      5: ``ring_3_9(log_I_t)`` local inner/outer ring shadow deficit
      6: ``ring_5_15(log_I_t)`` wider local ring shadow deficit
      7: ``local_z_25`` local spatial standardization deficit
    """
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 1:
        raise ValueError("Expected (T, H, W) grayscale frames.")
    if arr.size and float(arr.max()) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    n_frames, height, width = arr.shape
    log_scale = float(np.log1p(5.0))
    log_frames = (np.log1p(5.0 * arr) / log_scale).astype(np.float32)

    out = np.zeros((n_frames, FEATURE_CHANNELS, height, width), dtype=np.float32)
    out[:, 0] = log_frames

    # Purely intra-frame spatial local contrasts written directly to reduce peak RAM
    for idx_w, (inner, outer) in enumerate(MULTI_CONTRAST_WINDOWS):
        c_box = uniform_filter(log_frames, size=(1, inner, inner), mode="reflect")
        s_box = uniform_filter(log_frames, size=(1, outer, outer), mode="reflect")
        ring = (outer ** 2 * s_box - inner ** 2 * c_box) / float(outer ** 2 - inner ** 2)
        out[:, 5 + idx_w] = np.clip(ring - c_box, -0.5, 1.0)
        del c_box, s_box, ring

    mean_25 = uniform_filter(log_frames, size=(1, 25, 25), mode="reflect")
    sq_25 = uniform_filter(log_frames * log_frames, size=(1, 25, 25), mode="reflect")
    std_25 = np.sqrt(np.maximum(sq_25 - mean_25 * mean_25, 0.015 ** 2))
    out[:, 7] = np.clip((mean_25 - log_frames) / std_25, -3.0, 6.0) / 6.0
    del mean_25, sq_25, std_25

    hanning = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    # Two causal tracks: short-lag adjacent alignment + 6-frame same-azimuth cyclic alignment
    max_hist = max(25, bg_window + 1)
    hist_imgs: deque[np.ndarray] = deque(maxlen=max_hist)
    hist_adj_pos: deque[Tuple[float, float]] = deque(maxlen=max_hist)
    hist_cyc_pos: deque[Tuple[float, float]] = deque(maxlen=max_hist)
    cycle_specs: deque[np.ndarray] = deque(maxlen=6)
    prev_spec_conj: Optional[np.ndarray] = None
    cur_adj_pos = (0.0, 0.0)
    cur_cyc_pos = (0.0, 0.0)

    for t in range(n_frames):
        cur_log = log_frames[t]
        if register and min(height, width) >= 32:
            zm = (cur_log - float(cur_log.mean())) * hanning
            spec = fft.rfft2(zm)
            if float(np.linalg.norm(zm)) > 1e-5:
                if prev_spec_conj is not None:
                    dy_a, dx_a = _estimate_phase_shift(prev_spec_conj, spec, (height, width), max_shift=3.0)
                    cur_adj_pos = (cur_adj_pos[0] + dy_a, cur_adj_pos[1] + dx_a)
                if len(cycle_specs) == 6:
                    dy_c, dx_c = _estimate_phase_shift(cycle_specs[0].conj(), spec, (height, width), max_shift=3.5)
                    base_cy, base_cx = hist_cyc_pos[-6]
                    cur_cyc_pos = (base_cy + dy_c, base_cx + dx_c)
            prev_spec_conj = spec.conj()
            cycle_specs.append(spec)

        if t > 0:
            n_hist = len(hist_imgs)
            # Short lags (1, 3) use adjacent alignment; cycle lags (6, 12, 18, 24) use same-phase alignment
            img_l1 = hist_imgs[-1]
            img_l3 = hist_imgs[max(0, n_hist - 3)]
            if register:
                img_l1 = _warp_shift(img_l1, cur_adj_pos[0] - hist_adj_pos[-1][0], cur_adj_pos[1] - hist_adj_pos[-1][1])
                idx3 = max(0, n_hist - 3)
                img_l3 = _warp_shift(img_l3, cur_adj_pos[0] - hist_adj_pos[idx3][0], cur_adj_pos[1] - hist_adj_pos[idx3][1])

            out[t, 1] = np.clip(img_l1 - cur_log, -0.5, 1.0)
            out[t, 2] = np.clip(img_l3 - cur_log, -0.5, 1.0)

            if n_hist >= 6:
                cycle_aligned: List[np.ndarray] = []
                for clag in (6, 12, 18, 24):
                    if n_hist >= clag:
                        im_c = hist_imgs[-clag]
                        if register:
                            cy_p, cx_p = hist_cyc_pos[-clag]
                            im_c = _warp_shift(im_c, cur_cyc_pos[0] - cy_p, cur_cyc_pos[1] - cx_p)
                        cycle_aligned.append(im_c)
                out[t, 3] = np.clip(cycle_aligned[0] - cur_log, -0.5, 1.0)
                bg_stack = np.stack(cycle_aligned, axis=0)
            else:
                # Causal cold-start frames 1..5 before lag=6 is populated
                idx5 = max(0, n_hist - 5)
                img_l5 = hist_imgs[idx5]
                if register:
                    img_l5 = _warp_shift(img_l5, cur_adj_pos[0] - hist_adj_pos[idx5][0], cur_adj_pos[1] - hist_adj_pos[idx5][1])
                out[t, 3] = np.clip(img_l5 - cur_log, -0.5, 1.0)
                bg_stack = np.stack([img_l1, img_l3, img_l5], axis=0)

            k_q75 = int(0.75 * max(bg_stack.shape[0] - 1, 0))
            bg_ref = np.partition(bg_stack, k_q75, axis=0)[k_q75].astype(np.float32)
            out[t, 4] = np.clip(bg_ref - cur_log, -0.2, 1.0)

        hist_imgs.append(cur_log)
        hist_adj_pos.append(cur_adj_pos)
        hist_cyc_pos.append(cur_cyc_pos)

    return out


def compute_channel_stats(feature_batches: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean/std strictly over training tensors (chunked to bound RAM)."""
    total_px = sum(a.shape[0] * a.shape[2] * a.shape[3] for a in feature_batches)
    c = feature_batches[0].shape[1]
    s1 = np.zeros(c, dtype=np.float64)
    s2 = np.zeros(c, dtype=np.float64)
    for a in feature_batches:
        for i in range(0, a.shape[0], 128):
            chunk = a[i : i + 128].astype(np.float64)
            s1 += chunk.sum(axis=(0, 2, 3))
            s2 += np.square(chunk).sum(axis=(0, 2, 3))
    mean = s1 / max(total_px, 1)
    std = np.sqrt(np.maximum(s2 / max(total_px, 1) - mean * mean, 1e-6))
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_features(features: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    m = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(1, -1, 1, 1)
    return (features - m) / np.maximum(s, 1e-5)


def make_center_and_wh_targets(
    masks: np.ndarray,
    sigma_scale: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render Gaussian center heatmaps ``(N, H, W)`` and dense box-size maps ``(N, 2, H, W)``."""
    m_arr = np.asarray(masks, dtype=np.float32)
    centers = np.zeros_like(m_arr, dtype=np.float32)
    wh_maps = np.zeros((m_arr.shape[0], 2, m_arr.shape[1], m_arr.shape[2]), dtype=np.float32)
    h, w = m_arr.shape[1:]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    for i in range(m_arr.shape[0]):
        binary = (m_arr[i] > 0.5).astype(np.uint8)
        if binary.max() == 0:
            continue
        n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for lbl in range(1, n_lbl):
            bw = float(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = float(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx = float(centroids[lbl, 0])
            cy = float(centroids[lbl, 1])
            ix = int(np.clip(round(cx), 0, w - 1))
            iy = int(np.clip(round(cy), 0, h - 1))
            sx = max(1.25, sigma_scale * bw)
            sy = max(1.25, sigma_scale * bh)
            blob = np.exp(-0.5 * (((xx - float(ix)) / sx) ** 2 + ((yy - float(iy)) / sy) ** 2))
            blob[iy, ix] = 1.0
            stronger = blob >= centers[i]
            centers[i] = np.maximum(centers[i], blob)
            wh_maps[i, 0, stronger] = bw
            wh_maps[i, 1, stronger] = bh
    return centers, wh_maps


def make_box_supervision_targets(
    shape: Tuple[int, int],
    boxes_per_frame: Sequence[Sequence[BoxDetection]],
    sigma_scale: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render per-box masks, CenterNet Gaussian peaks, exact WH, and subpixel offsets.

    Unlike connected-component target extraction, rendering each ``BoxDetection``
    independently avoids merging adjacent vehicles into oversized width targets
    and pins exact ``1.0`` peaks at rounded integer grid coordinates ``(ix, iy)``
    with subpixel offsets ``(cx - ix, cy - iy)``.
    """
    n_frames = len(boxes_per_frame)
    h, w = int(shape[0]), int(shape[1])
    masks = np.zeros((n_frames, h, w), dtype=np.float32)
    centers = np.zeros((n_frames, h, w), dtype=np.float32)
    wh_maps = np.zeros((n_frames, 2, h, w), dtype=np.float32)
    offset_maps = np.zeros((n_frames, 2, h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    for i, boxes in enumerate(boxes_per_frame):
        for b in boxes:
            bw = max(float(b.x2) - float(b.x1), 2.0)
            bh = max(float(b.y2) - float(b.y1), 2.0)
            cx = float(np.clip(0.5 * (float(b.x1) + float(b.x2)), 0.0, w - 1.0))
            cy = float(np.clip(0.5 * (float(b.y1) + float(b.y2)), 0.0, h - 1.0))
            ix = int(np.clip(round(cx), 0, w - 1))
            iy = int(np.clip(round(cy), 0, h - 1))

            rx = max(1, int(round(max(1.5, 0.48 * bw))))
            ry = max(1, int(round(max(1.5, 0.48 * bh))))
            cv2.ellipse(masks[i], (ix, iy), (rx, ry), 0.0, 0.0, 360.0, 1.0, -1)

            sx = max(1.25, sigma_scale * bw)
            sy = max(1.25, sigma_scale * bh)
            blob = np.exp(-0.5 * (((xx - float(ix)) / sx) ** 2 + ((yy - float(iy)) / sy) ** 2))
            blob[iy, ix] = 1.0
            stronger = blob >= centers[i]
            centers[i] = np.maximum(centers[i], blob)
            wh_maps[i, 0, stronger] = bw
            wh_maps[i, 1, stronger] = bh
            offset_maps[i, 0, stronger] = np.clip(cx - xx[stronger], -4.0, 4.0)
            offset_maps[i, 1, stronger] = np.clip(cy - yy[stronger], -4.0, 4.0)

    return masks, centers, wh_maps, offset_maps


def make_gaussian_center_targets(masks: np.ndarray, sigma_scale: float = 0.35) -> np.ndarray:
    """Render multi-target Gaussian center heatmaps ``(N, H, W)`` from binary masks."""
    centers, _ = make_center_and_wh_targets(masks, sigma_scale=sigma_scale)
    return centers


def build_spd_shadow_model(
    in_channels: int = FEATURE_CHANNELS,
    base_ch: int = 32,
    center_head: bool = True,
    box_wh_head: bool = False,
    offset_head: bool = False,
):
    """Instantiate lightweight SPD-Conv encoder-decoder (DIE-inspired lossless downsampling)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SEBlock(nn.Module):
        def __init__(self, ch: int, reduction: int = 4) -> None:
            super().__init__()
            mid = max(4, ch // reduction)
            self.fc1 = nn.Conv2d(ch, mid, 1)
            self.fc2 = nn.Conv2d(mid, ch, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = x.mean(dim=(-2, -1), keepdim=True)
            w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
            return x * w

    class ResSEBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_c)
            self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_c)
            self.se = SEBlock(out_c)
            self.skip = (
                nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c))
                if in_c != out_c
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = F.silu(self.bn1(self.conv1(x)))
            out = self.se(self.bn2(self.conv2(out)))
            return F.silu(out + self.skip(x))

    class SPDConvDown(nn.Module):
        """Space-to-Depth (2x2 -> 4C) + non-strided 3x3 conv (zero small-shadow loss)."""

        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_c * 4, out_c, 3, stride=1, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(out_c)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            spd = torch.cat(
                [
                    x[..., 0::2, 0::2],
                    x[..., 1::2, 0::2],
                    x[..., 0::2, 1::2],
                    x[..., 1::2, 1::2],
                ],
                dim=1,
            )
            return F.silu(self.bn(self.conv(spd)))

    class MultiScaleContext(nn.Module):
        def __init__(self, ch: int) -> None:
            super().__init__()
            b_ch = max(16, ch // 3)
            self.b1 = nn.Sequential(nn.Conv2d(ch, b_ch, 3, padding=1, dilation=1, bias=False), nn.BatchNorm2d(b_ch), nn.SiLU())
            self.b2 = nn.Sequential(nn.Conv2d(ch, b_ch, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(b_ch), nn.SiLU())
            self.b3 = nn.Sequential(nn.Conv2d(ch, b_ch, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(b_ch), nn.SiLU())
            self.fuse = nn.Sequential(nn.Conv2d(b_ch * 3, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.SiLU())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            cat = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
            return x + self.fuse(cat)

    class SPDShadowNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c0, c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
            self.stem = ResSEBlock(in_channels, c0)
            self.down1 = nn.Sequential(SPDConvDown(c0, c1), ResSEBlock(c1, c1))
            self.down2 = nn.Sequential(SPDConvDown(c1, c2), ResSEBlock(c2, c2))
            self.down3 = nn.Sequential(SPDConvDown(c2, c3), MultiScaleContext(c3))

            self.dec2 = ResSEBlock(c3 + c2, c2)
            self.dec1 = ResSEBlock(c2 + c1, c1)
            self.dec0 = ResSEBlock(c1 + c0, c0)

            if center_head and box_wh_head and offset_head:
                out_ch = 6
            elif center_head and box_wh_head:
                out_ch = 4
            elif center_head:
                out_ch = 2
            else:
                out_ch = 1
            self.head = nn.Conv2d(c0, out_ch, 1)
            # Initialize foreground/center bias for stable sparse shadow training
            nn.init.constant_(self.head.bias, -2.5)
            if out_ch >= 4:
                with torch.no_grad():
                    self.head.bias[2].fill_(2.0)
                    self.head.bias[3].fill_(2.5)
            if out_ch >= 6:
                with torch.no_grad():
                    self.head.bias[4].fill_(0.0)
                    self.head.bias[5].fill_(0.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[-2:]
            pad_h = (-h) % 8
            pad_w = (-w) % 8
            if pad_h or pad_w:
                x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
            s0 = self.stem(x)
            s1 = self.down1(s0)
            s2 = self.down2(s1)
            s3 = self.down3(s2)

            d2 = self.dec2(torch.cat([F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
            d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            d0 = self.dec0(torch.cat([F.interpolate(d1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
            out = self.head(d0)
            return out[:, :, :h, :w]

    return SPDShadowNet()


def spd_loss(
    logits: "torch.Tensor",
    mask_targets: "torch.Tensor",
    center_targets: Optional["torch.Tensor"] = None,
    wh_targets: Optional["torch.Tensor"] = None,
    offset_targets: Optional["torch.Tensor"] = None,
    *,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.62,
):
    """Combined Focal + Dice mask loss + CenterNet heatmap, WH, offset & DIoU box loss."""
    import torch
    import torch.nn.functional as F

    mask_logits = logits[:, 0]
    bce = F.binary_cross_entropy_with_logits(mask_logits, mask_targets, reduction="none")
    prob = mask_logits.sigmoid()
    pt = torch.where(mask_targets > 0.5, prob, 1.0 - prob)
    alpha_t = torch.where(mask_targets > 0.5, focal_alpha, 1.0 - focal_alpha)
    focal = (alpha_t * ((1.0 - pt).clamp_min(1e-4) ** focal_gamma) * bce).mean()

    inter = (prob * mask_targets).sum(dim=(1, 2))
    denom = prob.sum(dim=(1, 2)) + mask_targets.sum(dim=(1, 2))
    dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    total = 2.2 * focal + 0.75 * dice

    if center_targets is not None and logits.shape[1] >= 2:
        c_prob = logits[:, 1].sigmoid().clamp(1e-4, 1.0 - 1e-4)
        pos_inds = center_targets >= 0.90
        neg_weights = (1.0 - center_targets) ** 4
        pos_loss = -((1.0 - c_prob) ** 2) * torch.log(c_prob) * pos_inds
        neg_loss = -(c_prob ** 2) * torch.log(1.0 - c_prob) * neg_weights * (~pos_inds)
        num_pos = pos_inds.sum().clamp_min(1.0)
        c_loss = (pos_loss.sum() + neg_loss.sum()) / num_pos
        total = total + 0.85 * c_loss

    if wh_targets is not None and center_targets is not None and logits.shape[1] >= 4:
        pos_spatial = center_targets >= 0.65
        if bool(pos_spatial.any()):
            pred_wh = F.softplus(logits[:, 2:4]) + 1.0
            pos_wh = pos_spatial.unsqueeze(1).expand_as(wh_targets)
            wh_loss = F.smooth_l1_loss(pred_wh[pos_wh], wh_targets[pos_wh])
            total = total + 0.45 * wh_loss

            if offset_targets is not None and logits.shape[1] >= 6:
                pred_off = 4.0 * torch.tanh(logits[:, 4:6])
                off_loss = F.smooth_l1_loss(pred_off[pos_wh], offset_targets[pos_wh])
                total = total + 0.75 * off_loss

                # Differentiable DIoU loss directly optimizes IoU >= 0.50 alignment
                pw = pred_wh[:, 0][pos_spatial]
                ph = pred_wh[:, 1][pos_spatial]
                px = pred_off[:, 0][pos_spatial]
                py = pred_off[:, 1][pos_spatial]
                gw = wh_targets[:, 0][pos_spatial]
                gh = wh_targets[:, 1][pos_spatial]
                gx = offset_targets[:, 0][pos_spatial]
                gy = offset_targets[:, 1][pos_spatial]

                px1, py1, px2, py2 = px - 0.5 * pw, py - 0.5 * ph, px + 0.5 * pw, py + 0.5 * ph
                gx1, gy1, gx2, gy2 = gx - 0.5 * gw, gy - 0.5 * gh, gx + 0.5 * gw, gy + 0.5 * gh
                ix1 = torch.maximum(px1, gx1)
                iy1 = torch.maximum(py1, gy1)
                ix2 = torch.minimum(px2, gx2)
                iy2 = torch.minimum(py2, gy2)
                inter_b = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
                union_b = (pw * ph + gw * gh - inter_b).clamp_min(1e-6)
                iou_b = inter_b / union_b

                cx1 = torch.minimum(px1, gx1)
                cy1 = torch.minimum(py1, gy1)
                cx2 = torch.maximum(px2, gx2)
                cy2 = torch.maximum(py2, gy2)
                c2 = ((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2).clamp_min(1e-6)
                rho2 = (px - gx) ** 2 + (py - gy) ** 2
                diou_loss = (1.0 - iou_b + rho2 / c2).mean()
                total = total + 1.25 * diou_loss
    return total


def decode_spd_outputs(
    mask_probs: np.ndarray,
    center_probs: Optional[np.ndarray],
    *,
    box_wh: Optional[np.ndarray] = None,
    box_offsets: Optional[np.ndarray] = None,
    mask_thresh: float = 0.45,
    center_thresh: float = 0.28,
    min_area: int = 8,
    max_area: int = 1600,
    require_center: bool = True,
) -> Tuple[List[List[BoxDetection]], np.ndarray]:
    """Decode segmentation masks, CenterNet heatmaps, WH, and subpixel offsets.

    When both ``box_wh`` and ``box_offsets`` are supplied (6-channel CenterNet-style
    SPD-UNet), decoding runs directly on 3x3 center-heatmap local peaks supported by
    local foreground probability, yielding sharp subpixel-aligned boxes for dense
    adjacent small targets without connected-component merging.
    """
    n_frames, height, width = mask_probs.shape
    pred_masks = np.zeros((n_frames, height, width), dtype=np.uint8)
    per_frame: List[List[BoxDetection]] = [[] for _ in range(n_frames)]

    if center_probs is not None and box_wh is not None and box_offsets is not None:
        from videosar.detectors import nms_detections

        for t in range(n_frames):
            mp = mask_probs[t]
            cp = center_probs[t]
            wh_t = box_wh[t]
            off_t = box_offsets[t]
            pred_masks[t][mp >= mask_thresh] = 255

            local_max = (cp == maximum_filter(cp, size=3)) & (cp >= center_thresh)
            pys, pxs = np.nonzero(local_max)
            cands: List[BoxDetection] = []
            for py, px in zip(pys.tolist(), pxs.tolist()):
                y0, y1 = max(0, py - 2), min(height, py + 3)
                x0, x1 = max(0, px - 2), min(width, px + 3)
                local_mp = float(np.max(mp[y0:y1, x0:x1]))
                if local_mp < max(0.18, mask_thresh * 0.55):
                    continue
                pw = float(np.clip(wh_t[0, py, px], 3.0, 64.0))
                ph = float(np.clip(wh_t[1, py, px], 3.0, 64.0))
                dx = float(np.clip(off_t[0, py, px], -4.0, 4.0))
                dy = float(np.clip(off_t[1, py, px], -4.0, 4.0))
                cx_w = float(np.clip(px + dx, 0.0, width - 1.0))
                cy_w = float(np.clip(py + dy, 0.0, height - 1.0))
                bx1 = float(max(0.0, cx_w - 0.5 * pw))
                by1 = float(max(0.0, cy_w - 0.5 * ph))
                bx2 = float(min(width, cx_w + 0.5 * pw))
                by2 = float(min(height, cy_w + 0.5 * ph))
                score = float(0.55 * cp[py, px] + 0.45 * local_mp)
                cands.append(
                    BoxDetection(
                        frame_id=t + 1,
                        x1=bx1,
                        y1=by1,
                        x2=bx2,
                        y2=by2,
                        score=score,
                        class_id=0,
                        track_id=-1,
                        cx=cx_w,
                        cy=cy_w,
                    )
                )
            per_frame[t] = nms_detections(cands, iou_thresh=0.45)
        return per_frame, pred_masks

    for t in range(n_frames):
        mp = mask_probs[t]
        cp = center_probs[t] if center_probs is not None else None
        wh_t = box_wh[t] if box_wh is not None else None
        binary = (mp >= mask_thresh).astype(np.uint8)
        if binary.max() == 0:
            continue

        peaks_xy: Optional[np.ndarray] = None
        if cp is not None:
            local_max = (cp == maximum_filter(cp, size=5)) & (cp >= center_thresh)
            pys, pxs = np.nonzero(local_max)
            if pys.size > 0:
                peaks_xy = np.column_stack((pxs, pys))

        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            comp_mask = labels[y0 : y0 + bh, x0 : x0 + bw] == lbl

            inside_peaks: List[Tuple[float, float]] = []
            if peaks_xy is not None:
                for px, py in peaks_xy:
                    if x0 <= px < x0 + bw and y0 <= py < y0 + bh and comp_mask[py - y0, px - x0]:
                        inside_peaks.append((float(px), float(py)))

            if cp is not None and require_center and len(inside_peaks) == 0:
                if float(np.max(mp[y0 : y0 + bh, x0 : x0 + bw][comp_mask])) < min(0.92, mask_thresh + 0.25):
                    continue

            pred_masks[t, y0 : y0 + bh, x0 : x0 + bw][comp_mask] = 255

            if len(inside_peaks) <= 1:
                ys_l, xs_l = np.nonzero(comp_mask)
                weights = mp[y0 + ys_l, x0 + xs_l]
                w_sum = float(np.sum(weights)) + 1e-8
                cx_w = float(np.sum((x0 + xs_l) * weights) / w_sum)
                cy_w = float(np.sum((y0 + ys_l) * weights) / w_sum)
                m_score = float(np.max(weights))
                if cp is not None:
                    c_peak = float(np.max(cp[y0 : y0 + bh, x0 : x0 + bw][comp_mask]))
                    m_score = 0.55 * m_score + 0.45 * c_peak
                if wh_t is not None:
                    pw = float(np.clip(np.sum(wh_t[0, y0 + ys_l, x0 + xs_l] * weights) / w_sum, 3.0, 64.0))
                    ph = float(np.clip(np.sum(wh_t[1, y0 + ys_l, x0 + xs_l] * weights) / w_sum, 3.0, 64.0))
                    eff_w = 0.65 * pw + 0.35 * float(bw)
                    eff_h = 0.65 * ph + 0.35 * float(bh)
                    bx1 = float(max(0.0, cx_w - 0.5 * eff_w))
                    by1 = float(max(0.0, cy_w - 0.5 * eff_h))
                    bx2 = float(min(width, cx_w + 0.5 * eff_w))
                    by2 = float(min(height, cy_w + 0.5 * eff_h))
                else:
                    bx1, by1, bx2, by2 = float(x0), float(y0), float(x0 + bw), float(y0 + bh)
                per_frame[t].append(
                    BoxDetection(
                        frame_id=t + 1,
                        x1=bx1,
                        y1=by1,
                        x2=bx2,
                        y2=by2,
                        score=m_score,
                        class_id=0,
                        track_id=-1,
                        cx=cx_w,
                        cy=cy_w,
                    )
                )
            else:
                ys_l, xs_l = np.nonzero(comp_mask)
                gx = x0 + xs_l
                gy = y0 + ys_l
                p_arr = np.asarray(inside_peaks, dtype=np.float32)
                d2 = (gx[:, None] - p_arr[None, :, 0]) ** 2 + (gy[:, None] - p_arr[None, :, 1]) ** 2
                owner = np.argmin(d2, axis=1)
                for p_idx in range(len(inside_peaks)):
                    sel = owner == p_idx
                    if int(np.count_nonzero(sel)) < max(4, min_area // 2):
                        continue
                    sx, sy = gx[sel], gy[sel]
                    weights = mp[sy, sx]
                    w_sum = float(np.sum(weights)) + 1e-8
                    cx_w = float(np.sum(sx * weights) / w_sum)
                    cy_w = float(np.sum(sy * weights) / w_sum)
                    px_i, py_i = int(inside_peaks[p_idx][0]), int(inside_peaks[p_idx][1])
                    m_score = 0.6 * float(np.max(weights)) + 0.4 * float(cp[py_i, px_i])
                    if wh_t is not None:
                        pw = float(np.clip(wh_t[0, py_i, px_i], 3.0, 64.0))
                        ph = float(np.clip(wh_t[1, py_i, px_i], 3.0, 64.0))
                        eff_w = 0.65 * pw + 0.35 * float(sx.max() - sx.min() + 1)
                        eff_h = 0.65 * ph + 0.35 * float(sy.max() - sy.min() + 1)
                        bx1 = float(max(0.0, cx_w - 0.5 * eff_w))
                        by1 = float(max(0.0, cy_w - 0.5 * eff_h))
                        bx2 = float(min(width, cx_w + 0.5 * eff_w))
                        by2 = float(min(height, cy_w + 0.5 * eff_h))
                    else:
                        bx1, by1 = float(sx.min()), float(sy.min())
                        bx2, by2 = float(sx.max() + 1), float(sy.max() + 1)
                    per_frame[t].append(
                        BoxDetection(
                            frame_id=t + 1,
                            x1=bx1,
                            y1=by1,
                            x2=bx2,
                            y2=by2,
                            score=m_score,
                            class_id=0,
                            track_id=-1,
                            cx=cx_w,
                            cy=cy_w,
                        )
                    )
    return per_frame, pred_masks


def load_spd_checkpoint(
    weights_path: str | Path,
    settings: dict,
    device: str = "cpu",
):
    import torch

    w_path = Path(weights_path)
    if settings.get("weight_sha256"):
        actual = hashlib.sha256(w_path.read_bytes()).hexdigest()
        if actual != settings["weight_sha256"]:
            raise ValueError("SPD-UNet checkpoint checksum mismatch")
    model = build_spd_shadow_model(
        in_channels=int(settings.get("in_channels", FEATURE_CHANNELS)),
        base_ch=int(settings.get("base_ch", 32)),
        center_head=bool(settings.get("center_head", True)),
        box_wh_head=bool(settings.get("box_wh_head", False)),
        offset_head=bool(settings.get("offset_head", False)),
    )
    state = torch.load(w_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
