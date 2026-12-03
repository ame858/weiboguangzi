"""GPU-native strictly causal registration and multiscale feature operators.

Moves the CPU hotspots from ``videosar/spd_seg.py`` and ``videosar/center_causal.py``
onto PyTorch CUDA tensors (with transparent CPU fallback) while preserving strict
causality (output at ``t`` depends only on ``0..t``) and numeric parity with CPU:
1. Batched ``F.grid_sample`` affine warping matching ``cv2.warpAffine(BORDER_REPLICATE)``.
2. Half-sample symmetric reflection padding + ``F.avg_pool2d`` matching
   ``scipy.ndimage.uniform_filter(..., mode="reflect")``.
3. Batched ``torch.fft.rfft2``/``irfft2`` subpixel phase-shift estimation and
   8-channel causal multiscale feature construction (zero disk ``.npy`` cache).
4. GPU RGB conversion (``affine_stack_to_rgb_torch``) for P2 YOLO fusion branches.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

MULTI_CONTRAST_WINDOWS: Tuple[Tuple[int, int], ...] = ((3, 9), (5, 15))


def resolve_torch_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _reflect_half_sample_2d(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Pad ``(..., H, W)`` with half-sample reflection matching SciPy ``mode='reflect'``."""
    if pad <= 0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    if pad > h or pad > w:
        return F.pad(x, (pad, pad, pad, pad), mode="replicate")
    # Half-sample symmetry: d c b a | a b c d
    top = torch.flip(x[..., :pad, :], dims=(-2,))
    bot = torch.flip(x[..., -pad:, :], dims=(-2,))
    y = torch.cat((top, x, bot), dim=-2)
    left = torch.flip(y[..., :pad], dims=(-1,))
    right = torch.flip(y[..., -pad:], dims=(-1,))
    return torch.cat((left, y, right), dim=-1)


def uniform_filter_2d_torch(x_bchw: torch.Tensor, size: int) -> torch.Tensor:
    """Exact separable GPU equivalent of ``scipy.ndimage.uniform_filter(..., size=(1, k, k), mode='reflect')``."""
    pad = size // 2
    if pad <= 0:
        return x_bchw
    h, w = x_bchw.shape[-2], x_bchw.shape[-1]
    if pad > h or pad > w:
        y = F.avg_pool2d(F.pad(x_bchw, (0, 0, pad, pad), mode="replicate"), kernel_size=(size, 1), stride=1)
        return F.avg_pool2d(F.pad(y, (pad, pad, 0, 0), mode="replicate"), kernel_size=(1, size), stride=1)
    top = torch.flip(x_bchw[..., :pad, :], dims=(-2,))
    bot = torch.flip(x_bchw[..., -pad:, :], dims=(-2,))
    y = F.avg_pool2d(torch.cat((top, x_bchw, bot), dim=-2), kernel_size=(size, 1), stride=1)
    left = torch.flip(y[..., :pad], dims=(-1,))
    right = torch.flip(y[..., -pad:], dims=(-1,))
    return F.avg_pool2d(torch.cat((left, y, right), dim=-1), kernel_size=(1, size), stride=1)


def box_filter_replicate_2d_torch(x_bchw: torch.Tensor, size: int) -> torch.Tensor:
    """Exact separable GPU equivalent of ``cv2.boxFilter(..., (k, k), borderType=BORDER_REPLICATE)``."""
    pad = size // 2
    if pad <= 0:
        return x_bchw
    y = F.avg_pool2d(F.pad(x_bchw, (0, 0, pad, pad), mode="replicate"), kernel_size=(size, 1), stride=1)
    return F.avg_pool2d(F.pad(y, (pad, pad, 0, 0), mode="replicate"), kernel_size=(1, size), stride=1)


def build_base_pixel_grid(
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return homogeneous pixel coordinates of shape ``(H, W, 3)`` on ``device``."""
    ys = torch.arange(height, device=device, dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(gx)
    return torch.stack((gx, gy, ones), dim=-1)


def warp_affine_batch_torch(
    images_n1hw: torch.Tensor,
    forward_matrices_n23: np.ndarray | torch.Tensor,
    *,
    base_grid_hw3: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Warp a batch of ``(N, C, H, W)`` frames using forward affine ``M (src -> dst)``.

    Matches ``cv2.warpAffine(..., flags=INTER_LINEAR, borderMode=BORDER_REPLICATE)``.
    """
    n, _, h, w = images_n1hw.shape
    if n == 0:
        return images_n1hw
    dev = images_n1hw.device
    dtype = images_n1hw.dtype

    mats = np.asarray(forward_matrices_n23, dtype=np.float64) if not isinstance(forward_matrices_n23, torch.Tensor) else forward_matrices_n23.detach().cpu().numpy().astype(np.float64)
    inv_mats = np.empty((n, 2, 3), dtype=np.float32)
    for i in range(n):
        m3 = np.eye(3, dtype=np.float64)
        m3[:2, :] = mats[i]
        m_inv = np.linalg.inv(m3)
        inv_mats[i] = m_inv[:2, :].astype(np.float32)

    inv_t = torch.from_numpy(inv_mats).to(device=dev, dtype=dtype)  # (N, 2, 3)
    if base_grid_hw3 is None or base_grid_hw3.device != dev or base_grid_hw3.shape[:2] != (h, w):
        base_grid_hw3 = build_base_pixel_grid(h, w, dev, dtype=dtype)

    # (N, H*W, 3) @ (N, 3, 2) -> (N, H, W, 2)
    flat_grid = base_grid_hw3.view(1, h * w, 3).expand(n, -1, -1)
    src_xy = torch.bmm(flat_grid, inv_t.transpose(1, 2)).view(n, h, w, 2)

    # Normalized grid coordinates for grid_sample(align_corners=False)
    norm_x = (2.0 * src_xy[..., 0] + 1.0) / float(w) - 1.0
    norm_y = (2.0 * src_xy[..., 1] + 1.0) / float(h) - 1.0
    norm_grid = torch.stack((norm_x, norm_y), dim=-1)
    return F.grid_sample(
        images_n1hw,
        norm_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )


def _refine_phase_shifts_from_corr(
    corr: torch.Tensor,
    max_shift: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract subpixel ``(dy, dx)`` from batched ``irfft2`` correlation maps ``(B, H, W)``."""
    b, h, w = corr.shape
    if b == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    win = int(min(4, max(1, min(h, w) // 8)))
    offs = torch.arange(-win, win + 1, device=corr.device, dtype=torch.long)
    oy = offs % h
    ox = offs % w
    grid = corr[:, oy[:, None], ox[None, :]]  # (B, 2w+1, 2w+1)
    flat_idx = torch.argmax(grid.reshape(b, -1), dim=1)
    span = 2 * win + 1
    iy = torch.div(flat_idx, span, rounding_mode="floor") - win
    ix = (flat_idx % span) - win

    batch_idx = torch.arange(b, device=corr.device, dtype=torch.long)
    peak = corr[batch_idx, iy % h, ix % w]
    y_l = corr[batch_idx, (iy - 1) % h, ix % w]
    y_r = corr[batch_idx, (iy + 1) % h, ix % w]
    x_l = corr[batch_idx, iy % h, (ix - 1) % w]
    x_r = corr[batch_idx, iy % h, (ix + 1) % w]

    dy = iy.to(torch.float64)
    dx = ix.to(torch.float64)
    denom_y = y_l.to(torch.float64) - 2.0 * peak.to(torch.float64) + y_r.to(torch.float64)
    denom_x = x_l.to(torch.float64) - 2.0 * peak.to(torch.float64) + x_r.to(torch.float64)
    valid_y = denom_y < -1e-8
    valid_x = denom_x < -1e-8
    dy = torch.where(
        valid_y,
        dy + torch.clamp(0.5 * (y_l.to(torch.float64) - y_r.to(torch.float64)) / torch.where(valid_y, denom_y, -1.0), -0.5, 0.5),
        dy,
    )
    dx = torch.where(
        valid_x,
        dx + torch.clamp(0.5 * (x_l.to(torch.float64) - x_r.to(torch.float64)) / torch.where(valid_x, denom_x, -1.0), -0.5, 0.5),
        dx,
    )

    dy_np = dy.cpu().numpy()
    dx_np = dx.cpu().numpy()
    bad = (np.abs(dy_np) > max_shift) | (np.abs(dx_np) > max_shift)
    dy_np[bad] = 0.0
    dx_np[bad] = 0.0
    return dy_np, dx_np


def extract_causal_multiscale_features_torch(
    frames: np.ndarray | torch.Tensor,
    *,
    register: bool = True,
    bg_window: int = 15,
    lags: Tuple[int, int, int] = (1, 3, 5),
    device: str | torch.device = "auto",
) -> torch.Tensor:
    """GPU-native strictly causal 8-channel ``(T, 8, H, W)`` float32 tensor.

    Matches ``videosar.spd_seg.extract_causal_multiscale_features`` numerically
    while executing FFT registration, uniform box contrasts, affine lag warps,
    and causal q75 background estimation directly on PyTorch CUDA/CPU tensors.
    """
    dev = resolve_torch_device(device)
    if isinstance(frames, torch.Tensor):
        arr = frames.to(device=dev, dtype=torch.float32)
    else:
        arr = torch.from_numpy(np.asarray(frames, dtype=np.float32)).to(dev)
    if arr.ndim != 3 or arr.shape[0] < 1:
        raise ValueError("Expected (T, H, W) grayscale frames.")
    if arr.numel() and float(arr.max().item()) > 1.5:
        arr = arr * (1.0 / 255.0)
    arr = torch.clamp(arr, 0.0, 1.0)

    n_frames, height, width = arr.shape
    log_scale = math.log1p(5.0)
    log_frames = torch.log1p(5.0 * arr) / log_scale  # (T, H, W)

    out = torch.zeros((n_frames, 8, height, width), device=dev, dtype=torch.float32)
    out[:, 0] = log_frames

    lf_4d = log_frames.unsqueeze(1)  # (T, 1, H, W)
    for idx_w, (inner, outer) in enumerate(MULTI_CONTRAST_WINDOWS):
        c_box = uniform_filter_2d_torch(lf_4d, inner).squeeze(1)
        s_box = uniform_filter_2d_torch(lf_4d, outer).squeeze(1)
        ring = (float(outer ** 2) * s_box - float(inner ** 2) * c_box) / float(outer ** 2 - inner ** 2)
        out[:, 5 + idx_w] = torch.clamp(ring - c_box, -0.5, 1.0)

    mean_25 = uniform_filter_2d_torch(lf_4d, 25).squeeze(1)
    sq_25 = uniform_filter_2d_torch(lf_4d * lf_4d, 25).squeeze(1)
    std_25 = torch.sqrt(torch.clamp(sq_25 - mean_25 * mean_25, min=0.015 ** 2))
    out[:, 7] = torch.clamp((mean_25 - log_frames) / std_25, -3.0, 6.0) / 6.0

    # Batched FFT phase-shift estimation for adjacent (t-1 -> t) and cyclic (t-6 -> t)
    adj_pos = np.zeros((n_frames, 2), dtype=np.float64)
    cyc_pos = np.zeros((n_frames, 2), dtype=np.float64)
    if register and min(height, width) >= 32 and n_frames > 1:
        hy = torch.hann_window(height, periodic=False, device=dev, dtype=torch.float32)
        hx = torch.hann_window(width, periodic=False, device=dev, dtype=torch.float32)
        hanning = hy[:, None] * hx[None, :]
        # Match np.hanning exact values (periodic=False equals symmetric numpy hanning)
        zm = (log_frames - log_frames.mean(dim=(-2, -1), keepdim=True)) * hanning.unsqueeze(0)
        specs = torch.fft.rfft2(zm)  # (T, H, W//2+1)
        norms = torch.linalg.vector_norm(zm.reshape(n_frames, -1), dim=1)

        adj_corr = torch.fft.irfft2(specs[1:] * specs[:-1].conj(), s=(height, width))
        dy_a, dx_a = _refine_phase_shifts_from_corr(adj_corr, max_shift=3.0)
        norms_np = norms.cpu().numpy()
        for t in range(1, n_frames):
            if norms_np[t] > 1e-5:
                adj_pos[t, 0] = adj_pos[t - 1, 0] + dy_a[t - 1]
                adj_pos[t, 1] = adj_pos[t - 1, 1] + dx_a[t - 1]
            else:
                adj_pos[t] = adj_pos[t - 1]

        if n_frames > 6:
            cyc_corr = torch.fft.irfft2(specs[6:] * specs[:-6].conj(), s=(height, width))
            dy_c, dx_c = _refine_phase_shifts_from_corr(cyc_corr, max_shift=3.5)
            for t in range(6, n_frames):
                if norms_np[t] > 1e-5:
                    cyc_pos[t, 0] = cyc_pos[t - 6, 0] + dy_c[t - 6]
                    cyc_pos[t, 1] = cyc_pos[t - 6, 1] + dx_c[t - 6]

    if n_frames <= 1:
        return out

    # Collect all causal warp requests across t=1..T-1 and execute in batched grid_sample
    src_indices: List[int] = []
    shift_dys: List[float] = []
    shift_dxs: List[float] = []
    # Keep track of slices per t
    meta_records: List[Tuple[int, int, int, int, int, int]] = []
    for t in range(1, n_frames):
        cur_idx = len(src_indices)
        idx1 = t - 1
        idx3 = max(0, t - 3)
        src_indices.extend([idx1, idx3])
        if register:
            shift_dys.extend([adj_pos[t, 0] - adj_pos[idx1, 0], adj_pos[t, 0] - adj_pos[idx3, 0]])
            shift_dxs.extend([adj_pos[t, 1] - adj_pos[idx1, 1], adj_pos[t, 1] - adj_pos[idx3, 1]])
        else:
            shift_dys.extend([0.0, 0.0])
            shift_dxs.extend([0.0, 0.0])

        if t >= 6:
            c_start = len(src_indices)
            c_cnt = 0
            for clag in (6, 12, 18, 24):
                if t >= clag:
                    c_idx = t - clag
                    src_indices.append(c_idx)
                    if register:
                        shift_dys.append(cyc_pos[t, 0] - cyc_pos[c_idx, 0])
                        shift_dxs.append(cyc_pos[t, 1] - cyc_pos[c_idx, 1])
                    else:
                        shift_dys.append(0.0)
                        shift_dxs.append(0.0)
                    c_cnt += 1
            meta_records.append((t, cur_idx, cur_idx + 1, 1, c_start, c_cnt))
        else:
            idx5 = max(0, t - 5)
            s5 = len(src_indices)
            src_indices.append(idx5)
            if register:
                shift_dys.append(adj_pos[t, 0] - adj_pos[idx5, 0])
                shift_dxs.append(adj_pos[t, 1] - adj_pos[idx5, 1])
            else:
                shift_dys.append(0.0)
                shift_dxs.append(0.0)
            meta_records.append((t, cur_idx, cur_idx + 1, 0, s5, 1))

    n_warps = len(src_indices)
    src_batch = log_frames[torch.tensor(src_indices, device=dev, dtype=torch.long)].unsqueeze(1)
    if register:
        mats = np.zeros((n_warps, 2, 3), dtype=np.float32)
        mats[:, 0, 0] = 1.0
        mats[:, 1, 1] = 1.0
        mats[:, 0, 2] = np.asarray(shift_dxs, dtype=np.float32)
        mats[:, 1, 2] = np.asarray(shift_dys, dtype=np.float32)
        base_grid = build_base_pixel_grid(height, width, dev, dtype=torch.float32)
        warped = warp_affine_batch_torch(src_batch, mats, base_grid_hw3=base_grid).squeeze(1)
    else:
        warped = src_batch.squeeze(1)

    # Batched q75 over t >= 24 (cc == 4) to avoid Python loop kernel overhead
    batch_t24 = [m for m in meta_records if m[3] == 1 and m[5] == 4]
    tail_records = [m for m in meta_records if not (m[3] == 1 and m[5] == 4)]

    for t, i1, i3, is_cyc, cs, cc in tail_records:
        cur_log = log_frames[t]
        w1 = warped[i1]
        w3 = warped[i3]
        out[t, 1] = torch.clamp(w1 - cur_log, -0.5, 1.0)
        out[t, 2] = torch.clamp(w3 - cur_log, -0.5, 1.0)
        if is_cyc:
            cyc_stack = warped[cs : cs + cc]  # (cc, H, W)
            out[t, 3] = torch.clamp(cyc_stack[0] - cur_log, -0.5, 1.0)
            k_q75 = int(0.75 * max(cc - 1, 0)) + 1
            bg_ref = torch.kthvalue(cyc_stack, k_q75, dim=0).values
        else:
            w5 = warped[cs]
            out[t, 3] = torch.clamp(w5 - cur_log, -0.5, 1.0)
            bg_stack = torch.stack((w1, w3, w5), dim=0)
            k_q75 = int(0.75 * 2) + 1
            bg_ref = torch.kthvalue(bg_stack, k_q75, dim=0).values
        out[t, 4] = torch.clamp(bg_ref - cur_log, -0.2, 1.0)

    if batch_t24:
        ts = torch.tensor([m[0] for m in batch_t24], device=dev, dtype=torch.long)
        i1s = torch.tensor([m[1] for m in batch_t24], device=dev, dtype=torch.long)
        i3s = torch.tensor([m[2] for m in batch_t24], device=dev, dtype=torch.long)
        c_idxs = torch.tensor([[m[4], m[4] + 1, m[4] + 2, m[4] + 3] for m in batch_t24], device=dev, dtype=torch.long)
        cur_b = log_frames[ts]
        out[ts, 1] = torch.clamp(warped[i1s] - cur_b, -0.5, 1.0)
        out[ts, 2] = torch.clamp(warped[i3s] - cur_b, -0.5, 1.0)
        cyc_b = warped[c_idxs]  # (B, 4, H, W)
        out[ts, 3] = torch.clamp(cyc_b[:, 0] - cur_b, -0.5, 1.0)
        bg_ref_b = torch.kthvalue(cyc_b, 3, dim=1).values  # int(0.75 * 3) + 1 == 3
        out[ts, 4] = torch.clamp(bg_ref_b - cur_b, -0.2, 1.0)

    return out


def affine_stack_to_rgb_pair_torch(
    stack_t: torch.Tensor,
    need_unsigned: bool = True,
    need_signed: bool = True,
    return_shadow_maps: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Compute unsigned & signed uint8 RGB images plus optional shadow deficit maps on GPU."""
    cur_2d = stack_t[0]
    r_ch: Optional[torch.Tensor] = None
    if need_unsigned or need_signed:
        cur_4d = stack_t[0:1].unsqueeze(0)  # (1, 1, H, W)
        mu = box_filter_replicate_2d_torch(cur_4d, 25).squeeze(0).squeeze(0)
        sq = box_filter_replicate_2d_torch(cur_4d * cur_4d, 25).squeeze(0).squeeze(0)
        std = torch.sqrt(torch.clamp(sq - mu * mu, min=0.012 ** 2))
        r_ch = torch.clamp(0.5 + 0.18 * (cur_2d - mu) / std, 0.0, 1.0)

    long_sorted = torch.sort(stack_t[3:], dim=0).values
    if long_sorted.shape[0] >= 4:
        # Linear interpolation quantile(0.75) on 4 items: idx = 0.75 * 3 = 2.25 -> 0.75*v[2] + 0.25*v[3]
        q75_bg = 0.75 * long_sorted[2] + 0.25 * long_sorted[3]
    else:
        q75_bg = long_sorted[-1]
    long_def = q75_bg - cur_2d
    fast_sorted = torch.sort(stack_t[1:4], dim=0).values if (need_unsigned or need_signed or return_shadow_maps) else None
    fast_med = fast_sorted[1] if fast_sorted is not None else None

    u_np: Optional[np.ndarray] = None
    s_np: Optional[np.ndarray] = None
    if need_unsigned:
        assert fast_sorted is not None and r_ch is not None
        fast_bg = fast_sorted[2]
        g_u = torch.clamp(5.0 * torch.clamp(long_def, min=0.0), 0.0, 1.0)
        b_u = torch.clamp(5.0 * torch.clamp(fast_bg - cur_2d, min=0.0), 0.0, 1.0)
        rgb_u = torch.stack((r_ch, g_u, b_u), dim=-1)
        u_np = torch.clamp(torch.round(rgb_u * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()

    if need_signed:
        assert fast_med is not None and r_ch is not None
        g_s = torch.clamp(0.5 + 3.0 * long_def, 0.0, 1.0)
        b_s = torch.clamp(0.5 + 3.0 * (fast_med - cur_2d), 0.0, 1.0)
        rgb_s = torch.stack((r_ch, g_s, b_s), dim=-1)
        s_np = torch.clamp(torch.round(rgb_s * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()

    shadow_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if return_shadow_maps:
        assert fast_med is not None
        fast_def = fast_med - cur_2d
        shadow_maps = (long_def.cpu().numpy().astype(np.float32), fast_def.cpu().numpy().astype(np.float32))

    return u_np, s_np, shadow_maps


def affine_stack_to_rgb_torch(stack_t: torch.Tensor, signed: bool = False) -> np.ndarray:
    """GPU version of ``affine_stack_to_rgb`` operating on ``(7, H, W)`` tensor."""
    u_np, s_np, _ = affine_stack_to_rgb_pair_torch(
        stack_t,
        need_unsigned=not signed,
        need_signed=signed,
        return_shadow_maps=False,
    )
    out = s_np if signed else u_np
    assert out is not None
    return out
