"""High-resolution STRIDE=2 causal center detector with LK-RANSAC affine alignment.

Designed for airborne / circular Video-SAR scenes (such as SNL Eubank Gate)
where platform rotation (~0.11 deg/frame) causes unaligned temporal differences
to blur static clutter and wash out weak (6-12 u8) moving-vehicle shadows.
"""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms

from videosar.gpu_ops import (
    affine_stack_to_rgb_pair_torch,
    build_base_pixel_grid,
    resolve_torch_device,
    warp_affine_batch_torch,
)
from videosar.metrics import BoxDetection
from videosar.snl_causal import TrackFilter

CENTER_STRIDE = 2
ALIGNED_LAGS: Tuple[int, ...] = (1, 3, 6, 12, 24, 30)


def _frame_to_u8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] in (1, 3, 4) else arr[0]
    if arr.dtype == np.uint8:
        return arr
    f = arr.astype(np.float32)
    if float(np.max(f)) <= 1.5 and float(np.min(f)) >= -0.5:
        f = f * 255.0
    return np.clip(np.rint(f), 0.0, 255.0).astype(np.uint8)


class CausalAffineStack:
    """Strictly causal temporal stack aligning past frames onto the current frame grid.

    Uses CLAHE + GFTT + pyramidal Lucas-Kanade optical flow + RANSAC partial affine
    (similarity: translation, rotation, uniform scale) between consecutive frames
    ``t-1 -> t``, then composes causal chain transforms to warp lags ``1..30`` into
    frame ``t`` coordinates without ever peeking at future frames.
    """

    def __init__(
        self,
        lags: Sequence[int] = ALIGNED_LAGS,
        use_affine: bool = True,
        max_corners: int = 600,
        min_inliers: int = 12,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.lags = tuple(int(k) for k in lags)
        if not self.lags or any(k < 1 for k in self.lags):
            raise ValueError("lags must be positive integers")
        self.use_affine = bool(use_affine)
        self.max_corners = int(max_corners)
        self.min_inliers = int(min_inliers)
        self.max_lag = max(self.lags)
        self.device: Optional[torch.device] = resolve_torch_device(device) if device is not None else None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._frames: deque[np.ndarray] = deque(maxlen=self.max_lag + 1)
        self._frames_t: deque[torch.Tensor] = deque(maxlen=self.max_lag + 1)
        self._steps: deque[np.ndarray] = deque(maxlen=self.max_lag)
        self._prev_eq: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._base_grid_hw3: Optional[torch.Tensor] = None
        self.last_step_matrix: np.ndarray = np.eye(3, dtype=np.float64)

    def reset(self) -> None:
        self._frames.clear()
        self._frames_t.clear()
        self._steps.clear()
        self._prev_eq = None
        self._prev_pts = None
        self._base_grid_hw3 = None
        self.last_step_matrix = np.eye(3, dtype=np.float64)

    def _estimate_step(self, prev_eq: np.ndarray, cur_eq: np.ndarray) -> np.ndarray:
        step = np.eye(3, dtype=np.float64)
        h, w = cur_eq.shape
        if not self.use_affine or min(h, w) < 24:
            return step
        pts0 = self._prev_pts
        if pts0 is None or len(pts0) < self.min_inliers:
            pts0 = cv2.goodFeaturesToTrack(
                prev_eq,
                maxCorners=self.max_corners,
                qualityLevel=0.01,
                minDistance=12,
                blockSize=7,
            )
        if pts0 is None or len(pts0) < self.min_inliers:
            return step
        pts1, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_eq, cur_eq, pts0, None, winSize=(21, 21), maxLevel=3
        )
        if pts1 is None or status is None:
            return step
        ok = status.ravel() == 1
        if int(ok.sum()) < self.min_inliers:
            return step
        p0 = pts0[ok, 0]
        p1 = pts1[ok, 0]
        mat, inliers = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=1.5,
            confidence=0.995,
        )
        if mat is None or inliers is None or int(inliers.sum()) < self.min_inliers:
            return step
        scale = float(np.hypot(mat[0, 0], mat[1, 0]))
        shift = float(np.hypot(mat[0, 2], mat[1, 2]))
        if abs(scale - 1.0) > 0.08 or shift > 0.20 * float(min(h, w)):
            return step
        step[:2, :] = mat
        return step

    def _step_and_matrices(self, frame: np.ndarray) -> Tuple[np.ndarray, int, int, int, Dict[int, np.ndarray], Optional[np.ndarray]]:
        u8 = _frame_to_u8(frame)
        h, w = u8.shape
        step = np.eye(3, dtype=np.float64)
        if self.use_affine and min(h, w) >= 24:
            cur_eq = self._clahe.apply(u8)
            if self._prev_eq is not None:
                step = self._estimate_step(self._prev_eq, cur_eq)
                self._steps.append(step)
            self._prev_eq = cur_eq
            self._prev_pts = cv2.goodFeaturesToTrack(
                cur_eq,
                maxCorners=self.max_corners,
                qualityLevel=0.01,
                minDistance=12,
                blockSize=7,
            )
        elif self._frames or self._frames_t:
            self._steps.append(step)
        self.last_step_matrix = step.copy()

        n_hist = max(len(self._frames), len(self._frames_t))
        wanted = set(self.lags)
        mats_by_lag: Dict[int, np.ndarray] = {}
        acc = np.eye(3, dtype=np.float64)
        max_avail = min(self.max_lag, n_hist)
        for k in range(1, max_avail + 1):
            acc = acc @ self._steps[-k]
            if k in wanted:
                mats_by_lag[k] = acc[:2, :].copy()
        oldest_mat = acc[:2, :].copy() if len(mats_by_lag) < len(self.lags) and n_hist > 0 else None
        return u8, h, w, n_hist, mats_by_lag, oldest_mat

    def push_tensor(self, frame: np.ndarray) -> torch.Tensor:
        """Append one causal frame and return ``(1 + len(lags), H, W)`` float32 tensor on ``self.device``."""
        dev = self.device if self.device is not None else resolve_torch_device("auto")
        u8, h, w, n_hist, mats_by_lag, oldest_mat = self._step_and_matrices(frame)
        cur_t = torch.from_numpy(u8).to(device=dev, dtype=torch.float32) * (1.0 / 255.0)
        self._frames_t.append(cur_t)

        if n_hist == 0:
            return cur_t.unsqueeze(0).expand(1 + len(self.lags), -1, -1).contiguous()

        if self._base_grid_hw3 is None or self._base_grid_hw3.device != dev or self._base_grid_hw3.shape[:2] != (h, w):
            self._base_grid_hw3 = build_base_pixel_grid(h, w, dev, dtype=torch.float32)

        warp_srcs: List[torch.Tensor] = []
        warp_mats: List[np.ndarray] = []
        lag_lookup: Dict[int, torch.Tensor] = {}
        warp_targets: List[int] = []

        for k, mat in mats_by_lag.items():
            src_t = self._frames_t[-1 - k]
            if np.allclose(mat, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-4):
                lag_lookup[k] = src_t
            else:
                warp_srcs.append(src_t)
                warp_mats.append(mat)
                warp_targets.append(k)

        need_oldest = oldest_mat is not None and len(mats_by_lag) < len(self.lags)
        oldest_from_lag: Optional[int] = None
        if need_oldest:
            max_avail = min(self.max_lag, n_hist)
            if max_avail in mats_by_lag:
                oldest_from_lag = max_avail
            else:
                warp_srcs.append(self._frames_t[0])
                warp_mats.append(oldest_mat)  # type: ignore[arg-type]
                warp_targets.append(-1)

        if warp_srcs:
            src_batch = torch.stack(warp_srcs, dim=0).unsqueeze(1)  # (K, 1, H, W)
            mat_batch = np.asarray(warp_mats, dtype=np.float32)
            warped = warp_affine_batch_torch(src_batch, mat_batch, base_grid_hw3=self._base_grid_hw3).squeeze(1)
            for idx, key in enumerate(warp_targets):
                if key == -1:
                    lag_lookup[-1] = warped[idx]
                else:
                    lag_lookup[key] = warped[idx]

        oldest_t = lag_lookup.get(oldest_from_lag, lag_lookup.get(-1)) if need_oldest else None
        out_chans = [cur_t]
        for lag in self.lags:
            out_chans.append(lag_lookup.get(lag, oldest_t))  # type: ignore[arg-type]
        return torch.stack(out_chans, dim=0)

    def push(self, frame: np.ndarray) -> np.ndarray:
        """Append one causal frame and return ``(1 + len(lags), H, W)`` float32 in ``[0, 1]``."""
        if self.device is not None:
            return self.push_tensor(frame).cpu().numpy()

        u8, h, w, n_hist, mats_by_lag, oldest_mat = self._step_and_matrices(frame)
        self._frames.append(u8)
        cur_f = u8.astype(np.float32) * (1.0 / 255.0)
        channels: List[np.ndarray] = [cur_f]

        if n_hist == 0:
            for _ in self.lags:
                channels.append(cur_f.copy())
            return np.stack(channels, axis=0)

        aligned_by_lag: Dict[int, np.ndarray] = {}
        for k, mat in mats_by_lag.items():
            past_f = self._frames[-1 - k].astype(np.float32) * (1.0 / 255.0)
            if np.allclose(mat, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-4):
                aligned_by_lag[k] = past_f
            else:
                aligned_by_lag[k] = cv2.warpAffine(
                    past_f,
                    mat,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )

        oldest_aligned = None
        if len(aligned_by_lag) < len(self.lags):
            max_avail = min(self.max_lag, n_hist)
            if max_avail in aligned_by_lag:
                oldest_aligned = aligned_by_lag[max_avail]
            else:
                past_f = self._frames[0].astype(np.float32) * (1.0 / 255.0)
                oldest_aligned = cv2.warpAffine(
                    past_f,
                    oldest_mat,  # type: ignore[arg-type]
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )

        for lag in self.lags:
            channels.append(aligned_by_lag.get(lag, oldest_aligned))  # type: ignore[arg-type]
        return np.stack(channels, axis=0).astype(np.float32)


def extract_causal_affine_stack(
    frames: np.ndarray,
    lags: Sequence[int] = ALIGNED_LAGS,
    use_affine: bool = True,
) -> np.ndarray:
    """Extract causal ``(T, 1+len(lags), H, W)`` aligned stacks from ``(T, H, W)`` frames."""
    arr = np.asarray(frames)
    if arr.ndim != 3:
        raise ValueError(f"Expected (T, H, W) frames, got shape {arr.shape}")
    aligner = CausalAffineStack(lags=lags, use_affine=use_affine)
    out = np.empty((arr.shape[0], 1 + len(lags), arr.shape[1], arr.shape[2]), dtype=np.float32)
    for t in range(arr.shape[0]):
        out[t] = aligner.push(arr[t])
    return out


def _conv_gn_silu(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    groups = 8 if c_out % 8 == 0 else (4 if c_out % 4 == 0 else 1)
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(groups, c_out),
        nn.SiLU(inplace=True),
    )


class MixedTemporalContrast(nn.Module):
    """3D spatio-temporal encoder over chronologically ordered aligned views."""

    def __init__(self, out_ch: int = 8) -> None:
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv3d(2, 8, (3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
            nn.GroupNorm(4, 8),
            nn.SiLU(inplace=True),
            nn.Conv3d(8, out_ch, 3, stride=(1, 2, 2), padding=1, bias=False),
            nn.GroupNorm(4, out_ch),
            nn.SiLU(inplace=True),
        )
        self.merge = nn.Conv2d(out_ch * 2, out_ch, 1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # Reverse so oldest frame is index 0 and current frame is index -1
        ordered = frames.flip(1)
        diff = torch.diff(ordered, dim=1, prepend=ordered[:, :1])
        rel = ordered - ordered.mean(dim=1, keepdim=True)
        encoded = self.encode(4.0 * torch.stack((diff, rel), dim=1))
        feat = self.merge(torch.cat((encoded[:, :, -1], encoded.amax(dim=2)), dim=1))
        return F.interpolate(feat, size=frames.shape[-2:], mode="bilinear", align_corners=False)


class LineContext(nn.Module):
    """Directional road/shadow streak context at medium FPN scale."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(channels, 8, 1, bias=False)
        self.horizontal = nn.Conv2d(8, 8, (1, 15), padding=(0, 7), groups=8, bias=False)
        self.vertical = nn.Conv2d(8, 8, (15, 1), padding=(7, 0), groups=8, bias=False)
        self.merge = nn.Conv2d(16, channels, 1, bias=False)
        with torch.no_grad():
            nn.init.constant_(self.horizontal.weight, 1.0 / 15.0)
            nn.init.constant_(self.vertical.weight, 1.0 / 15.0)
            nn.init.zeros_(self.merge.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sig = self.reduce(x)
        loc = F.avg_pool2d(sig, 3, stride=1, padding=1, count_include_pad=False)
        lines = torch.cat((self.horizontal(sig) - loc, self.vertical(sig) - loc), dim=1)
        return x + self.merge(lines)


class PhysicsTemporalEnricher(nn.Module):
    """Expand 7 aligned causal frames into 20 physics + trajectory channels inside forward()."""

    OUT_CHANNELS = 20

    def __init__(self) -> None:
        super().__init__()
        self.mixed_temporal = MixedTemporalContrast(out_ch=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cur = x[:, :1]
        mu25 = F.avg_pool2d(cur, 25, stride=1, padding=12, count_include_pad=False)
        sq25 = F.avg_pool2d(cur * cur, 25, stride=1, padding=12, count_include_pad=False)
        std25 = (sq25 - mu25 * mu25).clamp_min(0.012 ** 2).sqrt()
        local_z = (0.5 + 0.18 * (cur - mu25) / std25).clamp(0.0, 1.0)

        inner = F.avg_pool2d(cur, 3, stride=1, padding=1, count_include_pad=False)
        outer = F.avg_pool2d(cur, 11, stride=1, padding=5, count_include_pad=False)
        spatial_dark = (4.0 * (outer - inner)).clamp(-2.0, 2.0)

        signed_diffs = (4.0 * (x[:, 1:] - cur)).clamp(-2.0, 2.0)  # 6 ch
        bg_long = x[:, 3:]  # lags 6, 12, 24, 30
        q75_bg = torch.quantile(bg_long, 0.75, dim=1, keepdim=True)
        long_dark = (4.0 * (q75_bg - cur)).clamp(-2.0, 2.0)
        fast_dark = (4.0 * (x[:, 1:4].amax(dim=1, keepdim=True) - cur)).clamp(-2.0, 2.0)
        bg_std = (4.0 * bg_long.std(dim=1, keepdim=True, unbiased=False)).clamp(0.0, 2.0)
        temp_3d = self.mixed_temporal(x)

        return torch.cat(
            (cur, local_z, long_dark, fast_dark, spatial_dark, bg_std, signed_diffs, temp_3d),
            dim=1,
        )


class TinyCenterBackbone(nn.Module):
    """Fast regularized STRIDE=1 or STRIDE=2 GroupNorm U-Net backbone."""

    def __init__(
        self,
        in_channels: int = 20,
        line_context: bool = True,
        out_stride: int = 2,
        width_mult: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.out_stride = int(out_stride)
        if self.out_stride not in (1, 2):
            raise ValueError("out_stride must be 1 or 2")
        c1 = max(16, int(round(32 * width_mult)) // 8 * 8)
        c2 = max(24, int(round(48 * width_mult)) // 8 * 8)
        c3 = max(32, int(round(64 * width_mult)) // 8 * 8)
        cs = max(16, int(round(24 * width_mult)) // 8 * 8)
        self.s1_stem = _conv_gn_silu(in_channels, cs, stride=1) if self.out_stride == 1 else None
        self.fine = nn.Sequential(_conv_gn_silu(in_channels, c1, stride=2), _conv_gn_silu(c1, c1))
        self.medium = nn.Sequential(_conv_gn_silu(c1, c2, stride=2), _conv_gn_silu(c2, c2))
        self.line_context = LineContext(c2) if line_context else None
        self.coarse = nn.Sequential(_conv_gn_silu(c2, c3, stride=2), _conv_gn_silu(c3, c3))
        self.drop = nn.Dropout2d(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.fuse_medium = _conv_gn_silu(c2 + c3, c2)
        self.fuse_fine = nn.Sequential(_conv_gn_silu(c1 + c2, c2), _conv_gn_silu(c2, 32))
        self.fuse_s1 = _conv_gn_silu(cs + 32, 32) if self.out_stride == 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        s1_feat = self.s1_stem(x) if self.s1_stem is not None else None
        pad_h, pad_w = (-h) % 8, (-w) % 8
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        fine = self.fine(x)
        med = self.medium(fine)
        if self.line_context is not None:
            med = self.line_context(med)
        coarse = self.drop(self.coarse(med))
        up = F.interpolate(coarse, size=med.shape[-2:], mode="bilinear", align_corners=False)
        mid = self.drop(self.fuse_medium(torch.cat((med, up), dim=1)))
        up_fine = F.interpolate(mid, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        out = self.fuse_fine(torch.cat((fine, up_fine), dim=1))
        out = out[..., : (h + 1) // CENTER_STRIDE, : (w + 1) // CENTER_STRIDE]
        if self.fuse_s1 is not None and s1_feat is not None:
            up_s1 = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
            return self.fuse_s1(torch.cat((s1_feat, up_s1), dim=1))
        return out


class PretrainedFPNCenterBackbone(nn.Module):
    """ImageNet-initialized ResNet34/MiT-B0 FPN with full-channel STRIDE=1 or STRIDE=2 bypass."""

    def __init__(
        self,
        backbone_name: str = "resnet34_fpn",
        in_channels: int = 20,
        pretrained: bool = True,
        line_context: bool = True,
        fpn_dim: int = 64,
        out_stride: int = 2,
    ) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp

        self.out_stride = int(out_stride)
        if self.out_stride not in (1, 2):
            raise ValueError("out_stride must be 1 or 2")
        enc_map = {"resnet34_fpn": "resnet34", "mit_b0_fpn": "mit_b0"}
        if backbone_name not in enc_map:
            raise ValueError(f"Unsupported backbone '{backbone_name}'")
        # Construct without network access; load cached local ImageNet weights directly when present.
        self.encoder = smp.encoders.get_encoder(
            enc_map[backbone_name], in_channels=3, depth=5, weights=None
        )
        if pretrained:
            ckpt_candidates = {
                "resnet34_fpn": Path.home() / ".cache/torch/hub/checkpoints/resnet34-333f7ec4.pth",
                "mit_b0_fpn": Path.home() / ".cache/torch/hub/checkpoints/mit_b0.pth",
            }
            local_ckpt = ckpt_candidates.get(backbone_name)
            if local_ckpt is not None and local_ckpt.is_file():
                sd = torch.load(local_ckpt, map_location="cpu", weights_only=False)
                self.encoder.load_state_dict(sd, strict=False)

        self.channel_adapter = nn.Conv2d(in_channels, 3, kernel_size=1, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.channel_adapter.weight, std=0.01)
            nn.init.zeros_(self.channel_adapter.bias)
            self.channel_adapter.weight[0, 0, 0, 0] = 1.0  # current frame
            self.channel_adapter.weight[1, 1, 0, 0] = 1.0  # local_z
            self.channel_adapter.weight[2, 2, 0, 0] = 0.5  # long_dark

        # High-res STRIDE=2 branch receives ALL 20 physics + temporal channels directly
        self.s1_stem = _conv_gn_silu(in_channels, 24, stride=1) if self.out_stride == 1 else None
        self.fine_stem = nn.Sequential(
            _conv_gn_silu(in_channels, 32, stride=1),
            _conv_gn_silu(32, 48, stride=2),
            _conv_gn_silu(48, 48, stride=1),
        )
        chs = tuple(self.encoder.out_channels)
        self.has_s2 = chs[1] > 0
        self.fine_enc_proj = (
            nn.Conv2d(chs[1], 16, kernel_size=1, bias=False) if self.has_s2 else None
        )
        self.lat5 = nn.Conv2d(chs[5], fpn_dim, 1)
        self.lat4 = nn.Conv2d(chs[4], fpn_dim, 1)
        self.lat3 = nn.Conv2d(chs[3], fpn_dim, 1)
        self.lat2 = nn.Conv2d(chs[2], fpn_dim, 1)
        self.smooth4 = _conv_gn_silu(fpn_dim, fpn_dim)
        self.smooth3 = _conv_gn_silu(fpn_dim, fpn_dim)
        self.smooth2 = _conv_gn_silu(fpn_dim, 48)
        self.line_context = LineContext(48) if line_context else None
        fine_in = 48 + (16 if self.has_s2 else 0) + 48
        self.fuse_fine = nn.Sequential(_conv_gn_silu(fine_in, 48), _conv_gn_silu(48, 32))
        self.fuse_s1 = _conv_gn_silu(56, 32) if self.out_stride == 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        s1_feat = self.s1_stem(x) if self.s1_stem is not None else None
        pad_h, pad_w = (-h) % 32, (-w) % 32
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x

        enc_in = self.channel_adapter(padded)
        feats = self.encoder(enc_in)
        fine = self.fine_stem(padded)
        if self.fine_enc_proj is not None:
            fine = torch.cat((fine, self.fine_enc_proj(feats[1])), dim=1)

        p5 = self.lat5(feats[5])
        p4 = self.smooth4(self.lat4(feats[4]) + F.interpolate(p5, size=feats[4].shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.smooth3(self.lat3(feats[3]) + F.interpolate(p4, size=feats[3].shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(feats[2]) + F.interpolate(p3, size=feats[2].shape[-2:], mode="bilinear", align_corners=False))
        if self.line_context is not None:
            p2 = self.line_context(p2)
        up = F.interpolate(p2, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        out = self.fuse_fine(torch.cat((fine, up), dim=1))
        out = out[..., : (h + 1) // CENTER_STRIDE, : (w + 1) // CENTER_STRIDE]
        if self.fuse_s1 is not None and s1_feat is not None:
            up_s1 = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
            return self.fuse_s1(torch.cat((s1_feat, up_s1), dim=1))
        return out


class RadarCenterNet(nn.Module):
    """High-res (STRIDE=1 or STRIDE=2) center-point + dense-offset + box-size + occupancy detector."""

    def __init__(
        self,
        backbone: str = "resnet34_fpn",
        pretrained_backbone: bool = True,
        dense_offsets: bool = True,
        line_context: bool = True,
        out_stride: int = 2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.dense_offsets = bool(dense_offsets)
        self.out_stride = int(out_stride)
        self.enricher = PhysicsTemporalEnricher()
        in_ch = PhysicsTemporalEnricher.OUT_CHANNELS
        if backbone == "tiny":
            self.backbone: nn.Module = TinyCenterBackbone(
                in_channels=in_ch, line_context=line_context, out_stride=self.out_stride
            )
        elif backbone == "tiny_wide":
            self.backbone = TinyCenterBackbone(
                in_channels=in_ch,
                line_context=line_context,
                out_stride=self.out_stride,
                width_mult=1.5,
                dropout=0.15,
            )
        else:
            self.backbone = PretrainedFPNCenterBackbone(
                backbone_name=backbone,
                in_channels=in_ch,
                pretrained=pretrained_backbone,
                line_context=line_context,
                out_stride=self.out_stride,
            )
        self.head = nn.Conv2d(32, 6, kernel_size=1)
        with torch.no_grad():
            self.head.bias[0] = -4.0
            self.head.bias[3:5] = torch.tensor([2.0, 2.7])

    def center_offsets(self, logits: torch.Tensor) -> torch.Tensor:
        return 1.5 * logits.tanh() if self.dense_offsets else logits.sigmoid()

    def forward(self, stacked_frames: torch.Tensor) -> torch.Tensor:
        enriched = self.enricher(stacked_frames)
        feat = self.backbone(enriched)
        return self.head(feat)


def local_gain_view(tensor: torch.Tensor, gain: float = 1.35) -> torch.Tensor:
    """Boost local contrast of all aligned frames uniformly before forward pass."""
    local = F.avg_pool2d(tensor, 11, stride=1, padding=5, count_include_pad=False)
    return torch.lerp(local, tensor, float(gain)).clamp(0.0, 1.0)


def fuse_center_maps(outputs: Sequence[torch.Tensor]) -> torch.Tensor:
    individual = torch.stack(list(outputs), dim=0)
    probs = individual[:, :, :1].sigmoid()
    pooled = probs.mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
    weights = probs.square()
    geom = (individual[:, :, 1:] * weights).sum(dim=0) / weights.sum(dim=0).clamp_min(1e-9)
    return torch.cat((torch.logit(pooled), geom), dim=1)


def make_center_targets(
    boxes_list: Sequence[np.ndarray],
    height: int,
    width: int,
    dense_offsets: bool = True,
    stride: int = CENTER_STRIDE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build Gaussian center heatmap, foreground occupancy, and dense regression targets."""
    bsize = len(boxes_list)
    heat = np.zeros((bsize, height, width), dtype=np.float32)
    fg = np.zeros_like(heat)
    addresses: List[Tuple[int, int, int]] = []
    values: List[Tuple[float, float, float, float]] = []
    s = float(stride)
    for i, boxes in enumerate(boxes_list):
        arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        for x0, y0, x1, y1 in arr:
            bw = float(x1 - x0)
            bh = float(y1 - y0)
            if bw <= 0.5 or bh <= 0.5:
                continue
            cx = float(x0 + x1) / (2.0 * s)
            cy = float(y0 + y1) / (2.0 * s)
            gx = min(max(int(np.rint(cx)) if dense_offsets else int(cx), 0), width - 1)
            gy = min(max(int(np.rint(cy)) if dense_offsets else int(cy), 0), height - 1)
            sigma = float(np.clip(min(bw, bh) / (3.0 * s), 1.2, 3.0))
            radius = int(np.ceil(3.0 * sigma))
            l, r = max(0, gx - radius), min(width, gx + radius + 1)
            t, b = max(0, gy - radius), min(height, gy + radius + 1)
            dx = np.arange(l, r, dtype=np.float32) - gx
            dy = np.arange(t, b, dtype=np.float32) - gy
            bump = np.exp(-(dx[None, :] ** 2 + dy[:, None] ** 2) / (2.0 * sigma * sigma))
            np.maximum(heat[i, t:b, l:r], bump, out=heat[i, t:b, l:r])
            unc = 1 if dense_offsets else 0
            for yy in range(max(0, gy - unc), min(height, gy + unc + 1)):
                for xx in range(max(0, gx - unc), min(width, gx + unc + 1)):
                    addresses.append((i, yy, xx))
                    values.append((cx - xx, cy - yy, float(np.log(bw)), float(np.log(bh))))
            fg[
                i,
                max(0, int(y0 // s)) : min(height, int(np.ceil(y1 / s))),
                max(0, int(x0 // s)) : min(width, int(np.ceil(x1 / s))),
            ] = 1.0
    addr_arr = np.asarray(addresses, dtype=np.int64).reshape(-1, 3)
    val_arr = np.asarray(values, dtype=np.float32).reshape(-1, 4)
    return heat, fg, addr_arr, val_arr


def nwd_similarity(
    center_a: torch.Tensor,
    size_a: torch.Tensor,
    center_b: torch.Tensor,
    size_b: torch.Tensor,
    scale: float = 6.0,
) -> torch.Tensor:
    delta = torch.cat((center_a - center_b, (size_a - size_b) * 0.5), dim=1)
    return torch.exp(-torch.linalg.vector_norm(delta, dim=1) / float(scale))


def peak_ranking_loss(
    logits: torch.Tensor, heat: torch.Tensor, margin_target: float = 2.0, topk: int = 32
) -> torch.Tensor:
    """Push true GT center logits above the hardest false background peaks in the tile."""
    batch, y, x = torch.where(heat == 1.0)
    if not len(batch):
        return logits.new_zeros(())
    with torch.no_grad():
        peaks = logits == F.max_pool2d(logits[:, None], 3, stride=1, padding=1)[:, 0]
        negatives = peaks & (heat < 0.05)
    top = logits.masked_fill(~negatives, -1e4).flatten(1).topk(min(int(topk), logits[0].numel())).values
    positive = logits[batch, y, x]
    margin = F.softplus(float(margin_target) + top[batch] - positive[:, None])
    return margin.sum() / max(1, margin.numel())


def center_detection_loss(
    model: RadarCenterNet,
    output: torch.Tensor,
    boxes_list: Sequence[np.ndarray],
    *,
    nwd_scale: float = 6.0,
    rank_peaks: bool = True,
    quality_focal: bool = False,
) -> torch.Tensor:
    """Combined Focal/QFL + Peak-Ranking + NWD + GIoU + SmoothL1 + Occupancy loss."""
    device = output.device
    stride = int(getattr(model, "out_stride", CENTER_STRIDE))
    heat_np, fg_np, addr_np, val_np = make_center_targets(
        boxes_list, *output.shape[-2:], dense_offsets=model.dense_offsets, stride=stride
    )
    heat = torch.from_numpy(heat_np).to(device)
    fg = torch.from_numpy(fg_np).to(device)
    prob = output[:, 0].sigmoid()
    centers = heat == 1.0

    occ_loss = F.binary_cross_entropy_with_logits(
        output[:, 5], fg, pos_weight=output.new_tensor(4.0)
    )
    geom_loss = output.new_zeros(())
    overlap_q = None
    if len(addr_np):
        addr = torch.from_numpy(addr_np).to(device)
        vals = torch.from_numpy(val_np).to(device)
        bi, yy, xx = addr.T
        reg = output[bi, 1:5, yy, xx]
        delta = model.center_offsets(reg[:, :2])
        off_loss = F.smooth_l1_loss(delta, vals[:, :2], reduction="mean")
        sz_loss = F.smooth_l1_loss(reg[:, 2:].clamp(-1.0, 4.6), vals[:, 2:], reduction="mean")
        p_ctr, t_ctr = float(stride) * delta, float(stride) * vals[:, :2]
        p_sz = reg[:, 2:].clamp(-1.0, 4.6).exp()
        t_sz = vals[:, 2:].exp()
        p_lo, p_hi = p_ctr - 0.5 * p_sz, p_ctr + 0.5 * p_sz
        t_lo, t_hi = t_ctr - 0.5 * t_sz, t_ctr + 0.5 * t_sz
        inter = (torch.minimum(p_hi, t_hi) - torch.maximum(p_lo, t_lo)).clamp_min(0.0).prod(dim=1)
        union = (p_sz.prod(dim=1) + t_sz.prod(dim=1) - inter).clamp_min(1e-6)
        enc = (torch.maximum(p_hi, t_hi) - torch.minimum(p_lo, t_lo)).clamp_min(0.0).prod(dim=1).clamp_min(1e-6)
        iou = inter / union
        giou_loss = (1.0 - iou + (enc - union) / enc).mean()
        nwd = nwd_similarity(p_ctr, p_sz, t_ctr, t_sz, scale=nwd_scale)
        nwd_loss = (1.0 - nwd).mean()
        overlap_q = 0.5 * (iou + nwd)
        geom_loss = 3.0 * off_loss + 1.5 * sz_loss + 2.0 * giou_loss + 1.0 * nwd_loss

    if quality_focal:
        flat_q = prob.new_zeros((prob.numel(),))
        if overlap_q is not None and len(addr_np):
            h, w = prob.shape[-2:]
            loc = (bi * h + yy) * w + xx
            flat_q.scatter_reduce_(0, loc, overlap_q.detach().to(flat_q.dtype), reduce="amax")
        q = flat_q.view_as(prob)
        bce = F.binary_cross_entropy_with_logits(output[:, 0], q, reduction="none")
        cls_loss = (bce * (prob - q).square()).sum() / centers.sum().clamp_min(1)
    else:
        pos = -(1.0 - prob).square() * F.logsigmoid(output[:, 0])
        neg = -(1.0 - heat).pow(4) * prob.square() * F.logsigmoid(-output[:, 0])
        cls_loss = torch.where(centers, pos, neg).sum() / centers.sum().clamp_min(1)

    if rank_peaks:
        cls_loss = cls_loss + 1.0 * peak_ranking_loss(output[:, 0], heat)

    return cls_loss + geom_loss + 0.25 * occ_loss


def decode_center_map(
    model: RadarCenterNet,
    output: torch.Tensor,
    height: int,
    width: int,
    *,
    score_thresh: float = 0.05,
    nms_iou: float = 0.35,
    occupancy_power: float = 0.0,
    max_candidates: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode a single ``(6, H/s, W/s)`` center map into ``(N, 4)`` xyxy boxes & scores."""
    stride = float(getattr(model, "out_stride", CENTER_STRIDE))
    heat = output[0].sigmoid()
    if occupancy_power > 0.0:
        heat = heat * output[5].sigmoid().pow(occupancy_power)
    local = heat == F.max_pool2d(heat[None, None], 3, stride=1, padding=1)[0, 0]
    heat = heat.masked_fill(~local, 0.0)
    flat = heat.flatten()
    k = min(int(max_candidates), flat.numel())
    scores, idx = flat.topk(k)
    keep = scores >= float(score_thresh)
    scores, idx = scores[keep], idx[keep]
    if not len(idx):
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
    cols = output.shape[-1]
    yy = torch.div(idx, cols, rounding_mode="floor")
    xx = idx % cols
    delta = model.center_offsets(output[1:3, yy, xx].T)
    ctr = stride * (torch.stack((xx, yy), dim=1).to(delta.dtype) + delta)
    half = output[3:5, yy, xx].T.clamp(-1.0, 4.6).exp() * 0.5
    boxes = torch.cat((ctr - half, ctr + half), dim=1)
    boxes[:, 0::2].clamp_(0.0, float(width))
    boxes[:, 1::2].clamp_(0.0, float(height))
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores = boxes[valid], scores[valid]
    if not len(boxes):
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
    kept = nms(boxes, scores, float(nms_iou))
    return boxes[kept].cpu().numpy().astype(np.float32), scores[kept].cpu().numpy().astype(np.float32)


def predict_center_map_and_boxes(
    model: RadarCenterNet,
    stack_tensor: torch.Tensor,
    height: int,
    width: int,
    *,
    contrast_gain: float = 0.0,
    score_thresh: float = 0.05,
    nms_iou: float = 0.35,
    occupancy_power: float = 0.0,
    max_candidates: int = 256,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Run batched forward (+ optional contrast-gain fusion) with AMP on CUDA."""
    use_amp = stack_tensor.device.type == "cuda"
    has_gain = bool(contrast_gain and contrast_gain > 0.0 and abs(contrast_gain - 1.0) > 1e-3)
    with torch.inference_mode():
        if has_gain:
            batch_in = torch.cat((stack_tensor, local_gain_view(stack_tensor, float(contrast_gain))), dim=0)
            with torch.amp.autocast("cuda", enabled=use_amp):
                raw_out = model(batch_in).float()
            fused = fuse_center_maps([raw_out[0:1], raw_out[1:2]])[0]
        else:
            with torch.amp.autocast("cuda", enabled=use_amp):
                fused = model(stack_tensor).float()[0]
        boxes, scores = decode_center_map(
            model,
            fused,
            height,
            width,
            score_thresh=score_thresh,
            nms_iou=nms_iou,
            occupancy_power=occupancy_power,
            max_candidates=max_candidates,
        )
        return boxes, scores, fused


def predict_center_tensor(
    model: RadarCenterNet,
    stack_tensor: torch.Tensor,
    height: int,
    width: int,
    *,
    contrast_gain: float = 0.0,
    score_thresh: float = 0.05,
    nms_iou: float = 0.35,
    occupancy_power: float = 0.0,
    max_candidates: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run forward (+ optional contrast-gain fusion) and decode boxes cleanly."""
    boxes, scores, _ = predict_center_map_and_boxes(
        model,
        stack_tensor,
        height,
        width,
        contrast_gain=contrast_gain,
        score_thresh=score_thresh,
        nms_iou=nms_iou,
        occupancy_power=occupancy_power,
        max_candidates=max_candidates,
    )
    return boxes, scores


def save_center_checkpoint(
    model: RadarCenterNet,
    weights_path: str | Path,
    meta_path: str | Path,
    metadata: Dict[str, object],
) -> None:
    wp = Path(weights_path)
    mp = Path(meta_path)
    wp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), wp)
    payload = dict(metadata)
    payload["weights"] = wp.name
    mp.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_center_checkpoint(
    meta_or_weights_path: str | Path,
    device: str | torch.device = "auto",
) -> Tuple[RadarCenterNet, Dict[str, object]]:
    p = Path(meta_or_weights_path)
    meta: Dict[str, object] = {}
    if p.suffix.lower() == ".json":
        meta = json.loads(p.read_text(encoding="utf-8"))
        wp = p.with_name(str(meta.get("weights", "radar_center_causal.pt")))
    else:
        wp = p
        cand = p.with_suffix(".json")
        if cand.is_file():
            meta = json.loads(cand.read_text(encoding="utf-8"))

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    model = RadarCenterNet(
        backbone=str(meta.get("backbone", "resnet34_fpn")),
        pretrained_backbone=False,
        dense_offsets=bool(meta.get("dense_offsets", True)),
        line_context=bool(meta.get("line_context", True)),
        out_stride=int(meta.get("out_stride", CENTER_STRIDE)),
    )
    state = torch.load(wp, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(dev).eval()
    return model, meta


def affine_stack_to_rgb(stack_f32: np.ndarray, signed: bool = False) -> np.ndarray:
    """Convert ``(7, H, W)`` aligned causal stack -> uint8 RGB for YOLO11-P2 inference."""
    cur = stack_f32[0]
    mu = cv2.boxFilter(cur, -1, (25, 25), borderType=cv2.BORDER_REPLICATE)
    sq = cv2.boxFilter(cur * cur, -1, (25, 25), borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sq - mu * mu, 0.012 ** 2))
    r_ch = np.clip(0.5 + 0.18 * (cur - mu) / std, 0.0, 1.0)

    q75_bg = np.quantile(stack_f32[3:], 0.75, axis=0)
    if signed:
        g_ch = np.clip(0.5 + 3.0 * (q75_bg - cur), 0.0, 1.0)
        fast_med = np.median(stack_f32[1:4], axis=0)
        b_ch = np.clip(0.5 + 3.0 * (fast_med - cur), 0.0, 1.0)
    else:
        g_ch = np.clip(5.0 * np.maximum(0.0, q75_bg - cur), 0.0, 1.0)
        fast_bg = np.max(stack_f32[1:4], axis=0)
        b_ch = np.clip(5.0 * np.maximum(0.0, fast_bg - cur), 0.0, 1.0)

    rgb = np.stack((r_ch, g_ch, b_ch), axis=-1)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def _wbf_single_frame(
    sources: Sequence[Tuple[np.ndarray, np.ndarray]],
    weights: Sequence[float],
    iou_thr: float = 0.32,
    nms_iou: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted Box Fusion across causal single-frame detector outputs."""
    items: List[Tuple[float, int, np.ndarray]] = []
    for m_idx, ((boxes, scores), mw) in enumerate(zip(sources, weights, strict=True)):
        w_f = float(mw)
        if w_f <= 0.0 or len(boxes) == 0:
            continue
        ws_arr = np.asarray(scores, dtype=np.float32) * w_f
        for i in range(len(boxes)):
            if ws_arr[i] > 0.0:
                items.append((float(ws_arr[i]), m_idx, boxes[i]))
    if not items:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
    items.sort(reverse=True, key=lambda x: x[0])

    n_items = len(items)
    rep_boxes = np.empty((n_items, 4), dtype=np.float32)
    rep_areas = np.empty(n_items, dtype=np.float32)
    weighted_sum = np.empty((n_items, 4), dtype=np.float32)
    weight_tot = np.empty(n_items, dtype=np.float32)
    score_tot = np.empty(n_items, dtype=np.float32)
    cluster_models: List[set[int]] = []
    n_cl = 0

    for ws, m_idx, box in items:
        b_area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
        best_c = -1
        if n_cl > 0 and b_area > 0.0:
            reps = rep_boxes[:n_cl]
            ix1 = np.maximum(box[0], reps[:, 0])
            iy1 = np.maximum(box[1], reps[:, 1])
            ix2 = np.minimum(box[2], reps[:, 2])
            iy2 = np.minimum(box[3], reps[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            ious = inter / np.maximum(b_area + rep_areas[:n_cl] - inter, 1e-6)
            cand_idx = int(np.argmax(ious))
            if ious[cand_idx] >= iou_thr:
                best_c = cand_idx
        if best_c >= 0:
            weighted_sum[best_c] += ws * box
            weight_tot[best_c] += ws
            if m_idx not in cluster_models[best_c]:
                score_tot[best_c] += ws
                cluster_models[best_c].add(m_idx)
            new_rep = weighted_sum[best_c] / weight_tot[best_c]
            rep_boxes[best_c] = new_rep
            rep_areas[best_c] = max(0.0, float(new_rep[2] - new_rep[0])) * max(0.0, float(new_rep[3] - new_rep[1]))
        else:
            weighted_sum[n_cl] = ws * box
            weight_tot[n_cl] = ws
            score_tot[n_cl] = ws
            rep_boxes[n_cl] = box
            rep_areas[n_cl] = b_area
            cluster_models.append({m_idx})
            n_cl += 1

    w_sum = max(float(sum(weights)), 1e-6)
    out_b = rep_boxes[:n_cl]
    out_s = score_tot[:n_cl] / w_sum
    kept = nms(torch.from_numpy(out_b), torch.from_numpy(out_s), float(nms_iou)).numpy()
    return out_b[kept], out_s[kept]


def _yolo_tta_predict(
    model,
    rgb: np.ndarray,
    imgsz: int,
    device_str: str,
    use_tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not use_tta:
        r1 = model.predict(bgr, imgsz=imgsz, conf=0.02, iou=0.45, verbose=False, device=device_str)[0]
        b1 = r1.boxes.xyxy.cpu().numpy() if len(r1.boxes) else np.empty((0, 4), dtype=np.float32)
        s1 = r1.boxes.conf.cpu().numpy() if len(r1.boxes) else np.empty(0, dtype=np.float32)
        return b1, s1

    w = rgb.shape[1]
    res = model.predict(
        [bgr, np.ascontiguousarray(bgr[:, ::-1])],
        imgsz=imgsz,
        conf=0.02,
        iou=0.45,
        verbose=False,
        device=device_str,
    )
    r1, r2 = res[0], res[1]
    b1 = r1.boxes.xyxy.cpu().numpy() if len(r1.boxes) else np.empty((0, 4), dtype=np.float32)
    s1 = r1.boxes.conf.cpu().numpy() if len(r1.boxes) else np.empty(0, dtype=np.float32)
    b2 = r2.boxes.xyxy.cpu().numpy() if len(r2.boxes) else np.empty((0, 4), dtype=np.float32)
    s2 = r2.boxes.conf.cpu().numpy() if len(r2.boxes) else np.empty(0, dtype=np.float32)
    if len(b2):
        b2[:, [0, 2]] = float(w) - b2[:, [2, 0]]
    if not len(b1) or not len(b2):
        return b1, s1
    fb: List[np.ndarray] = []
    fs: List[float] = []
    used = set()
    b1_a = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    b2_a = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    for i in range(len(b1)):
        ix1 = np.maximum(b1[i, 0], b2[:, 0])
        iy1 = np.maximum(b1[i, 1], b2[:, 1])
        ix2 = np.minimum(b1[i, 2], b2[:, 2])
        iy2 = np.minimum(b1[i, 3], b2[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        ious = inter / np.maximum(b1_a[i] + b2_a - inter, 1e-6)
        j = int(ious.argmax())
        if ious[j] >= 0.40 and j not in used:
            used.add(j)
            fb.append((s1[i] * b1[i] + s2[j] * b2[j]) / max(s1[i] + s2[j], 1e-6))
            fs.append(float(0.5 * (s1[i] + s2[j]) * 1.15))
        else:
            fb.append(b1[i])
            fs.append(float(s1[i] * 0.65))
    for j in range(len(b2)):
        if j not in used:
            fb.append(b2[j])
            fs.append(float(s2[j] * 0.65))
    fb_arr = np.asarray(fb, dtype=np.float32)
    fs_arr = np.asarray(fs, dtype=np.float32)
    kept = nms(torch.from_numpy(fb_arr), torch.from_numpy(fs_arr), 0.35).numpy()
    return fb_arr[kept], fs_arr[kept]


class CausalAffineTBDTracker:
    """Strictly causal ego-motion-compensated Track-Before-Detect tracker & rescorer.

    Propagates Kalman track states across rotating/translating Video-SAR frames
    using ``CausalAffineStack.last_step_matrix``, suppresses static clutter in the
    ground-stabilized frame, stabilizes box geometry, and optionally recovers
    1-frame dropouts via continuous center-heatmap + aligned shadow-deficit probing.
    """

    def __init__(
        self,
        *,
        cand_min: float = 0.02,
        out_thresh: float = 0.08,
        init_gate_px: float = 15.0,
        track_gate_px: float = 8.5,
        max_age: int = 4,
        min_disp_gnd: float = 2.5,
        min_speed_gnd: float = 0.6,
        box_smooth: float = 0.55,
        vel_lead: float = 0.0,
        coast_frames: int = 1,
        tbd_probe: bool = True,
        unconf_mult: float = 0.60,
        static_mult: float = 0.25,
        boost_coeff: float = 0.05,
        post_nms_iou: float = 0.40,
    ) -> None:
        self.cand_min = float(cand_min)
        self.out_thresh = float(out_thresh)
        self.init_gate_px = float(init_gate_px)
        self.track_gate_px = float(track_gate_px)
        self.max_age = int(max_age)
        self.min_disp_gnd = float(min_disp_gnd)
        self.min_speed_gnd = float(min_speed_gnd)
        self.box_smooth = float(box_smooth)
        self.vel_lead = float(vel_lead)
        self.coast_frames = int(coast_frames)
        self.tbd_probe = bool(tbd_probe)
        self.unconf_mult = float(unconf_mult)
        self.static_mult = float(static_mult)
        self.boost_coeff = float(boost_coeff)
        self.post_nms_iou = float(post_nms_iou)

        self._tracks: List[dict] = []
        self._next_id: int = 1
        self._F = np.eye(6, dtype=np.float64)
        self._F[0, 4] = 1.0
        self._F[1, 5] = 1.0
        self._H = np.zeros((4, 6), dtype=np.float64)
        self._H[:4, :4] = np.eye(4, dtype=np.float64)
        self._Q = np.diag([0.55, 0.55, 0.25, 0.25, 0.65, 0.65]).astype(np.float64)

    def reset(self) -> None:
        self._tracks = []
        self._next_id = 1

    def _warp_and_predict(self, r2: np.ndarray, tr2: np.ndarray, scale: float) -> None:
        for tr in self._tracks:
            tr["mean"][:2] = r2 @ tr["mean"][:2] + tr2
            tr["mean"][2:4] *= scale
            tr["mean"][4:6] = r2 @ tr["mean"][4:6]
            tr["anchor"] = r2 @ tr["anchor"] + tr2
            tr["mean"] = self._F @ tr["mean"]
            tr["mean"][2] = max(float(tr["mean"][2]), 2.0)
            tr["mean"][3] = max(float(tr["mean"][3]), 2.0)
            tr["cov"] = self._F @ tr["cov"] @ self._F.T + self._Q
            tr["age"] += 1

    def _associate(
        self, boxes: np.ndarray, scores: np.ndarray
    ) -> Tuple[set[int], Dict[int, int]]:
        matched_tr: set[int] = set()
        matched_det: Dict[int, int] = {}
        if not self._tracks or not len(boxes):
            return matched_tr, matched_det

        det_c = np.column_stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5))
        det_wh = np.column_stack((boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]))
        tr_c = np.array([tr["mean"][:2] for tr in self._tracks], dtype=np.float64)
        tr_wh = np.array([tr["mean"][2:4] for tr in self._tracks], dtype=np.float64)

        dists = np.linalg.norm(tr_c[:, None, :] - det_c[None, :, :], axis=2)
        gates = np.array(
            [
                self.init_gate_px if tr["hits"] == 1 else self.track_gate_px * (1.0 + 0.25 * (tr["age"] - 1))
                for tr in self._tracks
            ],
            dtype=np.float64,
        )[:, None]
        size_ratio = np.maximum(
            tr_wh[:, None, 0] / np.maximum(det_wh[None, :, 0], 1.0),
            det_wh[None, :, 0] / np.maximum(tr_wh[:, None, 0], 1.0),
        )
        valid = (dists <= gates) & (size_ratio <= 2.5)
        cost = np.where(valid, dists / np.maximum(gates, 1.0) - 0.15 * scores[None, :], 1e6)

        used_dets: set[int] = set()
        groups = (
            [i for i, tr in enumerate(self._tracks) if tr["hits"] >= 2],
            [i for i, tr in enumerate(self._tracks) if tr["hits"] < 2],
        )
        for grp in groups:
            avail = [j for j in range(len(boxes)) if j not in used_dets]
            if not grp or not avail:
                continue
            ri, ci = linear_sum_assignment(cost[np.ix_(grp, avail)])
            for r_l, c_l in zip(ri, ci):
                ti, dj = grp[int(r_l)], avail[int(c_l)]
                if valid[ti, dj]:
                    matched_tr.add(ti)
                    matched_det[ti] = dj
                    used_dets.add(dj)
        return matched_tr, matched_det

    @staticmethod
    def _box_shadow_cues(
        stack: Optional[np.ndarray],
        box: np.ndarray,
        shadow_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[float, float]:
        if shadow_maps is not None:
            long_def_map, fast_def_map = shadow_maps
            h_img, w_img = long_def_map.shape
            x0 = max(0, int(np.floor(box[0])))
            y0 = max(0, int(np.floor(box[1])))
            x1 = min(w_img, int(np.ceil(box[2])))
            y1 = min(h_img, int(np.ceil(box[3])))
            if x1 <= x0 or y1 <= y0:
                return 0.0, 0.0
            return (
                float(np.percentile(long_def_map[y0:y1, x0:x1], 75)),
                float(np.percentile(fast_def_map[y0:y1, x0:x1], 75)),
            )
        if stack is None or stack.ndim != 3 or stack.shape[0] < 4:
            return 0.0, 0.0
        _, h_img, w_img = stack.shape
        x0 = max(0, int(np.floor(box[0])))
        y0 = max(0, int(np.floor(box[1])))
        x1 = min(w_img, int(np.ceil(box[2])))
        y1 = min(h_img, int(np.ceil(box[3])))
        if x1 <= x0 or y1 <= y0:
            return 0.0, 0.0
        cur_crop = stack[0, y0:y1, x0:x1]
        long_bg = np.quantile(stack[3:, y0:y1, x0:x1], 0.75, axis=0)
        fast_bg = np.median(stack[1:4, y0:y1, x0:x1], axis=0)
        return (
            float(np.percentile(long_bg - cur_crop, 75)),
            float(np.percentile(fast_bg - cur_crop, 75)),
        )

    def _update_matched(
        self,
        tr: dict,
        box: np.ndarray,
        score: float,
        r2: np.ndarray,
        tr2: np.ndarray,
        stack: Optional[np.ndarray],
        shadow_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        cx = 0.5 * float(box[0] + box[2])
        cy = 0.5 * float(box[1] + box[3])
        bw = max(2.0, float(box[2] - box[0]))
        bh = max(2.0, float(box[3] - box[1]))
        dt = max(1, int(tr["age"]))
        last_w = r2 @ tr["last_obs_pos"] + tr2 if dt == 1 else tr["last_obs_warped"]
        step_v = (np.array([cx, cy], dtype=np.float64) - last_w) / float(dt)

        if tr["hits"] == 1:
            tr["mean"][:4] = [cx, cy, bw, bh]
            tr["mean"][4:6] = step_v
            tr["vel_cos_ema"] = 1.0
        else:
            sp1 = float(np.linalg.norm(step_v))
            sp2 = float(np.linalg.norm(tr["mean"][4:6]))
            cos_v = float(np.dot(step_v, tr["mean"][4:6]) / (sp1 * sp2)) if (sp1 > 0.5 and sp2 > 0.5) else 0.5
            tr["vel_cos_ema"] = 0.6 * tr["vel_cos_ema"] + 0.4 * cos_v
            z = np.array([cx, cy, bw, bh], dtype=np.float64)
            r_scale = max(0.20, 1.10 - 1.5 * float(np.clip(score, 0.02, 0.99)))
            r_mat = np.diag([2.2 * r_scale, 2.2 * r_scale, 3.5 * r_scale, 3.5 * r_scale])
            s_mat = self._H @ tr["cov"] @ self._H.T + r_mat
            k_gain = np.linalg.solve(s_mat.T, (tr["cov"] @ self._H.T).T).T
            tr["mean"] = tr["mean"] + k_gain @ (z - self._H @ tr["mean"])
            tr["cov"] = (np.eye(6) - k_gain @ self._H) @ tr["cov"]

        tr["last_obs_pos"] = np.array([cx, cy], dtype=np.float64)
        tr["last_obs_warped"] = np.array([cx, cy], dtype=np.float64)
        tr["raw_box"] = box.copy()
        tr["raw_score"] = float(score)
        tr["phys"] = self._box_shadow_cues(stack, box, shadow_maps=shadow_maps)
        tr["ema_score"] = 0.55 * tr["ema_score"] + 0.45 * float(score)
        tr["hits"] += 1
        tr["age"] = 0
        tr["span"] += 1

    def _probe_coasting(
        self,
        tr: dict,
        stack: Optional[np.ndarray],
        center_map: Optional[torch.Tensor],
        model: Optional[RadarCenterNet],
        height: int,
        width: int,
        shadow_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Optional[Tuple[np.ndarray, float]]:
        kc = tr["mean"][:4]
        cx, cy, bw, bh = float(kc[0]), float(kc[1]), float(kc[2]), float(kc[3])
        pred_box = np.array([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dtype=np.float64)
        if not self.tbd_probe or center_map is None or model is None:
            if stack is not None or shadow_maps is not None:
                ld, fd = self._box_shadow_cues(stack, pred_box, shadow_maps=shadow_maps)
                if ld < 0.02 and fd < 0.015:
                    return None
            return pred_box, float(tr["ema_score"] * (0.70 ** tr["age"]))

        stride = float(getattr(model, "out_stride", CENTER_STRIDE))
        _, mh, mw = center_map.shape
        gx, gy = cx / stride, cy / stride
        rad = max(1, int(np.ceil(3.0 / stride)))
        x0 = max(0, int(np.floor(gx - rad)))
        x1 = min(mw, int(np.ceil(gx + rad)) + 1)
        y0 = max(0, int(np.floor(gy - rad)))
        y1 = min(mh, int(np.ceil(gy + rad)) + 1)
        if x1 <= x0 or y1 <= y0:
            return None

        sub_hm = center_map[0, y0:y1, x0:x1].sigmoid().detach().cpu().numpy()
        iy, ix = np.unravel_index(int(np.argmax(sub_hm)), sub_hm.shape)
        hm_peak = float(sub_hm[iy, ix])
        px, py = x0 + ix, y0 + iy

        pred_box = np.array([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dtype=np.float64)
        _, fd = self._box_shadow_cues(stack, pred_box, shadow_maps=shadow_maps)
        if hm_peak < 0.03 and fd < 0.025:
            return None

        off_raw = center_map[1:3, py : py + 1, px : px + 1].squeeze(-1).T
        delta = model.center_offsets(off_raw)[0].detach().cpu().numpy()
        wh_pred = center_map[3:5, py, px].clamp(-1.0, 4.6).exp().detach().cpu().numpy()
        rcx = 0.65 * cx + 0.35 * stride * (float(px) + float(delta[0]))
        rcy = 0.65 * cy + 0.35 * stride * (float(py) + float(delta[1]))
        rw = 0.80 * bw + 0.20 * float(wh_pred[0])
        rh = 0.80 * bh + 0.20 * float(wh_pred[1])
        box = np.array([rcx - 0.5 * rw, rcy - 0.5 * rh, rcx + 0.5 * rw, rcy + 0.5 * rh], dtype=np.float64)
        score = (0.75 * tr["ema_score"] + 0.25 * hm_peak) * (0.72 ** tr["age"])
        return box, float(score)

    def _apply_box_refinement(self, tr: dict, base_box: np.ndarray, apply_smooth: bool) -> np.ndarray:
        b = base_box.copy()
        if apply_smooth and self.box_smooth > 0.0 and tr["hits"] >= 2:
            kc = tr["mean"][:4]
            kb = np.array(
                [kc[0] - 0.5 * kc[2], kc[1] - 0.5 * kc[3], kc[0] + 0.5 * kc[2], kc[1] + 0.5 * kc[3]],
                dtype=np.float64,
            )
            b = (1.0 - self.box_smooth) * b + self.box_smooth * kb
        if self.vel_lead != 0.0 and tr["hits"] >= 2:
            vx, vy = float(tr["mean"][4]), float(tr["mean"][5])
            b[0::2] += self.vel_lead * vx
            b[1::2] += self.vel_lead * vy
        return b

    def update(
        self,
        step_matrix: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        height: int,
        width: int,
        *,
        stack: Optional[np.ndarray] = None,
        shadow_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        center_map: Optional[torch.Tensor] = None,
        model: Optional[RadarCenterNet] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = np.asarray(step_matrix, dtype=np.float64)
        r2 = m[:2, :2]
        tr2 = m[:2, 2]
        scale = float(np.hypot(r2[0, 0], r2[1, 0]))
        self._warp_and_predict(r2, tr2, scale)

        if shadow_maps is None and stack is not None and stack.ndim == 3 and stack.shape[0] >= 4:
            cur_2d = stack[0]
            shadow_maps = (
                (np.quantile(stack[3:], 0.75, axis=0) - cur_2d).astype(np.float32),
                (np.median(stack[1:4], axis=0) - cur_2d).astype(np.float32),
            )

        keep = scores >= self.cand_min
        cand_boxes = np.asarray(boxes[keep], dtype=np.float64)
        cand_scores = np.asarray(scores[keep], dtype=np.float64)
        matched_tr, matched_det = self._associate(cand_boxes, cand_scores)

        for ti, dj in matched_det.items():
            self._update_matched(
                self._tracks[ti],
                cand_boxes[dj],
                float(cand_scores[dj]),
                r2,
                tr2,
                stack,
                shadow_maps=shadow_maps,
            )

        for ti, tr in enumerate(self._tracks):
            if ti not in matched_tr:
                tr["last_obs_warped"] = r2 @ tr["last_obs_warped"] + tr2
                tr["span"] += 1

        used_dets = set(matched_det.values())
        for dj in range(len(cand_boxes)):
            if dj in used_dets:
                continue
            box = cand_boxes[dj]
            sc = float(cand_scores[dj])
            cx = 0.5 * float(box[0] + box[2])
            cy = 0.5 * float(box[1] + box[3])
            bw = max(2.0, float(box[2] - box[0]))
            bh = max(2.0, float(box[3] - box[1]))
            self._tracks.append(
                {
                    "id": self._next_id,
                    "mean": np.array([cx, cy, bw, bh, 0.0, 0.0], dtype=np.float64),
                    "cov": np.diag([3.0, 3.0, 4.0, 4.0, 12.0, 12.0]).astype(np.float64),
                    "anchor": np.array([cx, cy], dtype=np.float64),
                    "last_obs_pos": np.array([cx, cy], dtype=np.float64),
                    "last_obs_warped": np.array([cx, cy], dtype=np.float64),
                    "vel_cos_ema": 0.5,
                    "raw_box": box.copy(),
                    "raw_score": sc,
                    "phys": self._box_shadow_cues(stack, box, shadow_maps=shadow_maps),
                    "ema_score": sc,
                    "hits": 1,
                    "age": 0,
                    "span": 1,
                }
            )
            self._next_id += 1

        out_boxes: List[np.ndarray] = []
        out_scores: List[float] = []
        out_tids: List[int] = []
        for tr in self._tracks:
            disp_gnd = float(np.linalg.norm(tr["mean"][:2] - tr["anchor"]))
            spd_gnd = float(np.linalg.norm(tr["mean"][4:6]))
            is_moving = disp_gnd >= self.min_disp_gnd and spd_gnd >= self.min_speed_gnd

            if tr["age"] == 0:
                ld, fd = tr["phys"]
                phys_factor = float(np.clip(0.80 + 3.5 * max(0.0, fd) + 1.2 * max(0.0, ld), 0.80, 1.25))
                if tr["hits"] == 1:
                    score = tr["raw_score"] * self.unconf_mult
                elif not is_moving:
                    score = tr["raw_score"] * self.static_mult
                else:
                    hit_b = min(1.0, float(tr["hits"] - 1) / 4.0)
                    vel_b = 0.75 + 0.25 * max(0.0, tr["vel_cos_ema"])
                    density = float(tr["hits"]) / float(max(tr["span"], 1))
                    score = (
                        0.70 * tr["raw_score"] + 0.30 * tr["ema_score"] + self.boost_coeff * hit_b * density
                    ) * vel_b * phys_factor
                if score < self.out_thresh:
                    continue
                b = self._apply_box_refinement(tr, tr["raw_box"], apply_smooth=True)
            elif self.coast_frames > 0 and tr["age"] <= self.coast_frames and tr["hits"] >= 3 and is_moving:
                probed = self._probe_coasting(
                    tr,
                    stack,
                    center_map,
                    model,
                    height,
                    width,
                    shadow_maps=shadow_maps,
                )
                if probed is None:
                    continue
                b_raw, score = probed
                if score < self.out_thresh:
                    continue
                b = self._apply_box_refinement(tr, b_raw, apply_smooth=False)
            else:
                continue

            b[0::2] = np.clip(b[0::2], 0.0, float(width))
            b[1::2] = np.clip(b[1::2], 0.0, float(height))
            if b[2] > b[0] and b[3] > b[1]:
                out_boxes.append(b)
                out_scores.append(float(score))
                out_tids.append(int(tr["id"]))

        self._tracks = [tr for tr in self._tracks if tr["age"] <= self.max_age]

        if not out_boxes:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int64),
            )
        fb = np.asarray(out_boxes, dtype=np.float32)
        fs = np.asarray(out_scores, dtype=np.float32)
        ft = np.asarray(out_tids, dtype=np.int64)
        if self.post_nms_iou > 0.0 and len(fb) > 1:
            kept = nms(torch.from_numpy(fb), torch.from_numpy(fs), self.post_nms_iou).numpy()
            fb, fs, ft = fb[kept], fs[kept], ft[kept]
        return fb, fs, ft


class RadarCenterCausalDetector:
    """Strictly causal v2 detector adapter implementing ``predict_sequence(frames)``."""

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/snl_center_v2/weights/radar_center_causal.json",
        *,
        high_thresh: Optional[float] = None,
        low_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        contrast_gain: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        track_confirmations: Optional[int] = None,
        tbd_enabled: Optional[bool] = None,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.name = "radar_center_causal"
        p = Path(checkpoint_path)
        if not p.exists():
            repo_cand = Path(__file__).resolve().parents[1] / checkpoint_path
            if repo_cand.exists():
                p = repo_cand
        self.checkpoint_path = p
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"RadarCenterCausalDetector checkpoint not found: {self.checkpoint_path}. "
                "Train with scripts/train_snl_center.py first."
            )
        self.model, self.meta = load_center_checkpoint(self.checkpoint_path, device=device)
        self.device = next(self.model.parameters()).device
        self.high_thresh = float(
            high_thresh if high_thresh is not None else self.meta.get("threshold", 0.25)
        )
        raw_low = low_thresh if low_thresh is not None else self.meta.get("low_threshold", None)
        self.low_thresh = float(raw_low) if raw_low is not None else max(0.05, self.high_thresh - 0.12)
        self.nms_iou = float(nms_iou if nms_iou is not None else self.meta.get("nms_iou", 0.35))
        self.contrast_gain = float(
            contrast_gain if contrast_gain is not None else self.meta.get("contrast_gain", 1.35)
        )
        self.occupancy_power = float(
            occupancy_power if occupancy_power is not None else self.meta.get("occupancy_power", 0.0)
        )
        self.track_confirmations = int(
            track_confirmations
            if track_confirmations is not None
            else self.meta.get("track_support", 2)
        )
        self.tbd_enabled = bool(
            tbd_enabled if tbd_enabled is not None else self.meta.get("tbd_enabled", False)
        )
        self.tbd_config: Dict[str, object] = dict(self.meta.get("tbd_config", {}))
        if tbd_vel_lead is not None:
            self.tbd_config["vel_lead"] = float(tbd_vel_lead)
        self.use_affine = bool(self.meta.get("use_affine", use_affine))
        self.lags = tuple(int(k) for k in self.meta.get("lags", ALIGNED_LAGS))

        # Optional multi-cue YOLO11s-P2 affine branches (loaded when configured in metadata)
        self.yolo_aff = None
        self.yolo_sig = None
        self.yolo_imgsz = int(self.meta.get("yolo_imgsz", 800))
        self.yolo_tta = bool(self.meta.get("yolo_tta", True))
        self.wbf_weights = [float(x) for x in self.meta.get("wbf_weights", [1.0, 0.80, 0.65])]
        y_aff_rel = self.meta.get("yolo_affine_weights")
        y_sig_rel = self.meta.get("yolo_signed_weights")
        if y_aff_rel or y_sig_rel:
            cfg_dir = Path(tempfile.gettempdir()) / "videosar-ultralytics"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))
            from ultralytics import YOLO

            if y_aff_rel and (self.checkpoint_path.parent / str(y_aff_rel)).is_file():
                self.yolo_aff = YOLO(str(self.checkpoint_path.parent / str(y_aff_rel)))
            if y_sig_rel and (self.checkpoint_path.parent / str(y_sig_rel)).is_file():
                self.yolo_sig = YOLO(str(self.checkpoint_path.parent / str(y_sig_rel)))

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        arr = np.asarray(frames)
        if arr.ndim != 3:
            raise ValueError(f"Expected (T, H, W) sequence, got {arr.shape}")
        aligner = CausalAffineStack(lags=self.lags, use_affine=self.use_affine, device=self.device)
        tbd_tracker = None
        tracker = None
        if self.tbd_enabled:
            cand_min = float(self.tbd_config.get("cand_min", 0.02))
            tbd_tracker = CausalAffineTBDTracker(
                cand_min=cand_min,
                out_thresh=float(self.tbd_config.get("out_thresh", self.high_thresh)),
                init_gate_px=float(self.tbd_config.get("init_gate_px", 15.0)),
                track_gate_px=float(self.tbd_config.get("track_gate_px", 8.5)),
                max_age=int(self.tbd_config.get("max_age", 4)),
                min_disp_gnd=float(self.tbd_config.get("min_disp_gnd", 2.5)),
                min_speed_gnd=float(self.tbd_config.get("min_speed_gnd", 0.6)),
                box_smooth=float(self.tbd_config.get("box_smooth", 0.55)),
                vel_lead=float(self.tbd_config.get("vel_lead", 0.0)),
                coast_frames=int(self.tbd_config.get("coast_frames", 1)),
                tbd_probe=bool(self.tbd_config.get("tbd_probe", True)),
                unconf_mult=float(self.tbd_config.get("unconf_mult", 0.60)),
                static_mult=float(self.tbd_config.get("static_mult", 0.25)),
                boost_coeff=float(self.tbd_config.get("boost_coeff", 0.05)),
                post_nms_iou=float(self.tbd_config.get("post_nms_iou", 0.40)),
            )
            center_decode_min = float(self.tbd_config.get("center_decode_thresh", cand_min))
        else:
            tracker = (
                TrackFilter(
                    self.high_thresh,
                    self.low_thresh,
                    match_iou=0.20,
                    max_age=6,
                    confirmations=self.track_confirmations,
                )
                if self.track_confirmations >= 1 and self.low_thresh < self.high_thresh
                else None
            )
            center_decode_min = self.low_thresh if tracker is not None else self.high_thresh

        t_len, h, w = arr.shape
        use_fusion = self.yolo_aff is not None or self.yolo_sig is not None
        if use_fusion and not self.tbd_enabled:
            center_decode_min = 0.08
        dev_str = "0" if self.device.type == "cuda" else "cpu"
        results: List[List[BoxDetection]] = []
        for t in range(t_len):
            stack_t = aligner.push_tensor(arr[t])
            tensor = stack_t.unsqueeze(0)
            bc, sc, fused_map = predict_center_map_and_boxes(
                self.model,
                tensor,
                h,
                w,
                contrast_gain=self.contrast_gain,
                score_thresh=center_decode_min,
                nms_iou=self.nms_iou,
                occupancy_power=self.occupancy_power,
            )
            rgb_u, rgb_s, shadow_maps = affine_stack_to_rgb_pair_torch(
                stack_t,
                need_unsigned=(use_fusion and self.yolo_aff is not None),
                need_signed=(use_fusion and self.yolo_sig is not None),
                return_shadow_maps=(tbd_tracker is not None),
            )
            if use_fusion:
                srcs: List[Tuple[np.ndarray, np.ndarray]] = []
                wts: List[float] = []
                if self.yolo_aff is not None and rgb_u is not None:
                    srcs.append(
                        _yolo_tta_predict(
                            self.yolo_aff,
                            rgb_u,
                            self.yolo_imgsz,
                            dev_str,
                            use_tta=self.yolo_tta,
                        )
                    )
                    wts.append(self.wbf_weights[0])
                if self.yolo_sig is not None and rgb_s is not None:
                    srcs.append(
                        _yolo_tta_predict(
                            self.yolo_sig,
                            rgb_s,
                            self.yolo_imgsz,
                            dev_str,
                            use_tta=self.yolo_tta,
                        )
                    )
                    wts.append(self.wbf_weights[1])
                srcs.append((bc, sc))
                wts.append(self.wbf_weights[2])
                boxes, scores = _wbf_single_frame(srcs, wts, iou_thr=0.32, nms_iou=self.nms_iou)
            else:
                boxes, scores = bc, sc

            if tbd_tracker is not None:
                boxes, scores, track_ids = tbd_tracker.update(
                    aligner.last_step_matrix,
                    boxes,
                    scores,
                    h,
                    w,
                    shadow_maps=shadow_maps,
                    center_map=fused_map,
                    model=self.model,
                )
            elif tracker is not None:
                boxes, scores, track_ids = tracker.update(t, boxes, scores)
            else:
                keep = scores >= self.high_thresh
                boxes, scores = boxes[keep], scores[keep]
                track_ids = np.full(len(boxes), -1, dtype=int)

            frame_id = t + 1
            dets: List[BoxDetection] = []
            for box, sc, tid in zip(boxes, scores, track_ids, strict=True):
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                dets.append(
                    BoxDetection(
                        frame_id=frame_id,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        score=float(sc),
                        class_id=0,
                        track_id=int(tid) if tid is not None else -1,
                        cx=0.5 * (x1 + x2),
                        cy=0.5 * (y1 + y2),
                    )
                )
            results.append(dets)
        return results
