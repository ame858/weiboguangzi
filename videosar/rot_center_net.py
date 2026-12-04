"""Rotation-equivariant single-stage causal spatiotemporal center detector (P1).

Replaces the 6-pass multi-model ensemble (RadarCenterNet + 2x YOLO11s-P2 TTA)
with a single lightweight GPU-native network designed for circular Video-SAR:
1. ``IsotropicRadarFrontend``: 12 strictly rotation-invariant physical contrast
   and multi-lag temporal channels computed on GPU from ``CausalAffineStack``.
2. ``C4LiftConv2d`` / ``C4GroupConv2d`` / ``C4GroupNormSiLU``: mathematically
   exact 90-degree C4 group-equivariant convolutions in pure PyTorch (zero extra
   dependencies, ONNX-compatible), paired with continuous SO(2) training.
3. ``CausalEgoConvGRU``: ego-motion-compensated feature-space ConvGRU warping
   hidden state ``H_{t-1}`` onto frame ``t`` via scaled affine ``grid_sample``,
   suppressing persistent static clutter while integrating moving-shadow energy.
4. Center-NWD detection head with Quality-Aware Focal + Normalized Wasserstein
   Distance (NWD) loss for small (6-16 px) low-contrast Video-SAR shadows.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms

from videosar.center_causal import (
    ALIGNED_LAGS,
    CausalAffineStack,
    CausalAffineTBDTracker,
    fuse_center_maps,
    local_gain_view,
    nwd_similarity,
    peak_ranking_loss,
)
from videosar.gpu_ops import (
    affine_stack_to_rgb_pair_torch,
    box_filter_replicate_2d_torch,
    build_base_pixel_grid,
    resolve_torch_device,
    uniform_filter_2d_torch,
    warp_affine_batch_torch,
)
from videosar.metrics import BoxDetection

ROT_OUT_STRIDE = 2


def _rot90_2d(x: torch.Tensor, k: int) -> torch.Tensor:
    """ONNX-compatible exact equivalent of ``torch.rot90(x, k=k, dims=(-2, -1))``."""
    k = int(k) % 4
    if k == 0:
        return x
    if k == 1:
        return x.transpose(-2, -1).flip(-2)
    if k == 2:
        return x.flip((-2, -1))
    return x.transpose(-2, -1).flip(-1)


def _roll_ori(x: torch.Tensor, shift: int) -> torch.Tensor:
    """ONNX-compatible exact equivalent of ``torch.roll(x, shifts=shift, dims=1)`` for 4-ori dim."""
    s = int(shift) % 4
    if s == 0:
        return x
    return torch.cat((x[:, -s:], x[:, :-s]), dim=1)


class C4LiftConv2d(nn.Module):
    """Lift a scalar ``(B, C_in, H, W)`` feature map to a C4-equivariant ``(B, 4*C_out, H, W)`` map.

    Output channel layout is ``(ori, c_out)`` flattened as ``ori * C_out + c_out``
    for ``ori in {0, 1, 2, 3}`` corresponding to ``0, 90, 180, 270`` degrees CCW.
    """

    def __init__(self, c_in: int, c_out: int, kernel_size: int = 3, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.stride = int(stride)
        self.padding = int(padding)
        self.weight = nn.Parameter(torch.empty(self.c_out, self.c_in, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Rotate canonical filter by 0, 90, 180, 270 deg CCW (ONNX-native ops)
        w_stack = torch.cat([_rot90_2d(self.weight, r) for r in range(4)], dim=0)  # (4 * c_out, c_in, k, k)
        return F.conv2d(x, w_stack, bias=None, stride=self.stride, padding=self.padding)


class C4GroupConv2d(nn.Module):
    """Exact C4 group-equivariant convolution mapping ``(B, 4*C_in, H, W) -> (B, 4*C_out, H, W)``."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int = 3, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        # Canonical kernel for output orientation r_out = 0: (c_out, 4, c_in, k, k)
        self.weight = nn.Parameter(torch.empty(self.c_out, 4, self.c_in, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight.view(self.c_out, 4 * self.c_in, kernel_size, kernel_size), mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # For output orientation r, rotate spatial filter by r*90 deg CCW and roll input ori axis by +r
        blocks: List[torch.Tensor] = []
        for r in range(4):
            w_r = _roll_ori(self.weight, r)
            if r > 0 and self.kernel_size > 1:
                w_r = _rot90_2d(w_r, r)
            blocks.append(w_r.reshape(self.c_out, 4 * self.c_in, self.kernel_size, self.kernel_size))
        w_full = torch.cat(blocks, dim=0)  # (4*c_out, 4*c_in, k, k)
        return F.conv2d(x, w_full, bias=None, stride=self.stride, padding=self.padding)


class C4GroupNormSiLU(nn.Module):
    """Strictly orientation-equivariant GroupNorm + SiLU shared across all 4 C4 orientations."""

    def __init__(self, c_per_ori: int, act: bool = True) -> None:
        super().__init__()
        self.c_per_ori = int(c_per_ori)
        groups = 8 if c_per_ori % 8 == 0 else (4 if c_per_ori % 4 == 0 else 1)
        self.norm = nn.GroupNorm(groups, c_per_ori)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        y = x.view(b * 4, self.c_per_ori, h, w)
        y = self.act(self.norm(y))
        return y.view(b, 4 * self.c_per_ori, h, w)


class C4ResBlock(nn.Module):
    """Residual block built from two C4 group-equivariant 3x3 convolutions."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv1 = C4GroupConv2d(c_in, c_out, kernel_size=3, stride=1, padding=1)
        self.gn1 = C4GroupNormSiLU(c_out, act=True)
        self.conv2 = C4GroupConv2d(c_out, c_out, kernel_size=3, stride=1, padding=1)
        self.gn2 = C4GroupNormSiLU(c_out, act=False)
        self.skip = (
            nn.Identity()
            if c_in == c_out
            else nn.Sequential(C4GroupConv2d(c_in, c_out, kernel_size=1, stride=1, padding=0), C4GroupNormSiLU(c_out, act=False))
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gn1(self.conv1(x))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class IsotropicRadarFrontend(nn.Module):
    """Rotation-invariant 12-channel physical contrast front-end on ``(B, 7, H, W)`` stacks."""

    out_channels: int = 12

    def forward(self, stack: torch.Tensor) -> torch.Tensor:
        # stack: (B, 7, H, W) = [I_t, A_1, A_3, A_6, A_12, A_24, A_30] in [0, 1]
        cur = stack[:, 0:1]
        # Local spatial z-contrast (25x25 replicate box)
        mu25 = box_filter_replicate_2d_torch(cur, 25)
        sq25 = box_filter_replicate_2d_torch(cur * cur, 25)
        std25 = torch.sqrt(torch.clamp(sq25 - mu25 * mu25, min=0.012 ** 2))
        local_z = torch.clamp((mu25 - cur) / std25, -4.0, 6.0) * 0.25

        # Multi-scale isotropic ring shadow deficits
        c3 = uniform_filter_2d_torch(cur, 3)
        s9 = uniform_filter_2d_torch(cur, 9)
        ring_3_9 = torch.clamp((81.0 * s9 - 9.0 * c3) / 72.0 - c3, -0.5, 1.0) * 3.0

        c5 = uniform_filter_2d_torch(cur, 5)
        s15 = uniform_filter_2d_torch(cur, 15)
        ring_5_15 = torch.clamp((225.0 * s15 - 25.0 * c5) / 200.0 - c5, -0.5, 1.0) * 3.0

        # Signed short-lag motion cues (A_k - cur > 0 where moving shadow arrived)
        d1 = torch.clamp((stack[:, 1:2] - cur) * 4.0, -2.0, 2.0)
        d3 = torch.clamp((stack[:, 2:3] - cur) * 4.0, -2.0, 2.0)
        d6 = torch.clamp((stack[:, 3:4] - cur) * 4.0, -2.0, 2.0)

        fast_lags = stack[:, 1:4]
        fast_sorted = torch.sort(fast_lags, dim=1).values
        fast_med = fast_sorted[:, 1:2]
        fast_max = fast_sorted[:, 2:3]
        fast_signed = torch.clamp((fast_med - cur) * 4.0, -2.0, 2.0)
        fast_dark = torch.clamp((fast_max - cur) * 5.0, 0.0, 2.5)

        long_lags = stack[:, 3:]
        long_sorted = torch.sort(long_lags, dim=1).values
        if long_sorted.shape[1] >= 4:
            # Exact linear interpolation quantile(0.75) for 4 elements: idx=2.25 -> 0.75*v[2] + 0.25*v[3]
            long_q75 = 0.75 * long_sorted[:, 2:3] + 0.25 * long_sorted[:, 3:4]
        else:
            long_q75 = long_sorted[:, -1:]
        long_signed = torch.clamp((long_q75 - cur) * 4.0, -2.0, 2.0)
        long_dark = torch.clamp((long_q75 - cur) * 5.0, 0.0, 2.5)

        # Temporal clutter volatility across aligned long-lag backgrounds
        bg_std = torch.clamp(torch.std(long_lags, dim=1, unbiased=False, keepdim=True) * 6.0, 0.0, 2.0)

        return torch.cat(
            (
                cur,
                local_z,
                ring_3_9,
                ring_5_15,
                d1,
                d3,
                d6,
                fast_signed,
                fast_dark,
                long_signed,
                long_dark,
                bg_std,
            ),
            dim=1,
        )


class CausalEgoConvGRU(nn.Module):
    """C4-equivariant ConvGRU cell with ego-motion affine state warping."""

    def __init__(self, c_per_ori: int) -> None:
        super().__init__()
        self.c_per_ori = int(c_per_ori)
        self.z_conv = C4GroupConv2d(2 * c_per_ori, c_per_ori, kernel_size=3, stride=1, padding=1)
        self.r_conv = C4GroupConv2d(2 * c_per_ori, c_per_ori, kernel_size=3, stride=1, padding=1)
        self.n_conv = C4GroupConv2d(2 * c_per_ori, c_per_ori, kernel_size=3, stride=1, padding=1)
        self.n_gn = C4GroupNormSiLU(c_per_ori, act=False)

    @staticmethod
    def _cat_c4(a: torch.Tensor, b: torch.Tensor, c_per_ori: int) -> torch.Tensor:
        """Interleave two ``(B, 4*C, H, W)`` C4 tensors so orientation layout stays ``(4, 2*C)``."""
        bsz, _, h, w = a.shape
        a4 = a.view(bsz, 4, c_per_ori, h, w)
        b4 = b.view(bsz, 4, c_per_ori, h, w)
        return torch.cat((a4, b4), dim=2).reshape(bsz, 8 * c_per_ori, h, w)

    def forward(
        self,
        feat: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        step_matrices_b23: Optional[np.ndarray | torch.Tensor] = None,
        base_grid_hw3: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if prev_state is None:
            warped_prev = torch.zeros_like(feat)
        elif step_matrices_b23 is None:
            warped_prev = prev_state
        else:
            warped_prev = warp_affine_batch_torch(
                prev_state,
                step_matrices_b23,
                base_grid_hw3=base_grid_hw3,
            )

        xh = self._cat_c4(feat, warped_prev, self.c_per_ori)
        z = torch.sigmoid(self.z_conv(xh))
        r = torch.sigmoid(self.r_conv(xh))
        xrh = self._cat_c4(feat, r * warped_prev, self.c_per_ori)
        n = torch.tanh(self.n_gn(self.n_conv(xrh)))
        return (1.0 - z) * warped_prev + z * n


def _scale_affine_matrix(mat_3x3: np.ndarray, stride: int) -> np.ndarray:
    """Convert pixel-space affine matrix ``(3, 3)`` or ``(2, 3)`` to ``stride`` grid."""
    m = np.asarray(mat_3x3, dtype=np.float64)[:2, :].copy()
    m[:, 2] /= float(stride)
    return m.astype(np.float32)


class C4DualPool2d(nn.Module):
    """Exact C4-equivariant 2x downsampling combining AvgPool + MaxPool per orientation.

    Preserves both smooth low-contrast shadow basins (AvgPool) and sharp 1-2 px
    small-target peaks (MaxPool) without sacrificing mathematical C4 equivariance.
    """

    def __init__(self, c_per_ori: int) -> None:
        super().__init__()
        self.c_per_ori = int(c_per_ori)
        self.fuse = C4GroupConv2d(2 * self.c_per_ori, self.c_per_ori, kernel_size=1, stride=1, padding=0)
        self.gn = C4GroupNormSiLU(self.c_per_ori, act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = F.avg_pool2d(x, kernel_size=2, stride=2)
        m = F.max_pool2d(x, kernel_size=2, stride=2)
        b, _, h, w = a.shape
        cat4 = torch.cat(
            (a.view(b, 4, self.c_per_ori, h, w), m.view(b, 4, self.c_per_ori, h, w)),
            dim=2,
        ).reshape(b, 8 * self.c_per_ori, h, w)
        return self.gn(self.fuse(cat4))


class RotCausalCenterNet(nn.Module):
    """Single-stage C4-equivariant causal spatiotemporal center detector (``out_stride=2``).

    Outputs ``(B, 6, H/2, W/2)``:
      - ``ch 0``: rotation-invariant center heatmap logit
      - ``ch 1:3``: subpixel center offset ``(dx, dy)`` in grid units
      - ``ch 3:5``: log box width & height ``(log w, log h)`` in pixels
      - ``ch 5``: rotation-invariant shadow occupancy logit
    """

    def __init__(
        self,
        base_ori_ch: int = 24,
        use_gru: bool = True,
        use_dual_pool: bool = True,
        out_stride: int = ROT_OUT_STRIDE,
    ) -> None:
        super().__init__()
        if out_stride != 2:
            raise ValueError("RotCausalCenterNet currently requires out_stride=2.")
        self.base_ori_ch = int(base_ori_ch)
        self.use_gru = bool(use_gru)
        self.use_dual_pool = bool(use_dual_pool)
        self.out_stride = int(out_stride)

        c1 = self.base_ori_ch          # 24 per ori -> 96 ch at s2
        c2 = int(round(c1 * 1.5))      # 36 per ori -> 144 ch at s4
        c3 = c1 * 2                    # 48 per ori -> 192 ch at s8

        self.frontend = IsotropicRadarFrontend()

        # Exact C4-equivariant full-res lift + peak-preserving dual s2 downsampling
        self.stem_lift = C4LiftConv2d(self.frontend.out_channels, c1, kernel_size=3, stride=1, padding=1)
        self.stem_gn = C4GroupNormSiLU(c1, act=True)
        if self.use_dual_pool:
            self.down1: nn.Module = C4DualPool2d(c1)
            self.down2: nn.Module = C4DualPool2d(c1)
            self.down3: nn.Module = C4DualPool2d(c2)
        else:
            self.down1 = nn.AvgPool2d(kernel_size=2, stride=2)
            self.down2 = nn.AvgPool2d(kernel_size=2, stride=2)
            self.down3 = nn.AvgPool2d(kernel_size=2, stride=2)

        # Multi-scale C4 encoder
        self.enc1 = C4ResBlock(c1, c1)
        self.enc2 = C4ResBlock(c1, c2)
        self.enc3 = C4ResBlock(c2, c3)

        # Top-down C4 FPN decoder back to s2
        self.lat2 = C4GroupConv2d(c2, c1, kernel_size=1, stride=1, padding=0)
        self.lat3 = C4GroupConv2d(c3, c1, kernel_size=1, stride=1, padding=0)
        self.dec2 = C4ResBlock(c1, c1)
        self.dec1 = C4ResBlock(c1, c1)

        # Ego-motion-compensated causal ConvGRU on s2 C4 features
        self.gru = CausalEgoConvGRU(c1) if self.use_gru else None
        self.post_gru = C4ResBlock(c1, c1)

        # Strictly C4-invariant scalar heads (pool max+mean over 4 orientations -> 2*c1)
        self.heat_head = nn.Sequential(
            nn.Conv2d(2 * c1, c1, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, kernel_size=1, bias=True),
        )
        self.occ_head = nn.Sequential(
            nn.Conv2d(2 * c1, c1, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, kernel_size=1, bias=True),
        )
        nn.init.constant_(self.heat_head[-1].bias, -4.0)
        nn.init.constant_(self.occ_head[-1].bias, -3.0)

        # Orientation-aware box regression head (keeps all 4*c1 orientation channels)
        self.box_head = nn.Sequential(
            nn.Conv2d(4 * c1, 2 * c1, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(2 * c1, 4, kernel_size=1, bias=True),
        )
        with torch.no_grad():
            self.box_head[-1].bias.zero_()
            self.box_head[-1].bias[2] = math.log(10.0)
            self.box_head[-1].bias[3] = math.log(12.0)

    def center_offsets(self, raw_offsets: torch.Tensor) -> torch.Tensor:
        """Map raw offset logits to subpixel grid offsets in ``[-0.5, 1.5]``."""
        return 0.5 + torch.tanh(raw_offsets)

    def extract_spatial(self, stack: torch.Tensor) -> torch.Tensor:
        """Run C4-equivariant spatial encoder-decoder returning ``(B, 4*c1, H/2, W/2)``."""
        _, _, h_in, w_in = stack.shape
        pad_h = (8 - (h_in % 8)) % 8
        pad_w = (8 - (w_in % 8)) % 8
        x = F.pad(stack, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else stack

        phys = self.frontend(x)
        s1 = self.stem_gn(self.stem_lift(phys))
        f1 = self.enc1(self.down1(s1))           # s2
        f2 = self.enc2(self.down2(f1))           # s4
        f3 = self.enc3(self.down3(f2))           # s8

        p3 = self.lat3(f3)
        p2 = self.dec2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.dec1(f1 + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False))

        th = (h_in + 1) // 2
        tw = (w_in + 1) // 2
        return p1[..., :th, :tw]

    def decode_heads(self, feat_c4: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat_c4.shape
        f4 = feat_c4.view(b, 4, self.base_ori_ch, h, w)
        inv_feat = torch.cat((f4.max(dim=1).values, f4.mean(dim=1)), dim=1)  # (B, 2*c1, H/2, W/2)
        heat = self.heat_head(inv_feat)
        occ = self.occ_head(inv_feat)
        box = self.box_head(feat_c4)
        return torch.cat((heat, box, occ), dim=1)

    def forward_step(
        self,
        stack: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        step_matrices_b23: Optional[np.ndarray | torch.Tensor] = None,
        base_grid_hw3: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single causal timestep forward returning ``(pred_map, next_state)``."""
        spatial = self.extract_spatial(stack)
        if self.gru is not None:
            state = self.gru(
                spatial,
                prev_state=prev_state,
                step_matrices_b23=step_matrices_b23,
                base_grid_hw3=base_grid_hw3,
            )
            fused = self.post_gru(state)
        else:
            state = spatial
            fused = self.post_gru(spatial)
        return self.decode_heads(fused), state

    def forward(self, stack: torch.Tensor) -> torch.Tensor:
        """Stateless single-frame forward (for parity/smoke checks)."""
        out, _ = self.forward_step(stack, prev_state=None, step_matrices_b23=None)
        return out


def rot_center_nwd_loss(
    model: RotCausalCenterNet,
    output: torch.Tensor,
    boxes_batch: Sequence[np.ndarray],
    img_h: int,
    img_w: int,
    *,
    nwd_scale: float = 6.0,
    rank_peaks: bool = True,
) -> torch.Tensor:
    """Quality-Aware Focal (NWD-weighted) + NWD + GIoU + Subpixel Offset + Occupancy loss."""
    bsz, _, gh, gw = output.shape
    stride = float(model.out_stride)
    dev = output.device

    heat_np = np.zeros((bsz, gh, gw), dtype=np.float32)
    occ_np = np.zeros((bsz, gh, gw), dtype=np.float32)
    addr_list: List[Tuple[int, int, int]] = []
    val_list: List[Tuple[float, float, float, float]] = []

    yy_grid, xx_grid = np.mgrid[0:gh, 0:gw]
    for b_idx, boxes in enumerate(boxes_batch):
        if boxes is None or len(boxes) == 0:
            continue
        for box in boxes:
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw = max(1.5, x1 - x0)
            bh = max(1.5, y1 - y0)
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            gx = cx / stride
            gy = cy / stride
            ix = int(np.clip(np.floor(gx), 0, gw - 1))
            iy = int(np.clip(np.floor(gy), 0, gh - 1))

            # Elliptical Gaussian center target scaled to box dimensions
            sig_x = max(0.85, (bw / stride) * 0.30)
            sig_y = max(0.85, (bh / stride) * 0.30)
            rx = int(math.ceil(3.0 * sig_x))
            ry = int(math.ceil(3.0 * sig_y))
            x_lo, x_hi = max(0, ix - rx), min(gw, ix + rx + 1)
            y_lo, y_hi = max(0, iy - ry), min(gh, iy + ry + 1)
            g_patch = np.exp(
                -0.5
                * (
                    ((xx_grid[y_lo:y_hi, x_lo:x_hi] - ix) / sig_x) ** 2
                    + ((yy_grid[y_lo:y_hi, x_lo:x_hi] - iy) / sig_y) ** 2
                )
            )
            heat_np[b_idx, y_lo:y_hi, x_lo:x_hi] = np.maximum(heat_np[b_idx, y_lo:y_hi, x_lo:x_hi], g_patch)

            ox0 = max(0, int(math.floor(x0 / stride)))
            oy0 = max(0, int(math.floor(y0 / stride)))
            ox1 = min(gw, int(math.ceil(x1 / stride)))
            oy1 = min(gh, int(math.ceil(y1 / stride)))
            if ox1 > ox0 and oy1 > oy0:
                occ_np[b_idx, oy0:oy1, ox0:ox1] = 1.0

            addr_list.append((b_idx, iy, ix))
            val_list.append((gx - ix, gy - iy, math.log(bw), math.log(bh)))

    heat = torch.from_numpy(heat_np).to(dev)
    occ = torch.from_numpy(occ_np).to(dev)
    prob = output[:, 0].sigmoid().clamp(1e-6, 1.0 - 1e-6)
    centers = heat >= 0.999

    occ_loss = F.binary_cross_entropy_with_logits(output[:, 5], occ)

    overlap_q = None
    if not addr_list:
        geom_loss = output.sum() * 0.0
    else:
        addr_t = torch.tensor(addr_list, device=dev, dtype=torch.long)
        bi, yy, xx = addr_t[:, 0], addr_t[:, 1], addr_t[:, 2]
        vals = torch.tensor(val_list, device=dev, dtype=output.dtype)
        reg = output[bi, 1:5, yy, xx]
        p_off = model.center_offsets(reg[:, :2])
        off_loss = F.smooth_l1_loss(p_off, vals[:, :2], beta=0.25)
        sz_loss = F.smooth_l1_loss(reg[:, 2:].clamp(-1.0, 4.6), vals[:, 2:], beta=0.25)

        grid_xy = torch.stack((xx, yy), dim=1).to(output.dtype)
        p_ctr = stride * (grid_xy + p_off)
        t_ctr = stride * (grid_xy + vals[:, :2])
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

        # NWD-prioritized quality score avoids collapsing on 1-2 px small-box jitter
        overlap_q = 0.35 * iou + 0.65 * nwd
        geom_loss = 3.0 * off_loss + 1.5 * sz_loss + 1.5 * giou_loss + 2.5 * nwd_loss

    # Gaussian Focal + NWD Quality modulation
    pos = -(1.0 - prob).square() * F.logsigmoid(output[:, 0])
    neg = -(1.0 - heat).pow(4) * prob.square() * F.logsigmoid(-output[:, 0])
    cls_focal = torch.where(centers, pos, neg).sum() / centers.sum().clamp_min(1)

    q_loss = output.sum() * 0.0
    if overlap_q is not None and addr_list:
        flat_q = prob.new_zeros((prob.numel(),))
        loc = (bi * gh + yy) * gw + xx
        flat_q.scatter_reduce_(0, loc, overlap_q.detach().to(flat_q.dtype), reduce="amax")
        q_map = flat_q.view_as(prob)
        bce_q = F.binary_cross_entropy_with_logits(output[:, 0], q_map, reduction="none")
        q_loss = (bce_q * (prob - q_map).square()).sum() / centers.sum().clamp_min(1)

    cls_loss = 0.5 * cls_focal + 0.5 * q_loss
    if rank_peaks:
        cls_loss = cls_loss + 1.0 * peak_ranking_loss(output[:, 0], heat)

    return cls_loss + geom_loss + 0.25 * occ_loss


def decode_rot_center_map(
    model: RotCausalCenterNet,
    output: torch.Tensor,
    height: int,
    width: int,
    *,
    score_thresh: float = 0.05,
    nms_iou: float = 0.35,
    occupancy_power: float = 0.0,
    max_candidates: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode ``(6, H/2, W/2)`` center map into ``(N, 4)`` xyxy boxes and scores."""
    stride = float(model.out_stride)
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


def save_rot_center_checkpoint(
    model: RotCausalCenterNet,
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
    payload["architecture"] = "rot_center_causal"
    payload["base_ori_ch"] = model.base_ori_ch
    payload["use_gru"] = model.use_gru
    payload["use_dual_pool"] = model.use_dual_pool
    payload["out_stride"] = model.out_stride
    mp.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_rot_center_checkpoint(
    meta_or_weights_path: str | Path,
    device: str | torch.device = "auto",
) -> Tuple[RotCausalCenterNet, Dict[str, object]]:
    p = Path(meta_or_weights_path)
    meta: Dict[str, object] = {}
    if p.suffix.lower() == ".json":
        meta = json.loads(p.read_text(encoding="utf-8"))
        wp = p.with_name(str(meta.get("weights", "rot_center_causal.pt")))
    else:
        wp = p
        cand = p.with_suffix(".json")
        if cand.is_file():
            meta = json.loads(cand.read_text(encoding="utf-8"))

    dev = resolve_torch_device(device)
    model = RotCausalCenterNet(
        base_ori_ch=int(meta.get("base_ori_ch", 16)),
        use_gru=bool(meta.get("use_gru", True)),
        use_dual_pool=bool(meta.get("use_dual_pool", False)),
        out_stride=int(meta.get("out_stride", ROT_OUT_STRIDE)),
    )
    state = torch.load(wp, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(dev).eval()
    return model, meta


class RotCenterCausalDetector:
    """Strictly causal single-stage C4-equivariant spatiotemporal detector."""

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p1_rot_center/weights/rot_center_causal.json",
        *,
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: Optional[bool] = None,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.name = "rot_center_causal"
        p = Path(checkpoint_path)
        if not p.exists():
            repo_cand = Path(__file__).resolve().parents[1] / checkpoint_path
            if repo_cand.exists():
                p = repo_cand
        self.checkpoint_path = p
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"RotCenterCausalDetector checkpoint not found: {self.checkpoint_path}. "
                "Train with scripts/train_rot_center.py first."
            )
        self.model, self.meta = load_rot_center_checkpoint(self.checkpoint_path, device=device)
        self.device = next(self.model.parameters()).device
        self.threshold = float(threshold if threshold is not None else self.meta.get("threshold", 0.15))
        self.nms_iou = float(nms_iou if nms_iou is not None else self.meta.get("nms_iou", 0.35))
        self.contrast_gain = float(self.meta.get("contrast_gain", 0.0))
        self.occupancy_power = float(
            occupancy_power if occupancy_power is not None else self.meta.get("occupancy_power", 0.0)
        )
        self.use_affine = bool(self.meta.get("use_affine", use_affine))
        self.lags = tuple(int(k) for k in self.meta.get("lags", ALIGNED_LAGS))
        self.tbd_enabled = bool(tbd_enabled if tbd_enabled is not None else self.meta.get("tbd_enabled", False))
        self.tbd_config: Dict[str, object] = dict(self.meta.get("tbd_config", {}))
        if tbd_vel_lead is not None:
            self.tbd_config["vel_lead"] = float(tbd_vel_lead)

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        arr = np.asarray(frames)
        if arr.ndim != 3:
            raise ValueError(f"Expected (T, H, W) sequence, got {arr.shape}")
        t_len, h, w = arr.shape
        aligner = CausalAffineStack(lags=self.lags, use_affine=self.use_affine, device=self.device)
        tbd_tracker = None
        if self.tbd_enabled:
            cand_min = float(self.tbd_config.get("cand_min", 0.03))
            tbd_tracker = CausalAffineTBDTracker(
                cand_min=cand_min,
                out_thresh=float(self.tbd_config.get("out_thresh", self.threshold)),
                init_gate_px=float(self.tbd_config.get("init_gate_px", 15.0)),
                track_gate_px=float(self.tbd_config.get("track_gate_px", 8.5)),
                max_age=int(self.tbd_config.get("max_age", 4)),
                min_disp_gnd=float(self.tbd_config.get("min_disp_gnd", 2.5)),
                min_speed_gnd=float(self.tbd_config.get("min_speed_gnd", 0.6)),
                box_smooth=float(self.tbd_config.get("box_smooth", 0.50)),
                vel_lead=float(self.tbd_config.get("vel_lead", 0.0)),
                coast_frames=int(self.tbd_config.get("coast_frames", 1)),
                tbd_probe=bool(self.tbd_config.get("tbd_probe", True)),
                unconf_mult=float(self.tbd_config.get("unconf_mult", 0.60)),
                static_mult=float(self.tbd_config.get("static_mult", 0.25)),
                boost_coeff=float(self.tbd_config.get("boost_coeff", 0.05)),
                post_nms_iou=float(self.tbd_config.get("post_nms_iou", 0.40)),
            )
            decode_min = float(self.tbd_config.get("center_decode_thresh", cand_min))
        else:
            decode_min = self.threshold

        use_amp = self.device.type == "cuda"
        gh, gw = (h + 1) // self.model.out_stride, (w + 1) // self.model.out_stride
        s2_grid = build_base_pixel_grid(gh, gw, self.device, dtype=torch.float32)

        state: Optional[torch.Tensor] = None
        state_g: Optional[torch.Tensor] = None
        has_gain = bool(self.contrast_gain and self.contrast_gain > 0.0 and abs(self.contrast_gain - 1.0) > 1e-3)
        results: List[List[BoxDetection]] = []
        with torch.inference_mode():
            for t in range(t_len):
                stack_t = aligner.push_tensor(arr[t])  # (7, H, W)
                step_m = _scale_affine_matrix(aligner.last_step_matrix, self.model.out_stride)[None]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    if has_gain:
                        s_in = stack_t.unsqueeze(0)
                        b_in = torch.cat((s_in, local_gain_view(s_in, self.contrast_gain)), dim=0)
                        prev_b = torch.cat((state, state_g), dim=0) if (state is not None and state_g is not None) else None
                        step_b = np.concatenate((step_m, step_m), axis=0) if prev_b is not None else None
                        pred_b, next_b = self.model.forward_step(
                            b_in,
                            prev_state=prev_b,
                            step_matrices_b23=step_b,
                            base_grid_hw3=s2_grid,
                        )
                        state, state_g = next_b[0:1], next_b[1:2]
                        pred_f = fuse_center_maps([pred_b[0:1].float(), pred_b[1:2].float()])[0]
                    else:
                        pred_map, state = self.model.forward_step(
                            stack_t.unsqueeze(0),
                            prev_state=state,
                            step_matrices_b23=step_m if state is not None else None,
                            base_grid_hw3=s2_grid,
                        )
                        pred_f = pred_map.float()[0]
                boxes, scores = decode_rot_center_map(
                    self.model,
                    pred_f,
                    h,
                    w,
                    score_thresh=decode_min,
                    nms_iou=self.nms_iou,
                    occupancy_power=self.occupancy_power,
                )

                if tbd_tracker is not None:
                    _, _, shadow_maps = affine_stack_to_rgb_pair_torch(
                        stack_t,
                        need_unsigned=False,
                        need_signed=False,
                        return_shadow_maps=True,
                    )
                    boxes, scores, track_ids = tbd_tracker.update(
                        aligner.last_step_matrix,
                        boxes,
                        scores,
                        h,
                        w,
                        shadow_maps=shadow_maps,
                        center_map=pred_f,
                        model=self.model,  # type: ignore[arg-type]
                    )
                else:
                    track_ids = np.full(len(boxes), -1, dtype=int)

                frame_id = t + 1
                results.append(
                    [
                        BoxDetection(
                            frame_id=frame_id,
                            x1=float(b[0]),
                            y1=float(b[1]),
                            x2=float(b[2]),
                            y2=float(b[3]),
                            score=float(sc),
                            class_id=0,
                            track_id=int(tid) if tid is not None else -1,
                            cx=0.5 * float(b[0] + b[2]),
                            cy=0.5 * float(b[1] + b[3]),
                        )
                        for b, sc, tid in zip(boxes, scores, track_ids, strict=True)
                    ]
                )
        return results
