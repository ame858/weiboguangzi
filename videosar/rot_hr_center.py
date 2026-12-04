"""Full-resolution ``stride=1`` C4-equivariant causal center detector (Route C).

Directly targets the ``IoU >= 0.50`` localization cliff on tiny (``7.7 x 14.6 px``)
circular Video-SAR moving shadows by upgrading ``RotCausalCenterNet`` with:
1. ``IsotropicRadarFrontendV2``: 15 strictly rotation-invariant physical channels
   including all 6 individual signed temporal lags ``(1, 3, 6, 12, 24, 30)``.
2. ``C4LineContext``: mathematically exact C4-equivariant directional road/corridor
   streak context at ``s4`` (canonical ``1x15`` kernel rotated per group orientation).
3. Full-resolution ``stride=1`` C4 residual skip fusion: preserves pixel-level
   ``1x`` shadow edges from ``stem_lift`` and fuses them with the ego-motion-
   compensated ``CausalEgoConvGRU`` output, eliminating ``2 px`` grid quantization.
4. Symmetric dense ``3x3`` center-offset supervision (``1.5 * tanh``) with combined
   GIoU + NWD box regression and quality-modulated focal + hard-peak ranking loss.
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
)
from videosar.metrics import BoxDetection
from videosar.rot_center_net import (
    C4DualPool2d,
    C4GroupConv2d,
    C4GroupNormSiLU,
    C4LiftConv2d,
    C4ResBlock,
    CausalEgoConvGRU,
    _rot90_2d,
    _scale_affine_matrix,
)

HR_OUT_STRIDE = 1


class IsotropicRadarFrontendV2(nn.Module):
    """Rotation-invariant 15-channel physical contrast front-end on ``(B, 7, H, W)`` stacks.

    Extends ``IsotropicRadarFrontend`` by exposing all 6 individual signed temporal
    lags ``(1, 3, 6, 12, 24, 30)`` alongside multi-scale isotropic ring deficits,
    local z-contrast, fast/long quantile dark-shadow cues, and background volatility.
    """

    out_channels: int = 15

    def forward(self, stack: torch.Tensor) -> torch.Tensor:
        cur = stack[:, 0:1]
        mu25 = box_filter_replicate_2d_torch(cur, 25)
        sq25 = box_filter_replicate_2d_torch(cur * cur, 25)
        std25 = torch.sqrt(torch.clamp(sq25 - mu25 * mu25, min=0.012 ** 2))
        local_z = torch.clamp((mu25 - cur) / std25, -4.0, 6.0) * 0.25

        c3 = uniform_filter_2d_torch(cur, 3)
        s9 = uniform_filter_2d_torch(cur, 9)
        ring_3_9 = torch.clamp((81.0 * s9 - 9.0 * c3) / 72.0 - c3, -0.5, 1.0) * 3.0

        c5 = uniform_filter_2d_torch(cur, 5)
        s15 = uniform_filter_2d_torch(cur, 15)
        ring_5_15 = torch.clamp((225.0 * s15 - 25.0 * c5) / 200.0 - c5, -0.5, 1.0) * 3.0

        # All 6 individual signed temporal lags (A_k - cur > 0 when shadow arrived)
        d1 = torch.clamp((stack[:, 1:2] - cur) * 4.0, -2.0, 2.0)
        d3 = torch.clamp((stack[:, 2:3] - cur) * 4.0, -2.0, 2.0)
        d6 = torch.clamp((stack[:, 3:4] - cur) * 4.0, -2.0, 2.0)
        d12 = torch.clamp((stack[:, 4:5] - cur) * 4.0, -2.0, 2.0)
        d24 = torch.clamp((stack[:, 5:6] - cur) * 4.0, -2.0, 2.0)
        d30 = torch.clamp((stack[:, 6:7] - cur) * 4.0, -2.0, 2.0)

        fast_lags = stack[:, 1:4]
        fast_sorted = torch.sort(fast_lags, dim=1).values
        fast_med = fast_sorted[:, 1:2]
        fast_max = fast_sorted[:, 2:3]
        fast_signed = torch.clamp((fast_med - cur) * 4.0, -2.0, 2.0)
        fast_dark = torch.clamp((fast_max - cur) * 5.0, 0.0, 2.5)

        long_lags = stack[:, 3:]
        long_sorted = torch.sort(long_lags, dim=1).values
        if long_sorted.shape[1] >= 4:
            long_q75 = 0.75 * long_sorted[:, 2:3] + 0.25 * long_sorted[:, 3:4]
        else:
            long_q75 = long_sorted[:, -1:]
        long_signed = torch.clamp((long_q75 - cur) * 4.0, -2.0, 2.0)
        long_dark = torch.clamp((long_q75 - cur) * 5.0, 0.0, 2.5)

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
                d12,
                d24,
                d30,
                fast_signed,
                fast_dark,
                long_signed,
                long_dark,
                bg_std,
            ),
            dim=1,
        )


class C4LineContext(nn.Module):
    """Exact C4-equivariant directional road/corridor streak context at ``s4``.

    Each orientation slice ``r in {0, 1, 2, 3}`` applies the same canonical 1D
    ``(1, K)`` directional kernel rotated by ``r * 90 deg`` CCW (horizontal for
    ``r in {0, 2}``, vertical for ``r in {1, 3}``), preserving mathematical C4
    equivariance while capturing elongated road corridors and shadow lanes.
    """

    def __init__(self, c_per_ori: int, bottleneck: int = 8, length: int = 15) -> None:
        super().__init__()
        self.c_per_ori = int(c_per_ori)
        self.bottleneck = int(bottleneck)
        self.length = int(length)
        self.pad = self.length // 2
        self.reduce = C4GroupConv2d(self.c_per_ori, self.bottleneck, kernel_size=1, stride=1, padding=0)
        # Canonical 1D directional kernel (bottleneck, 1, 1, length)
        self.line_weight = nn.Parameter(torch.full((self.bottleneck, 1, 1, self.length), 1.0 / float(self.length)))
        self.merge = C4GroupConv2d(self.bottleneck, self.c_per_ori, kernel_size=1, stride=1, padding=0)
        nn.init.zeros_(self.merge.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sig = self.reduce(x)  # (B, 4 * bottleneck, H, W)
        loc = F.avg_pool2d(sig, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        b, _, h, w = sig.shape
        s4 = sig.view(b, 4, self.bottleneck, h, w)
        l4 = loc.view(b, 4, self.bottleneck, h, w)
        outs: List[torch.Tensor] = []
        for r in range(4):
            w_r = _rot90_2d(self.line_weight, r)
            pad_hw = (0, self.pad) if (r % 2 == 0) else (self.pad, 0)
            resp = F.conv2d(s4[:, r], w_r, bias=None, stride=1, padding=pad_hw, groups=self.bottleneck)
            outs.append(resp - l4[:, r])
        lines = torch.stack(outs, dim=1).reshape(b, 4 * self.bottleneck, h, w)
        return x + self.merge(lines)


class C4EquivariantBoxHead(nn.Module):
    """Exact C4-equivariant box regression head (auto-swaps ``w <-> h`` & rotates ``(dx, dy)``).

    Applies a shared canonical predictor per orientation ``r in {0, 1, 2, 3}`` and
    aggregates predictions via learned orientation attention weighted by the exact
    C4 group action:
      - ``r=0`` (0 deg):   ``(dx,  dy)``, ``(log_a, log_b)``
      - ``r=1`` (90 CCW):  ``(dy, -dx)``, ``(log_b, log_a)``
      - ``r=2`` (180 deg): ``(-dx, -dy)``, ``(log_a, log_b)``
      - ``r=3`` (270 CCW): ``(-dy, dx)``, ``(log_b, log_a)``
    Eliminates the square-box averaging collapse on elongated shadows under D4/SO(2).
    """

    def __init__(self, c_per_ori: int) -> None:
        super().__init__()
        self.c_per_ori = int(c_per_ori)
        self.gconv = C4GroupConv2d(self.c_per_ori, self.c_per_ori, kernel_size=3, stride=1, padding=1)
        self.gn = C4GroupNormSiLU(self.c_per_ori, act=True)
        # Shared canonical 1x1 predictor applied identically to each orientation slice
        self.ori_pred = nn.Conv2d(self.c_per_ori, 5, kernel_size=1, bias=True)
        with torch.no_grad():
            self.ori_pred.bias.zero_()
            self.ori_pred.bias[3] = math.log(8.0)   # canonical narrow width
            self.ori_pred.bias[4] = math.log(16.0)  # canonical elongated height

    def forward(self, feat_c4: torch.Tensor) -> torch.Tensor:
        h = self.gn(self.gconv(feat_c4))
        b, _, gh, gw = h.shape
        h4 = h.view(b, 4, self.c_per_ori, gh, gw)
        raw = self.ori_pred(h4.reshape(b * 4, self.c_per_ori, gh, gw)).view(b, 4, 5, gh, gw)

        ori_w = torch.softmax(raw[:, :, 0], dim=1)  # (B, 4, gh, gw)
        dx_l = raw[:, :, 1]
        dy_l = raw[:, :, 2]
        la_l = raw[:, :, 3]
        lb_l = raw[:, :, 4]

        # Apply exact C4 action to map each orientation's local (dx, dy, log_a, log_b) to global frame
        dx_g = torch.stack((dx_l[:, 0], dy_l[:, 1], -dx_l[:, 2], -dy_l[:, 3]), dim=1)
        dy_g = torch.stack((dy_l[:, 0], -dx_l[:, 1], -dy_l[:, 2], dx_l[:, 3]), dim=1)
        lw_g = torch.stack((la_l[:, 0], lb_l[:, 1], la_l[:, 2], lb_l[:, 3]), dim=1)
        lh_g = torch.stack((lb_l[:, 0], la_l[:, 1], lb_l[:, 2], la_l[:, 3]), dim=1)

        dx = (ori_w * dx_g).sum(dim=1, keepdim=True)
        dy = (ori_w * dy_g).sum(dim=1, keepdim=True)
        lw = (ori_w * lw_g).sum(dim=1, keepdim=True)
        lh = (ori_w * lh_g).sum(dim=1, keepdim=True)
        return torch.cat((dx, dy, lw, lh), dim=1)


class RotHRCenterNet(nn.Module):
    """Full-resolution ``stride=1`` C4-equivariant causal spatiotemporal center detector.

    Runs the multi-scale C4 U-Net & ego-motion-compensated ConvGRU efficiently at
    ``s2..s8`` and fuses back with full-resolution ``s1`` C4 stem features to emit
    pixel-accurate ``(B, 6, H, W)`` predictions without ``2 px`` quantization.
    """

    def __init__(
        self,
        base_ori_ch: int = 24,
        s1_ori_ch: int = 12,
        use_gru: bool = True,
        use_dual_pool: bool = True,
        use_line_context: bool = True,
        out_stride: int = HR_OUT_STRIDE,
    ) -> None:
        super().__init__()
        if out_stride != 1:
            raise ValueError("RotHRCenterNet requires out_stride=1.")
        self.base_ori_ch = int(base_ori_ch)
        self.s1_ori_ch = int(s1_ori_ch)
        self.use_gru = bool(use_gru)
        self.use_dual_pool = bool(use_dual_pool)
        self.use_line_context = bool(use_line_context)
        self.out_stride = int(out_stride)

        c1 = self.base_ori_ch
        c2 = int(round(c1 * 1.5))
        c3 = c1 * 2
        cs = self.s1_ori_ch

        self.frontend = IsotropicRadarFrontendV2()

        # Full-resolution s1 C4 stem
        self.stem_lift = C4LiftConv2d(self.frontend.out_channels, cs, kernel_size=3, stride=1, padding=1)
        self.stem_gn = C4GroupNormSiLU(cs, act=True)
        self.stem_s2_proj = C4GroupConv2d(cs, c1, kernel_size=1, stride=1, padding=0)
        self.stem_s2_gn = C4GroupNormSiLU(c1, act=True)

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
        self.line_ctx = C4LineContext(c2, bottleneck=8, length=15) if self.use_line_context else None
        self.enc3 = C4ResBlock(c2, c3)

        # Top-down C4 FPN decoder back to s2
        self.lat2 = C4GroupConv2d(c2, c1, kernel_size=1, stride=1, padding=0)
        self.lat3 = C4GroupConv2d(c3, c1, kernel_size=1, stride=1, padding=0)
        self.dec2 = C4ResBlock(c1, c1)
        self.dec1 = C4ResBlock(c1, c1)

        # Ego-motion-compensated causal ConvGRU at s2
        self.gru = CausalEgoConvGRU(c1) if self.use_gru else None
        self.post_gru = C4ResBlock(c1, c1)

        # Full-resolution s1 C4 skip fusion (keeps rich s2 context + s1 sharp edges)
        self.up_s1_proj = C4GroupConv2d(c1, cs, kernel_size=1, stride=1, padding=0)
        self.up_s1_gn = C4GroupNormSiLU(cs, act=True)
        self.s1_drop = nn.Dropout2d(p=0.12)
        self.s1_fuse = C4GroupConv2d(2 * cs, cs, kernel_size=3, stride=1, padding=1)
        self.s1_fuse_gn = C4GroupNormSiLU(cs, act=True)
        self.s1_refine = C4ResBlock(cs, cs)

        # Strictly C4-invariant scalar heads at stride=1 (2*cs channels after max+mean ori pool)
        self.heat_head = nn.Sequential(
            nn.Conv2d(2 * cs, cs, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(cs, 1, kernel_size=1, bias=True),
        )
        self.occ_head = nn.Sequential(
            nn.Conv2d(2 * cs, cs, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(cs, 1, kernel_size=1, bias=True),
        )
        nn.init.constant_(self.heat_head[-1].bias, -4.0)
        nn.init.constant_(self.occ_head[-1].bias, -3.0)

        # Exact C4-equivariant box regression head (swaps w <-> h under 90 deg rotation)
        self.box_head = C4EquivariantBoxHead(cs)

    def center_offsets(self, raw_offsets: torch.Tensor) -> torch.Tensor:
        """Symmetric dense subpixel grid offsets in ``[-1.5, +1.5]`` pixels."""
        return 1.5 * torch.tanh(raw_offsets)

    def extract_s1_and_s2(self, stack: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, h_in, w_in = stack.shape
        pad_h = (8 - (h_in % 8)) % 8
        pad_w = (8 - (w_in % 8)) % 8
        x = F.pad(stack, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else stack

        phys = self.frontend(x)
        s1_pad = self.stem_gn(self.stem_lift(phys))
        s1_c1 = self.stem_s2_gn(self.stem_s2_proj(s1_pad))

        f1 = self.enc1(self.down1(s1_c1))
        f2 = self.enc2(self.down2(f1))
        if self.line_ctx is not None:
            f2 = self.line_ctx(f2)
        f3 = self.enc3(self.down3(f2))

        p3 = self.lat3(f3)
        p2 = self.dec2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.dec1(f1 + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False))

        th = (h_in + 1) // 2
        tw = (w_in + 1) // 2
        return s1_pad[..., :h_in, :w_in], p1[..., :th, :tw]

    @staticmethod
    def _cat_c4_pair(a: torch.Tensor, b: torch.Tensor, ca: int, cb: int) -> torch.Tensor:
        bs, _, h, w = a.shape
        return torch.cat(
            (a.view(bs, 4, ca, h, w), b.view(bs, 4, cb, h, w)),
            dim=2,
        ).reshape(bs, 4 * (ca + cb), h, w)

    def decode_heads(self, feat_s1: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat_s1.shape
        f4 = feat_s1.view(b, 4, self.s1_ori_ch, h, w)
        inv_feat = torch.cat((f4.max(dim=1).values, f4.mean(dim=1)), dim=1)
        heat = self.heat_head(inv_feat)
        occ = self.occ_head(inv_feat)
        box = self.box_head(feat_s1)
        return torch.cat((heat, box, occ), dim=1)

    def forward_step(
        self,
        stack: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        step_matrices_b23: Optional[np.ndarray | torch.Tensor] = None,
        base_grid_hw3: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single strictly causal timestep returning ``(pred_map_s1, next_state_s2)``."""
        s1_feat, s2_feat = self.extract_s1_and_s2(stack)
        if self.gru is not None:
            state = self.gru(
                s2_feat,
                prev_state=prev_state,
                step_matrices_b23=step_matrices_b23,
                base_grid_hw3=base_grid_hw3,
            )
            fused_s2 = self.post_gru(state)
        else:
            state = s2_feat
            fused_s2 = self.post_gru(s2_feat)

        up_s1 = F.interpolate(
            self.up_s1_gn(self.up_s1_proj(fused_s2)),
            size=s1_feat.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cat_s1 = self._cat_c4_pair(self.s1_drop(s1_feat), up_s1, self.s1_ori_ch, self.s1_ori_ch)
        hr_feat = self.s1_refine(self.s1_fuse_gn(self.s1_fuse(cat_s1)))
        return self.decode_heads(hr_feat), state

    def forward(self, stack: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_step(stack, prev_state=None, step_matrices_b23=None)
        return out


class ExportableRotHRStep(nn.Module):
    """Pure-tensor single-step wrapper for TorchScript / ONNX runtime export."""

    def __init__(self, model: RotHRCenterNet) -> None:
        super().__init__()
        self.model = model

    @staticmethod
    def _warp_with_inv_tensor(feat: torch.Tensor, inv_m_b23: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        ys = torch.arange(h, device=feat.device, dtype=feat.dtype)
        xs = torch.arange(w, device=feat.device, dtype=feat.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ones = torch.ones_like(gx)
        grid_hw3 = torch.stack((gx, gy, ones), dim=-1).view(1, h * w, 3).expand(b, -1, -1)
        src_xy = torch.bmm(grid_hw3, inv_m_b23.transpose(1, 2)).view(b, h, w, 2)
        norm_x = (2.0 * src_xy[..., 0] + 1.0) / float(w) - 1.0
        norm_y = (2.0 * src_xy[..., 1] + 1.0) / float(h) - 1.0
        norm_grid = torch.stack((norm_x, norm_y), dim=-1)
        return F.grid_sample(feat, norm_grid, mode="bilinear", padding_mode="border", align_corners=False)

    def forward(
        self,
        stack_b7hw: torch.Tensor,
        prev_state: torch.Tensor,
        inv_affine_b23: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s1_feat, s2_feat = self.model.extract_s1_and_s2(stack_b7hw)
        warped_state = self._warp_with_inv_tensor(prev_state, inv_affine_b23)
        if self.model.gru is not None:
            state = self.model.gru(s2_feat, prev_state=warped_state, step_matrices_b23=None)
            fused_s2 = self.model.post_gru(state)
        else:
            state = s2_feat
            fused_s2 = self.model.post_gru(s2_feat)

        up_s1 = F.interpolate(
            self.model.up_s1_gn(self.model.up_s1_proj(fused_s2)),
            size=s1_feat.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cat_s1 = self.model._cat_c4_pair(s1_feat, up_s1, self.model.s1_ori_ch, self.model.s1_ori_ch)
        hr_feat = self.model.s1_refine(self.model.s1_fuse_gn(self.model.s1_fuse(cat_s1)))
        return self.model.decode_heads(hr_feat), state


def rot_hr_loss(
    model: RotHRCenterNet,
    output: torch.Tensor,
    boxes_list: Sequence[np.ndarray],
    img_h: int,
    img_w: int,
    *,
    nwd_scale: float = 5.0,
    dense_radius: int = 1,
    rank_peaks: bool = True,
) -> torch.Tensor:
    """Dense ``3x3`` offset + GIoU + NWD + quality-modulated focal loss at ``stride=1``."""
    b, _, gh, gw = output.shape
    dev = output.device
    stride = float(model.out_stride)

    heat_np = np.zeros((b, gh, gw), dtype=np.float32)
    occ_np = np.zeros((b, gh, gw), dtype=np.float32)
    addr_list: List[Tuple[int, int, int]] = []
    val_list: List[Tuple[float, float, float, float]] = []
    center_addr_list: List[Tuple[int, int, int]] = []

    yy_grid, xx_grid = np.mgrid[0:gh, 0:gw].astype(np.float32)
    rad = max(0, int(dense_radius))

    for b_idx, boxes in enumerate(boxes_list):
        if boxes is None or len(boxes) == 0:
            continue
        for box in boxes:
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            gx, gy = cx / stride, cy / stride
            ix = int(np.clip(np.rint(gx), 0, gw - 1))
            iy = int(np.clip(np.rint(gy), 0, gh - 1))

            sig_x = float(np.clip((bw / stride) * 0.25, 1.2, 2.8))
            sig_y = float(np.clip((bh / stride) * 0.25, 1.2, 2.8))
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

            center_addr_list.append((b_idx, iy, ix))
            # Supervise full 3x3 dense neighborhood around every GT center
            for yy in range(max(0, iy - rad), min(gh, iy + rad + 1)):
                for xx in range(max(0, ix - rad), min(gw, ix + rad + 1)):
                    addr_list.append((b_idx, yy, xx))
                    val_list.append((gx - xx, gy - yy, math.log(bw), math.log(bh)))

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
        off_loss = F.smooth_l1_loss(p_off, vals[:, :2], beta=0.20)
        sz_loss = F.smooth_l1_loss(reg[:, 2:].clamp(-1.0, 4.6), vals[:, 2:], beta=0.20)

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

        # Balanced IoU + NWD quality target tightens IoU >= 0.50 localization
        overlap_q = 0.50 * iou + 0.50 * nwd
        geom_loss = 3.5 * off_loss + 1.8 * sz_loss + 2.2 * giou_loss + 2.0 * nwd_loss

    # Pure Gaussian Focal on sharp center peak (no conflicting 3x3 q_loss target)
    pos = -(1.0 - prob).square() * F.logsigmoid(output[:, 0])
    neg = -(1.0 - heat).pow(4) * prob.square() * F.logsigmoid(-output[:, 0])
    # Normalize negative background area by 1/(stride=1 -> 2.0) to balance 4x pixel density
    neg_scale = 0.35 if int(model.out_stride) == 1 else 1.0
    cls_loss = (torch.where(centers, pos, neg * neg_scale)).sum() / centers.sum().clamp_min(1)
    if rank_peaks:
        cls_loss = cls_loss + 1.0 * peak_ranking_loss(output[:, 0], heat, margin_target=2.0, topk=48)

    return cls_loss + geom_loss + 0.25 * occ_loss


def decode_rot_hr_map(
    model: RotHRCenterNet,
    output: torch.Tensor,
    height: int,
    width: int,
    *,
    score_thresh: float = 0.05,
    nms_iou: float = 0.35,
    occupancy_power: float = 0.0,
    max_candidates: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode full-resolution ``(6, H, W)`` center map into ``(N, 4)`` xyxy boxes and scores."""
    stride = float(model.out_stride)
    heat = output[0].sigmoid()
    if occupancy_power > 0.0:
        heat = heat * output[5].sigmoid().clamp_min(1e-6).pow(float(occupancy_power))
    # 5x5 peak pooling at stride=1 prevents duplicate detections on adjacent 1px neighbors
    peaks = heat == F.max_pool2d(heat[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
    mask = peaks & (heat >= float(score_thresh))
    if not bool(mask.any().item()):
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    ys, xs = torch.where(mask)
    scores = heat[ys, xs]
    if scores.numel() > max_candidates:
        topk = torch.topk(scores, max_candidates)
        ys, xs, scores = ys[topk.indices], xs[topk.indices], topk.values

    off = model.center_offsets(output[1:3, ys, xs].T)
    size = output[3:5, ys, xs].T.clamp(-1.0, 4.6).exp()
    cx = stride * (xs.to(off.dtype) + off[:, 0])
    cy = stride * (ys.to(off.dtype) + off[:, 1])
    x0 = (cx - 0.5 * size[:, 0]).clamp(0.0, float(width - 1))
    y0 = (cy - 0.5 * size[:, 1]).clamp(0.0, float(height - 1))
    x1 = (cx + 0.5 * size[:, 0]).clamp(0.0, float(width))
    y1 = (cy + 0.5 * size[:, 1]).clamp(0.0, float(height))
    boxes = torch.stack((x0, y0, x1, y1), dim=1)

    valid = (boxes[:, 2] - boxes[:, 0] >= 2.0) & (boxes[:, 3] - boxes[:, 1] >= 2.0)
    boxes, scores = boxes[valid], scores[valid]
    if not boxes.numel():
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    keep = nms(boxes, scores, float(nms_iou))
    return boxes[keep].detach().cpu().numpy().astype(np.float32), scores[keep].detach().cpu().numpy().astype(np.float32)


def save_rot_hr_checkpoint(
    model: RotHRCenterNet,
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
    payload["architecture"] = "rot_hr_causal"
    payload["base_ori_ch"] = model.base_ori_ch
    payload["s1_ori_ch"] = model.s1_ori_ch
    payload["use_gru"] = model.use_gru
    payload["use_dual_pool"] = model.use_dual_pool
    payload["use_line_context"] = model.use_line_context
    payload["out_stride"] = model.out_stride
    mp.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_rot_hr_checkpoint(
    meta_or_weights_path: str | Path,
    device: str | torch.device = "auto",
) -> Tuple[RotHRCenterNet, Dict[str, object]]:
    p = Path(meta_or_weights_path)
    meta: Dict[str, object] = {}
    if p.suffix.lower() == ".json":
        meta = json.loads(p.read_text(encoding="utf-8"))
        wp = p.with_name(str(meta.get("weights", "rot_hr_causal.pt")))
    else:
        wp = p
        cand = p.with_suffix(".json")
        if cand.is_file():
            meta = json.loads(cand.read_text(encoding="utf-8"))

    dev = resolve_torch_device(device)
    model = RotHRCenterNet(
        base_ori_ch=int(meta.get("base_ori_ch", 24)),
        s1_ori_ch=int(meta.get("s1_ori_ch", 12)),
        use_gru=bool(meta.get("use_gru", True)),
        use_dual_pool=bool(meta.get("use_dual_pool", True)),
        use_line_context=bool(meta.get("use_line_context", True)),
        out_stride=int(meta.get("out_stride", HR_OUT_STRIDE)),
    )
    state = torch.load(wp, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(dev).eval()
    return model, meta


def load_p2_backbone_into_rot_hr(model: RotHRCenterNet, p2_weights_path: str | Path) -> int:
    """Warm-start shared ``s2..s8`` C4 encoder-decoder & ConvGRU weights from P2 checkpoint."""
    sd = torch.load(Path(p2_weights_path), map_location="cpu", weights_only=True)
    dst = model.state_dict()
    loaded = 0
    for k, v in sd.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v
            loaded += 1
    model.load_state_dict(dst, strict=True)
    return loaded


class RotHRCausalDetector:
    """Strictly causal full-resolution ``stride=1`` C4-equivariant detector (+ optional TBD)."""

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p4_rot_hr/weights/rot_hr_causal.json",
        *,
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: Optional[bool] = None,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.name = "rot_hr_causal"
        p = Path(checkpoint_path)
        if not p.exists():
            repo_cand = Path(__file__).resolve().parents[1] / checkpoint_path
            if repo_cand.exists():
                p = repo_cand
        self.checkpoint_path = p
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"RotHRCausalDetector checkpoint not found: {self.checkpoint_path}. "
                "Train with scripts/train_rot_hr_center.py first."
            )
        self.model, self.meta = load_rot_hr_checkpoint(self.checkpoint_path, device=device)
        self.device = next(self.model.parameters()).device
        self.threshold = float(threshold if threshold is not None else self.meta.get("threshold", 0.16))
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
        gh_s2, gw_s2 = (h + 1) // 2, (w + 1) // 2
        s2_grid = build_base_pixel_grid(gh_s2, gw_s2, self.device, dtype=torch.float32)

        state: Optional[torch.Tensor] = None
        state_g: Optional[torch.Tensor] = None
        has_gain = bool(self.contrast_gain and self.contrast_gain > 0.0 and abs(self.contrast_gain - 1.0) > 1e-3)
        results: List[List[BoxDetection]] = []
        with torch.inference_mode():
            for t in range(t_len):
                stack_t = aligner.push_tensor(arr[t])
                step_m = _scale_affine_matrix(aligner.last_step_matrix, 2)[None]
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

                boxes, scores = decode_rot_hr_map(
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
