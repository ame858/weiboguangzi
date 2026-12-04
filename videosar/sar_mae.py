"""Multi-source SAR Causal Masked Autoencoder (SAR-MAE) pretraining for P2.

Pretrains the C4-equivariant spatial encoder-decoder of ``RotCausalCenterNet``
on unlabelled multi-sensor Video-SAR footage (SNL train <= 520, strictly
disjoint ICEYE X-band scenes, and native 16-bit Lima vid-cog tiles) before
supervised detection fine-tuning.

Hard anti-leakage guard: ``HELD_OUT_EXTERNAL_TOKENS`` explicitly blocks the
five held-out external benchmark scenes (``ICEYE_6MC5KR``, ``ICEYE_6QE022``,
``Noisy_Qatar``, ``Noisy_Australia``, ``Noisy_Rotterdam``) from ever entering
pretraining or clutter negative mining.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from videosar.rot_center_net import RotCausalCenterNet

HELD_OUT_EXTERNAL_TOKENS: Tuple[str, ...] = (
    "6mc5kr",
    "6qe022",
    "noisy_qatar",
    "noisy_australia",
    "noisy_rotterdam",
)


def assert_not_held_out_external(path: str | Path) -> Path:
    """Raise ``ValueError`` if ``path`` matches any held-out external evaluation scene."""
    p = Path(path)
    low = str(p.as_posix()).lower()
    for tok in HELD_OUT_EXTERNAL_TOKENS:
        if tok in low:
            raise ValueError(
                f"Anti-leakage guard rejected held-out evaluation asset '{p}' (matched '{tok}'). "
                "Held-out external scenes must never enter P2 pretraining or clutter mining."
            )
    return p


def discover_disjoint_external_sources(
    external_root: str | Path = "runs/snl-causal-study/external-sar",
) -> Tuple[List[Path], Optional[Path]]:
    """Return ``(disjoint_iceye_mp4s, lima_native_npy)`` guaranteed disjoint from eval sets."""
    root = Path(external_root)
    iceye_dir = root / "iceye-open"
    iceye_paths: List[Path] = []
    if iceye_dir.is_dir():
        for p in sorted(iceye_dir.glob("*_VID.mp4")):
            low = p.name.lower()
            if any(tok in low for tok in HELD_OUT_EXTERNAL_TOKENS):
                continue
            assert_not_held_out_external(p)
            iceye_paths.append(p)
    lima_cand = root / "lima-vid-cog-window-paired" / "native-tile.npy"
    lima_path = assert_not_held_out_external(lima_cand) if lima_cand.is_file() else None
    return iceye_paths, lima_path


def load_iceye_quadrant_clips(
    mp4_path: str | Path,
    *,
    crop_size: int = 640,
    max_frames: int = 25,
    num_crops: int = 3,
) -> List[np.ndarray]:
    """Read a disjoint high-res ICEYE MP4 and extract up to ``num_crops`` non-overlapping spatial clips."""
    p = assert_not_held_out_external(mp4_path)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {p}")
    raw_frames: List[np.ndarray] = []
    try:
        while len(raw_frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            raw_frames.append(gray)
    finally:
        cap.release()
    if len(raw_frames) < 8:
        return []
    full = np.stack(raw_frames, axis=0)  # (T, H, W) uint8
    _, h, w = full.shape
    cs = min(int(crop_size), h, w)
    # Center + two diagonal non-overlapping quadrants from 2048x2048 imagery
    coords = [
        ((h - cs) // 2, (w - cs) // 2),
        (max(0, h // 6), max(0, w // 6)),
        (max(0, h - cs - h // 6), max(0, w - cs - w // 6)),
        (max(0, h // 6), max(0, w - cs - w // 6)),
    ]
    clips: List[np.ndarray] = []
    seen = set()
    for y0, x0 in coords[:num_crops]:
        key = (y0, x0)
        if key in seen:
            continue
        seen.add(key)
        clips.append(np.ascontiguousarray(full[:, y0 : y0 + cs, x0 : x0 + cs]))
    return clips


def load_lima_native_u8(npy_path: str | Path) -> np.ndarray:
    """Load 16-bit Lima ``native-tile.npy`` and log-scale to ``(T, H, W)`` uint8."""
    p = assert_not_held_out_external(npy_path)
    arr = np.load(p, allow_pickle=False).astype(np.float32)
    log_a = np.log1p(np.maximum(arr, 0.0))
    lo = float(np.percentile(log_a, 1.0))
    hi = float(np.percentile(log_a, 99.5))
    norm = np.clip((log_a - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    return np.clip(np.rint(norm * 255.0), 0.0, 255.0).astype(np.uint8)


def apply_causal_sar_mask(
    stack_b7hw: torch.Tensor,
    *,
    mask_ratio: float = 0.50,
    past_mask_ratio: float = 0.15,
    block_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block-mask current frame ``stack[:, 0]`` with local mean and lightly mask past frames.

    Returns ``(masked_stack, mask_b1hw)`` where ``mask_b1hw == 1`` marks masked pixels.
    """
    b, c, h, w = stack_b7hw.shape
    gh = max(1, (h + block_size - 1) // block_size)
    gw = max(1, (w + block_size - 1) // block_size)

    m_small = (torch.rand((b, 1, gh, gw), device=stack_b7hw.device) < float(mask_ratio)).to(stack_b7hw.dtype)
    mask = F.interpolate(m_small, size=(h, w), mode="nearest")

    cur = stack_b7hw[:, 0:1]
    local_mean = cur.mean(dim=(-2, -1), keepdim=True)
    masked_cur = cur * (1.0 - mask) + local_mean * mask

    if past_mask_ratio > 0.0 and c > 1:
        pm_small = (torch.rand((b, c - 1, gh, gw), device=stack_b7hw.device) < float(past_mask_ratio)).to(stack_b7hw.dtype)
        pmask = F.interpolate(pm_small, size=(h, w), mode="nearest")
        past = stack_b7hw[:, 1:]
        past_mean = past.mean(dim=(-2, -1), keepdim=True)
        masked_past = past * (1.0 - pmask) + past_mean * pmask
    else:
        masked_past = stack_b7hw[:, 1:]

    return torch.cat((masked_cur, masked_past), dim=1), mask


class SARMAEModel(nn.Module):
    """Self-supervised SAR-MAE wrapper around ``RotCausalCenterNet``'s C4 spatial backbone."""

    def __init__(
        self,
        base_ori_ch: int = 24,
        use_dual_pool: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = RotCausalCenterNet(
            base_ori_ch=base_ori_ch,
            use_gru=False,
            use_dual_pool=use_dual_pool,
        )
        c1 = self.backbone.base_ori_ch
        # C4-invariant reconstruction head (2*c1 -> full-res intensity + background residual)
        self.recon_head = nn.Sequential(
            nn.Conv2d(2 * c1, c1 * 2, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1 * 2, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 2, kernel_size=1),
        )

    def forward(self, masked_stack: torch.Tensor) -> torch.Tensor:
        _, _, h_in, w_in = masked_stack.shape
        feat_c4 = self.backbone.extract_spatial(masked_stack)  # (B, 4*c1, H/2, W/2)
        b, _, gh, gw = feat_c4.shape
        f4 = feat_c4.view(b, 4, self.backbone.base_ori_ch, gh, gw)
        inv_feat = torch.cat((f4.max(dim=1).values, f4.mean(dim=1)), dim=1)
        up = F.interpolate(inv_feat, size=(h_in, w_in), mode="bilinear", align_corners=False)
        return self.recon_head(up)


def sar_mae_loss(
    pred_b2hw: torch.Tensor,
    clean_stack_b7hw: torch.Tensor,
    mask_b1hw: torch.Tensor,
) -> torch.Tensor:
    """Compute masked intensity reconstruction + speckle-suppressed temporal residual loss."""
    target_cur = clean_stack_b7hw[:, 0:1]
    long_sorted = torch.sort(clean_stack_b7hw[:, 3:], dim=1).values
    if long_sorted.shape[1] >= 4:
        q75 = 0.75 * long_sorted[:, 2:3] + 0.25 * long_sorted[:, 3:4]
    else:
        q75 = long_sorted[:, -1:]
    target_res = torch.clamp((q75 - target_cur) * 4.0, -2.0, 2.0)

    pred_cur = pred_b2hw[:, 0:1].sigmoid()
    pred_res = 2.0 * torch.tanh(pred_b2hw[:, 1:2])

    # Weighted masked reconstruction (emphasize masked blocks 4x while regularizing unmasked)
    w_mask = 1.0 + 3.0 * mask_b1hw
    loss_cur = (F.smooth_l1_loss(pred_cur, target_cur, beta=0.05, reduction="none") * w_mask).sum() / w_mask.sum().clamp_min(1.0)
    loss_res = F.smooth_l1_loss(pred_res, target_res, beta=0.10)
    return loss_cur + 0.6 * loss_res


# Shared C4 encoder-decoder prefixes transferred from SAR-MAE into RotCausalCenterNet
TRANSFER_PREFIXES: Tuple[str, ...] = (
    "stem_lift.",
    "stem_gn.",
    "down1.",
    "down2.",
    "down3.",
    "enc1.",
    "enc2.",
    "enc3.",
    "lat2.",
    "lat3.",
    "dec2.",
    "dec1.",
)


def save_sar_mae_encoder(
    mae_model: SARMAEModel,
    out_path: str | Path,
    metadata: Optional[Dict[str, object]] = None,
) -> Path:
    wp = Path(out_path)
    wp.parent.mkdir(parents=True, exist_ok=True)
    enc_state = {
        k: v.detach().cpu()
        for k, v in mae_model.backbone.state_dict().items()
        if k.startswith(TRANSFER_PREFIXES)
    }
    torch.save(enc_state, wp)
    if metadata is not None:
        meta_p = wp.with_suffix(".json")
        payload = dict(metadata)
        payload["base_ori_ch"] = mae_model.backbone.base_ori_ch
        payload["use_dual_pool"] = mae_model.backbone.use_dual_pool
        payload["num_transferred_tensors"] = len(enc_state)
        meta_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return wp


def load_sar_mae_into_rot_center(
    model: RotCausalCenterNet,
    encoder_weights_path: str | Path,
) -> int:
    """Load pretrained SAR-MAE C4 spatial encoder-decoder tensors into ``RotCausalCenterNet``."""
    state = torch.load(Path(encoder_weights_path), map_location="cpu", weights_only=True)
    model_sd = model.state_dict()
    matched = {k: v for k, v in state.items() if k in model_sd and model_sd[k].shape == v.shape}
    if not matched:
        raise ValueError(f"No matching C4 encoder tensors found in {encoder_weights_path}")
    model.load_state_dict(matched, strict=False)
    return len(matched)
