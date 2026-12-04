"""End-to-end differentiable Soft-TBD Cost Volume detector (P3).

Upgrades ``RotCausalCenterNet`` by embedding a strictly causal, C4-invariant,
differentiable 3-frame trajectory cost volume directly inside the network:
1. Warps the previous 2 frames' center probability maps ``(P_{t-1}, P_{t-2})``
   onto frame ``t``'s ``stride=2`` coordinate grid using ``CausalAffineStack``.
2. Evaluates 17 C4-symmetric velocity hypotheses (1 static ``(0, 0)`` + 16 moving
   velocities across 2 speed rings) via coherent 3-frame energy integration.
3. Computes 4 C4-invariant trajectory cues:
   - current single-frame center probability ``P_t``,
   - peak moving-trajectory coherent energy ``max_{v!=0} E_t(v)``,
   - soft-aggregated moving energy ``LSE_{v!=0} E_t(v)``,
   - motion-vs-static clutter margin ``max_{v!=0} E_t(v) - S_t(0,0)``.
4. Refines the center heatmap logits end-to-end via ``SoftTBDHead`` BEFORE any
   thresholding, boosting weak coherent moving shadows under high-linewidth MWP
   or uncalibrated MAPS while suppressing persistent static clutter peaks.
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

from videosar.center_causal import (
    ALIGNED_LAGS,
    CausalAffineStack,
    CausalAffineTBDTracker,
    fuse_center_maps,
    local_gain_view,
)
from videosar.gpu_ops import (
    affine_stack_to_rgb_pair_torch,
    build_base_pixel_grid,
    resolve_torch_device,
    warp_affine_batch_torch,
)
from videosar.metrics import BoxDetection
from videosar.rot_center_net import (
    ROT_OUT_STRIDE,
    C4GroupConv2d,
    C4GroupNormSiLU,
    C4LiftConv2d,
    RotCausalCenterNet,
    _scale_affine_matrix,
    decode_rot_center_map,
)


def _build_c4_velocity_bank() -> Tuple[Tuple[int, int], ...]:
    """Return 16 integer velocity hypotheses ``(dx, dy)`` on ``s2`` grid closed under 90-deg rotations.

    Ring 1 (slow, ~2-3 px/frame in image space): 8 directions at radius 1 grid px.
    Ring 2 (medium/fast, ~4-7 px/frame in image space): 8 directions at radius 2-3 grid px.
    """
    ring1 = (
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (-1, 1), (1, -1), (-1, -1),
    )
    ring2 = (
        (3, 0), (-3, 0), (0, 3), (0, -3),
        (2, 2), (-2, 2), (2, -2), (-2, -2),
    )
    return ring1 + ring2


VELOCITY_BANK_S2: Tuple[Tuple[int, int], ...] = _build_c4_velocity_bank()


def _shift_map_2d(x_b1hw: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Shift ``(B, 1, H, W)`` by ``(dx, dy)`` pixels (sampling ``x(x - dx, y - dy)``) with zero pad."""
    if dx == 0 and dy == 0:
        return x_b1hw
    _, _, h, w = x_b1hw.shape
    pad_l = max(dx, 0)
    pad_r = max(-dx, 0)
    pad_t = max(dy, 0)
    pad_b = max(-dy, 0)
    padded = F.pad(x_b1hw, (pad_l, pad_r, pad_t, pad_b), mode="constant", value=0.0)
    y0 = max(-dy, 0)
    x0 = max(-dx, 0)
    return padded[:, :, y0 : y0 + h, x0 : x0 + w]


class SoftTBDCostVolume(nn.Module):
    """Differentiable C4-equivariant 3-frame trajectory cost volume & logit refiner."""

    def __init__(self, inv_feat_ch: int) -> None:
        super().__init__()
        self.velocities = VELOCITY_BANK_S2
        self.refine_c = 8
        # C4-equivariant spatial refinement over 4 invariant trajectory cues + inv_feat
        self.lift = C4LiftConv2d(4 + int(inv_feat_ch), 12, kernel_size=3, stride=1, padding=1)
        self.gn1 = C4GroupNormSiLU(12, act=True)
        self.gconv = C4GroupConv2d(12, self.refine_c, kernel_size=3, stride=1, padding=1)
        self.gn2 = C4GroupNormSiLU(self.refine_c, act=True)
        self.out_proj = nn.Conv2d(2 * self.refine_c, 1, kernel_size=1)
        # Zero-init final residual layer so pretrained single-frame logits start undisturbed
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.cue_scale = nn.Parameter(torch.tensor([1.0, 1.5, 1.0, 2.0], dtype=torch.float32))

    def compute_cues(
        self,
        prob_t: torch.Tensor,
        warped_p1: torch.Tensor,
        warped_p2: torch.Tensor,
    ) -> torch.Tensor:
        """Build 4 strictly C4-invariant trajectory cues ``(B, 4, H/2, W/2)``."""
        # Static clutter persistence at velocity (0, 0)
        static_energy = (prob_t + warped_p1 + warped_p2) * (1.0 / 3.0)

        # Evaluate 16 C4-symmetric moving velocity hypotheses
        energies: List[torch.Tensor] = []
        for vx, vy in self.velocities:
            p1_s = _shift_map_2d(warped_p1, vx, vy)
            p2_s = _shift_map_2d(warped_p2, 2 * vx, 2 * vy)
            energies.append((prob_t + p1_s + p2_s) * (1.0 / 3.0))
        vol = torch.cat(energies, dim=1)  # (B, 16, H/2, W/2)

        mov_max = vol.max(dim=1, keepdim=True).values
        # Smooth LogSumExp pooling over moving hypotheses for clean gradient flow
        mov_lse = (torch.logsumexp(vol * 8.0, dim=1, keepdim=True) - math.log(float(len(self.velocities)))) / 8.0
        motion_margin = mov_max - static_energy

        cues = torch.cat((prob_t, mov_max, mov_lse, motion_margin), dim=1)
        return cues * self.cue_scale.view(1, 4, 1, 1)

    def forward(
        self,
        raw_heat_logit: torch.Tensor,
        inv_feat: torch.Tensor,
        warped_p1: torch.Tensor,
        warped_p2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prob_t = raw_heat_logit.sigmoid()
        cues = self.compute_cues(prob_t, warped_p1, warped_p2)
        h = self.gn2(self.gconv(self.gn1(self.lift(torch.cat((cues, inv_feat), dim=1)))))
        b, _, gh, gw = h.shape
        h4 = h.view(b, 4, self.refine_c, gh, gw)
        h_inv = torch.cat((h4.max(dim=1).values, h4.mean(dim=1)), dim=1)
        delta = self.out_proj(h_inv)
        # Bounded residual adjustment keeps calibration stable across domains
        refined_logit = raw_heat_logit + 3.0 * torch.tanh(delta)
        return refined_logit, prob_t


class RotSoftTBDCenterNet(nn.Module):
    """End-to-end differentiable C4-equivariant ConvGRU + Soft-TBD Cost Volume network."""

    def __init__(
        self,
        base_ori_ch: int = 24,
        use_gru: bool = True,
        use_dual_pool: bool = True,
        out_stride: int = ROT_OUT_STRIDE,
    ) -> None:
        super().__init__()
        self.base = RotCausalCenterNet(
            base_ori_ch=base_ori_ch,
            use_gru=use_gru,
            use_dual_pool=use_dual_pool,
            out_stride=out_stride,
        )
        self.base_ori_ch = self.base.base_ori_ch
        self.use_gru = self.base.use_gru
        self.use_dual_pool = self.base.use_dual_pool
        self.out_stride = self.base.out_stride
        self.soft_tbd = SoftTBDCostVolume(inv_feat_ch=2 * self.base_ori_ch)

    def center_offsets(self, raw_offsets: torch.Tensor) -> torch.Tensor:
        return self.base.center_offsets(raw_offsets)

    def forward_step(
        self,
        stack: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        prev_probs: Optional[torch.Tensor] = None,
        step_matrices_b23: Optional[np.ndarray | torch.Tensor] = None,
        base_grid_hw3: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single strictly causal timestep returning ``(pred_map, next_state, next_prob_hist)``.

        ``prev_probs`` holds ``(B, 2, H/2, W/2) = [P_{t-1}, P_{t-2}]`` aligned to frame ``t-1``.
        """
        spatial = self.base.extract_spatial(stack)
        if self.base.gru is not None:
            state = self.base.gru(
                spatial,
                prev_state=prev_state,
                step_matrices_b23=step_matrices_b23,
                base_grid_hw3=base_grid_hw3,
            )
            fused = self.base.post_gru(state)
        else:
            state = spatial
            fused = self.base.post_gru(spatial)

        b, _, gh, gw = fused.shape
        f4 = fused.view(b, 4, self.base_ori_ch, gh, gw)
        inv_feat = torch.cat((f4.max(dim=1).values, f4.mean(dim=1)), dim=1)
        raw_heat = self.base.heat_head(inv_feat)
        occ = self.base.occ_head(inv_feat)
        box = self.base.box_head(fused)

        if prev_probs is None:
            warped_p1 = raw_heat.sigmoid().detach() * 0.0
            warped_p2 = warped_p1
        else:
            if step_matrices_b23 is not None:
                warped_hist = warp_affine_batch_torch(
                    prev_probs,
                    step_matrices_b23,
                    base_grid_hw3=base_grid_hw3,
                )
            else:
                warped_hist = prev_probs
            warped_p1 = warped_hist[:, 0:1]
            warped_p2 = warped_hist[:, 1:2]

        refined_heat, raw_prob = self.soft_tbd(raw_heat, inv_feat, warped_p1, warped_p2)
        next_probs = torch.cat((raw_prob, warped_p1), dim=1)
        pred_map = torch.cat((refined_heat, box, occ), dim=1)
        self._last_raw_pred = torch.cat((raw_heat, box, occ), dim=1) if self.training else None
        return pred_map, state, next_probs

    def forward(self, stack: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_step(stack, prev_state=None, prev_probs=None, step_matrices_b23=None)
        return out


class ExportableRotSoftTBDStep(nn.Module):
    """Pure-tensor single-step wrapper suitable for TorchScript / ONNX runtime export.

    Accepts ``(stack_b7hw, prev_state, prev_probs, inv_affine_b23)`` — all pure
    ``torch.Tensor`` inputs with zero NumPy calls so ``torch.jit.trace`` and
    ``torch.onnx.export`` trace the entire streaming step cleanly.
    """

    def __init__(self, model: RotSoftTBDCenterNet) -> None:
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
        prev_probs: torch.Tensor,
        inv_affine_b23: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial = self.model.base.extract_spatial(stack_b7hw)
        warped_state = self._warp_with_inv_tensor(prev_state, inv_affine_b23)
        if self.model.base.gru is not None:
            state = self.model.base.gru(spatial, prev_state=warped_state, step_matrices_b23=None)
            fused = self.model.base.post_gru(state)
        else:
            state = spatial
            fused = self.model.base.post_gru(spatial)

        b, _, gh, gw = fused.shape
        f4 = fused.view(b, 4, self.model.base_ori_ch, gh, gw)
        inv_feat = torch.cat((f4.max(dim=1).values, f4.mean(dim=1)), dim=1)
        raw_heat = self.model.base.heat_head(inv_feat)
        occ = self.model.base.occ_head(inv_feat)
        box = self.model.base.box_head(fused)

        warped_hist = self._warp_with_inv_tensor(prev_probs, inv_affine_b23)
        refined_heat, raw_prob = self.model.soft_tbd(raw_heat, inv_feat, warped_hist[:, 0:1], warped_hist[:, 1:2])
        next_probs = torch.cat((raw_prob, warped_hist[:, 0:1]), dim=1)
        pred_map = torch.cat((refined_heat, box, occ), dim=1)
        return pred_map, state, next_probs


def save_soft_tbd_checkpoint(
    model: RotSoftTBDCenterNet,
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
    payload["architecture"] = "rot_soft_tbd"
    payload["base_ori_ch"] = model.base_ori_ch
    payload["use_gru"] = model.use_gru
    payload["use_dual_pool"] = model.use_dual_pool
    payload["out_stride"] = model.out_stride
    mp.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_soft_tbd_checkpoint(
    meta_or_weights_path: str | Path,
    device: str | torch.device = "auto",
) -> Tuple[RotSoftTBDCenterNet, Dict[str, object]]:
    p = Path(meta_or_weights_path)
    meta: Dict[str, object] = {}
    if p.suffix.lower() == ".json":
        meta = json.loads(p.read_text(encoding="utf-8"))
        wp = p.with_name(str(meta.get("weights", "rot_soft_tbd.pt")))
    else:
        wp = p
        cand = p.with_suffix(".json")
        if cand.is_file():
            meta = json.loads(cand.read_text(encoding="utf-8"))

    dev = resolve_torch_device(device)
    model = RotSoftTBDCenterNet(
        base_ori_ch=int(meta.get("base_ori_ch", 24)),
        use_gru=bool(meta.get("use_gru", True)),
        use_dual_pool=bool(meta.get("use_dual_pool", True)),
        out_stride=int(meta.get("out_stride", ROT_OUT_STRIDE)),
    )
    state = torch.load(wp, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(dev).eval()
    return model, meta


class RotSoftTBDCausalDetector:
    """Strictly causal end-to-end differentiable Soft-TBD detector (with optional long-horizon TBD)."""

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p3_soft_tbd/weights/rot_soft_tbd.json",
        *,
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: Optional[bool] = None,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.name = "rot_soft_tbd"
        p = Path(checkpoint_path)
        if not p.exists():
            repo_cand = Path(__file__).resolve().parents[1] / checkpoint_path
            if repo_cand.exists():
                p = repo_cand
        self.checkpoint_path = p
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"RotSoftTBDCausalDetector checkpoint not found: {self.checkpoint_path}. "
                "Train with scripts/train_p3_soft_tbd.py first."
            )
        self.model, self.meta = load_soft_tbd_checkpoint(self.checkpoint_path, device=device)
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
        gh, gw = (h + 1) // self.model.out_stride, (w + 1) // self.model.out_stride
        s2_grid = build_base_pixel_grid(gh, gw, self.device, dtype=torch.float32)

        state: Optional[torch.Tensor] = None
        state_g: Optional[torch.Tensor] = None
        probs: Optional[torch.Tensor] = None
        probs_g: Optional[torch.Tensor] = None
        has_gain = bool(self.contrast_gain and self.contrast_gain > 0.0 and abs(self.contrast_gain - 1.0) > 1e-3)

        results: List[List[BoxDetection]] = []
        with torch.inference_mode():
            for t in range(t_len):
                stack_t = aligner.push_tensor(arr[t])
                step_m = _scale_affine_matrix(aligner.last_step_matrix, self.model.out_stride)[None]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    if has_gain:
                        s_in = stack_t.unsqueeze(0)
                        b_in = torch.cat((s_in, local_gain_view(s_in, self.contrast_gain)), dim=0)
                        prev_s = torch.cat((state, state_g), dim=0) if (state is not None and state_g is not None) else None
                        prev_p = torch.cat((probs, probs_g), dim=0) if (probs is not None and probs_g is not None) else None
                        step_b = np.concatenate((step_m, step_m), axis=0) if prev_s is not None else None
                        pred_b, next_s, next_p = self.model.forward_step(
                            b_in,
                            prev_state=prev_s,
                            prev_probs=prev_p,
                            step_matrices_b23=step_b,
                            base_grid_hw3=s2_grid,
                        )
                        state, state_g = next_s[0:1], next_s[1:2]
                        probs, probs_g = next_p[0:1], next_p[1:2]
                        pred_f = fuse_center_maps([pred_b[0:1].float(), pred_b[1:2].float()])[0]
                    else:
                        pred_map, state, probs = self.model.forward_step(
                            stack_t.unsqueeze(0),
                            prev_state=state,
                            prev_probs=probs,
                            step_matrices_b23=step_m if state is not None else None,
                            base_grid_hw3=s2_grid,
                        )
                        pred_f = pred_map.float()[0]

                boxes, scores = decode_rot_center_map(
                    self.model.base,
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
                        model=self.model.base,  # type: ignore[arg-type]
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
