"""Differentiable PyTorch GPU Microwave Photonics (MWP) & MAPS degradation layers.

Provides fast, differentiable slow-time azimuth-domain physical impairments that
run directly on PyTorch CUDA/CPU tensors during training (online domain
randomization) and end-to-end radar/photonics co-design without offline caches:
1. ``DifferentiableMWPLayer``: Lorentzian laser phase noise (Wiener process),
   MZM sinusoidal transfer nonlinearity, and receiver shot/thermal noise in the
   coherent azimuth frequency/slow-time domain.
2. ``DifferentiableMAPSLayer``: multi-aperture inter-channel amplitude & phase
   mismatch plus periodic M-1 azimuth ghost replicas for moving targets.
3. ``DifferentiableMWPMAPSLayer``: unified online physical augmentation module.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn


class DifferentiableMWPLayer(nn.Module):
    """Differentiable slow-time coherent Microwave Photonics link impairment layer.

    Operates on ``(B, C, H, W)`` nonnegative intensity tensors in ``[0, 1]`` by
    transforming amplitude along the azimuth axis (width ``W``) into slow-time
    pulses via ``torch.fft.fft``, injecting laser Wiener phase noise, MZM
    sinusoidal compression, and receiver noise, then reconstructing via ``ifft``.
    """

    def __init__(
        self,
        prf_hz: float = 1000.0,
        oversample_factor: float = 128.0,
        mzm_mod_index: float = 0.35,
        mzm_bias_drift_rad: float = 0.02,
        thermal_noise_std: float = 1.5e-3,
    ) -> None:
        super().__init__()
        self.prf_hz = float(prf_hz)
        self.sample_rate_hz = float(prf_hz) * float(oversample_factor)
        self.mzm_mod_index = float(mzm_mod_index)
        self.mzm_bias_drift_rad = float(mzm_bias_drift_rad)
        self.thermal_noise_std = float(thermal_noise_std)

    def forward(
        self,
        frames_bchw: torch.Tensor,
        linewidth_hz: float | torch.Tensor = 1000.0,
        *,
        include_mzm: bool = True,
        include_noise: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Apply coherent slow-time MWP degradation while preserving autograd flow."""
        orig_dtype = frames_bchw.dtype
        x = frames_bchw.float().clamp(0.0, 1.0)
        b, c, h, w = x.shape

        lw = (
            linewidth_hz.to(device=x.device, dtype=torch.float32).view(-1, 1, 1, 1)
            if isinstance(linewidth_hz, torch.Tensor)
            else torch.full((b, 1, 1, 1), float(linewidth_hz), device=x.device, dtype=torch.float32)
        )
        if float(lw.max().item()) <= 0.0 and not include_mzm and not include_noise:
            return frames_bchw, {"mwp_evm_rms": 0.0}

        # Complex terrain speckle field -> slow-time azimuth pulses via FFT along azimuth (dim=-1)
        amp = torch.sqrt(x + 1e-6)
        terrain_phase = (torch.rand((b, c, h, w), device=x.device, dtype=torch.float32) * 2.0 - 1.0) * math.pi
        scene_iq = torch.complex(amp * torch.cos(terrain_phase), amp * torch.sin(terrain_phase))
        iq_clean = torch.fft.fft(scene_iq, dim=-1)
        iq = iq_clean

        # 1. Electro-optic MZM sinusoidal nonlinearity around quadrature bias
        if include_mzm and self.mzm_mod_index > 0.0:
            scale = iq.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
            iq_n = iq / scale
            m_idx = self.mzm_mod_index
            bias = self.mzm_bias_drift_rad
            re_nl = (torch.sin(m_idx * iq_n.real + bias) - math.sin(bias)) / max(m_idx * math.cos(bias), 1e-4)
            im_nl = (torch.sin(m_idx * iq_n.imag + bias) - math.sin(bias)) / max(m_idx * math.cos(bias), 1e-4)
            iq = torch.complex(re_nl, im_nl) * scale

        # 2. Lorentzian laser phase noise: Wiener process variance = 2 * pi * delta_nu / sample_rate_hz
        dt = 1.0 / max(self.sample_rate_hz, 1.0)
        step_std = torch.sqrt((2.0 * math.pi * lw.clamp_min(0.0) * dt).clamp_min(0.0))
        dphi = torch.randn((b, c, h, w), device=x.device, dtype=torch.float32) * step_std
        phi = torch.cumsum(dphi, dim=-1)
        iq = iq * torch.complex(torch.cos(phi), torch.sin(phi))

        # 3. Complex receiver thermal + shot noise in pulse domain
        if include_noise and self.thermal_noise_std > 0.0:
            sig_rms = iq.abs().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-4)
            n_std = sig_rms * self.thermal_noise_std * 2.0
            noise = torch.complex(
                torch.randn_like(iq.real) * n_std,
                torch.randn_like(iq.imag) * n_std,
            )
            iq = iq + noise

        # Compute EVM before reconstruction
        num = (iq - iq_clean).abs().pow(2).mean()
        den = iq_clean.abs().pow(2).mean().clamp_min(1e-8)
        evm_rms = float(torch.sqrt(num / den).detach().item())

        # Reconstruct image intensity via inverse azimuth FFT
        recon_amp = torch.fft.ifft(iq, dim=-1).abs()
        # Preserve global energy scale so mean brightness matches clean input
        clean_mean = amp.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        recon_mean = recon_amp.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        recon_amp = recon_amp * (clean_mean / recon_mean)
        out = (recon_amp * recon_amp).clamp(0.0, 1.0).to(orig_dtype)
        return out, {"mwp_evm_rms": evm_rms}


class DifferentiableMAPSLayer(nn.Module):
    """Differentiable Ka-band MAPS multi-aperture mismatch & azimuth ghost layer.

    Simulates residual uncalibrated inter-channel amplitude/phase errors across
    ``M`` azimuth receive channels (producing azimuth ambiguity sidelobes at
    ``±W/M`` offsets) while remaining 100% differentiable in PyTorch.
    """

    def __init__(self, num_channels: int = 3) -> None:
        super().__init__()
        self.num_channels = max(2, int(num_channels))

    def forward(
        self,
        frames_bchw: torch.Tensor,
        phase_err_std_rad: float = 0.45,
        amp_err_std: float = 0.06,
    ) -> torch.Tensor:
        orig_dtype = frames_bchw.dtype
        x = frames_bchw.float().clamp(0.0, 1.0)
        b, c, h, w = x.shape
        if phase_err_std_rad <= 0.0 and amp_err_std <= 0.0:
            return frames_bchw

        m = self.num_channels
        # Sample per-batch complex inter-channel mismatch vector e_k = (1 + dg_k) * exp(j * dp_k)
        dg = torch.randn((b, m), device=x.device, dtype=torch.float32) * float(amp_err_std)
        dp = torch.randn((b, m), device=x.device, dtype=torch.float32) * float(phase_err_std_rad)
        dg[:, 0] = 0.0
        dp[:, 0] = 0.0
        err_c = torch.complex((1.0 + dg) * torch.cos(dp), (1.0 + dg) * torch.sin(dp))  # (B, M)

        # DFT of channel mismatch yields mainlobe gain c_0 and M-1 periodic azimuth ghost weights c_r
        ghost_w = torch.fft.fft(err_c, dim=-1) / float(m)  # (B, M)
        amp = torch.sqrt(x + 1e-6).to(torch.complex64)

        acc = amp * ghost_w[:, 0].view(b, 1, 1, 1)
        for r in range(1, m):
            shift_px = int(round(r * w / float(m)))
            acc = acc + torch.roll(amp, shifts=shift_px, dims=-1) * ghost_w[:, r].view(b, 1, 1, 1)

        out = acc.abs().pow(2)
        # Preserve overall mean intensity
        in_mean = x.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        out_mean = out.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        out = (out * (in_mean / out_mean)).clamp(0.0, 1.0).to(orig_dtype)
        return out


class DifferentiableMWPMAPSLayer(nn.Module):
    """Combined online GPU physical domain randomization (MWP + MAPS)."""

    def __init__(self, prf_hz: float = 1000.0, num_channels: int = 3) -> None:
        super().__init__()
        self.mwp = DifferentiableMWPLayer(prf_hz=prf_hz)
        self.maps = DifferentiableMAPSLayer(num_channels=num_channels)

    def forward(
        self,
        frames_bchw: torch.Tensor,
        *,
        linewidth_hz: float | torch.Tensor = 0.0,
        maps_phase_err_rad: float = 0.0,
        maps_amp_err: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        y = frames_bchw
        info: Dict[str, float] = {"mwp_evm_rms": 0.0}
        if maps_phase_err_rad > 0.0 or maps_amp_err > 0.0:
            y = self.maps(y, phase_err_std_rad=maps_phase_err_rad, amp_err_std=maps_amp_err)
        has_lw = (
            float(linewidth_hz.max().item()) > 0.0
            if isinstance(linewidth_hz, torch.Tensor)
            else float(linewidth_hz) > 0.0
        )
        if has_lw:
            y, mwp_info = self.mwp(y, linewidth_hz=linewidth_hz)
            info.update(mwp_info)
        return y, info
