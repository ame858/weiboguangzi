"""Ka-band Multi-Aperture / Azimuth Multi-Channel SAR (MAPS) reconstruction,
channel calibration, and moving-target ghost suppression module.

Implements Phase 2 (P2) of the Ka-band Microwave Photonic Video-SAR pipeline:
1. Non-uniform azimuth multi-channel forward sampling model (sub-Nyquist PRF per
   aperture with physical phase-center displacements) & Krieger/Gebert/Moreira
   reconstruction matrix with regularized DoA SNR-vs-AASR tradeoff control.
2. Inter-channel mismatch injection & blind calibration:
   - Amplitude balancing & sub-bin range time-delay estimation via cross-spectrum
     / FFT correlation.
   - Inter-channel phase error estimation via **MNIS** (Maximum Normalized Image
     Sharpness, IEEE TGRS 2022) and **Image-Domain Minimum L1-Norm** (IEEE TGRS 2022).
3. Moving-target radial-velocity phase mismatch & azimuth ghost physics:
   - Moving targets inject ``exp(j * 2*pi * delta_f_v * dt_m)`` across channels,
     causing M-1 periodic azimuth ghost replicas under stationary MAPS inversion.
   - Adaptive multi-band / periodic ghost suppression eliminates moving-target
     azimuth ghost replicas while leaving stationary ground clutter and moving
     shadows intact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from videosar.config import MAPSConfig, RadarConfig
from videosar.mwp import MicrowavePhotonicsChannel

SPEED_OF_LIGHT_MPS = 299792458.0


@dataclass
class ChannelErrors:
    """Per-channel complex mismatch vector across ``M`` MAPS apertures."""

    amplitude_gains: np.ndarray        # (M,) multiplicative gain, ch0 = 1.0
    phase_errors_rad: np.ndarray       # (M,) phase offset (rad), ch0 = 0.0
    delay_errors_bins: np.ndarray      # (M,) range time-delay offset (bins), ch0 = 0.0


@dataclass
class MovingScattererComponent:
    """Focused moving-target body scatterer whose radial velocity induces MAPS ghosts."""

    iq_field: np.ndarray               # (H, W) complex scatterer field at physical image grid
    radial_velocity_mps: float         # Radial velocity v_r (m/s) -> ATI phase mismatch
    track_id: int = -1


@dataclass
class CalibrationResult:
    """Diagnostics and estimated parameters returned by MAPS channel calibration."""

    method: str
    estimated_gains: np.ndarray
    estimated_phases_rad: np.ndarray
    estimated_delays_bins: np.ndarray
    sharpness_before: float
    sharpness_after: float
    l1_norm_before: float
    l1_norm_after: float


def compute_normalized_sharpness(complex_img: np.ndarray) -> float:
    """Normalized Image Sharpness (NIS): ``sum(|I|^4) / (sum(|I|^2)^2 / N)`` (higher = sharper)."""
    power = np.abs(complex_img).astype(np.float64) ** 2
    total_p = float(np.sum(power))
    if total_p <= 1e-24:
        return 0.0
    n_pix = float(power.size)
    return float(n_pix * np.sum(power * power) / (total_p * total_p))


def compute_normalized_l1(complex_img: np.ndarray) -> float:
    """Normalized Image L1-norm: ``sum(|I|) / (sqrt(N) * ||I||_2)`` (lower = sparser/less ghosted)."""
    mag = np.abs(complex_img).astype(np.float64)
    l2 = float(np.sqrt(np.sum(mag * mag)))
    if l2 <= 1e-24:
        return 0.0
    return float(np.sum(mag) / (math.sqrt(float(mag.size)) * l2))


def _fractional_range_shift(arr: np.ndarray, shift_bins: float) -> np.ndarray:
    """Shift a complex signal along range (axis=-2) by ``shift_bins`` via Fourier phase ramp."""
    if abs(shift_bins) < 1e-9:
        return arr
    n_rng = arr.shape[-2]
    freqs = np.fft.fftfreq(n_rng)
    phase = np.exp(-1j * 2.0 * np.pi * freqs * float(shift_bins))
    # Reshape phase to broadcast onto axis -2 regardless of leading dims
    shape = [1] * arr.ndim
    shape[-2] = n_rng
    spec = np.fft.fft(arr, axis=-2)
    return np.fft.ifft(spec * phase.reshape(shape), axis=-2)


def _pad_azimuth_to_multiple(arr: np.ndarray, m_ch: int) -> Tuple[np.ndarray, int]:
    """Pad azimuth axis (-1) periodically to the next even multiple of ``m_ch``.

    Keeping ``N_full`` even ensures exact DFT periodicity of the azimuth matched-filter
    chirp ``exp(+j * pi * k^2 / N_full)`` without Nyquist sign discontinuities.
    """
    w = arr.shape[-1]
    step = m_ch if (m_ch % 2 == 0) else (2 * m_ch)
    rem = w % step
    if rem == 0:
        return arr, w
    pad = step - rem
    pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad)]
    return np.pad(arr, pad_spec, mode="wrap"), w


def _azimuth_chirp_spec(n_full: int) -> np.ndarray:
    """Azimuth unfocused chirp dispersion kernel ``H_az(k)`` (amplitude 1)."""
    k = np.fft.fftfreq(n_full, d=1.0) * float(n_full)
    return np.exp(1j * np.pi * (k * k) / float(n_full))


def _azimuth_beam_pattern(n_full: int) -> Tuple[np.ndarray, np.ndarray]:
    """Normalized SAR azimuth antenna Doppler pattern & out-of-band guard mask.

    Models realistic ~1.25x azimuth oversampling (passband within |f| <= 0.36 Fs,
    smooth cosine taper to 0.43 Fs, and stopband/guard band |f| > 0.43 Fs).
    """
    f = np.abs(np.fft.fftfreq(n_full))
    beam = np.where(
        f <= 0.36,
        1.0,
        np.where(f <= 0.43, 0.5 * (1.0 + np.cos(np.pi * (f - 0.36) / 0.07)), 0.02),
    )
    oob_mask = f > 0.435
    return beam, oob_mask


class MAPSProcessor:
    """Ka-band MAPS multi-aperture sampling, calibration, reconstruction & ghost suppression."""

    def __init__(
        self,
        maps_cfg: MAPSConfig,
        radar_cfg: RadarConfig | None = None,
    ) -> None:
        maps_cfg.validate()
        self.maps_cfg = maps_cfg
        self.radar_cfg = radar_cfg or RadarConfig()
        self.wavelength_m = SPEED_OF_LIGHT_MPS / max(self.radar_cfg.carrier_freq_hz, 1.0)

    def effective_time_offsets_s(self) -> np.ndarray:
        """Slow-time offsets ``dt_m`` (seconds) of the ``M`` receive phase centers."""
        m_ch = self.maps_cfg.num_channels
        fs_full = m_ch * self.maps_cfg.prf_per_channel_hz
        dt_full = 1.0 / fs_full
        eta = float(self.maps_cfg.nonuniformity_ratio)
        if abs(eta) < 1e-12:
            return np.arange(m_ch, dtype=np.float64) * dt_full

        # Deterministic asymmetric non-uniform displacement bounded below +-0.45*dt_full
        idx = np.arange(m_ch, dtype=np.float64)
        if m_ch == 2:
            pert = np.array([0.0, 1.0], dtype=np.float64)
        else:
            # Alternating asymmetric displacements anchored at channel 0
            raw = np.array([((-1.0) ** (k + 1)) * (1.0 - 0.15 * k) for k in range(m_ch)], dtype=np.float64)
            raw[0] = 0.0
            pert = raw / max(float(np.max(np.abs(raw))), 1e-9)
        return (idx + eta * pert) * dt_full

    def effective_positions_m(self) -> np.ndarray:
        """Effective along-track two-way phase center positions (meters) relative to ch0."""
        return 2.0 * self.radar_cfg.platform_speed_mps * self.effective_time_offsets_s()

    def build_system_and_filters(
        self,
        n_sub: int,
        reg_gamma: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Construct exact ``H(b)`` and regularized reconstruction ``P(b)``.

        Args:
            n_sub: Slow-time samples per channel (full azimuth size = ``M * n_sub``).
            reg_gamma: Optional Tikhonov regularization parameter overriding config.

        Returns:
            ``(H, P)`` where ``H`` has shape ``(M, M, n_sub)`` with axes
            ``(channel, subband, base_bin)`` and ``P`` has shape ``(M, M, n_sub)``
            with axes ``(subband, channel, base_bin)``.
        """
        m_ch = self.maps_cfg.num_channels
        n_full = m_ch * n_sub
        fs_full = m_ch * self.maps_cfg.prf_per_channel_hz
        freqs_full = np.fft.fftfreq(n_full, d=1.0 / fs_full)
        dt = self.effective_time_offsets_s()  # (M,)

        # Fold full DFT frequencies [b + q * n_sub] into (M subbands, n_sub base bins)
        q_idx = np.arange(m_ch, dtype=np.int64)[:, None]
        b_idx = np.arange(n_sub, dtype=np.int64)[None, :]
        f_qb = freqs_full[b_idx + q_idx * n_sub]  # (M_subband, n_sub)

        # H[m, q, b] = (1/M) * exp(+j * 2*pi * f_{b + q*N_sub} * dt_m)
        phase = 2.0 * np.pi * dt[:, None, None] * f_qb[None, :, :]
        h_mat = (1.0 / float(m_ch)) * np.exp(1j * phase)  # (M_ch, M_subband, n_sub)

        gamma = float(self.maps_cfg.reg_gamma if reg_gamma is None else reg_gamma)
        # Reorder to (n_sub, M_ch, M_subband) for batched inversion
        h_batched = np.moveaxis(h_mat, -1, 0)  # (B, M, Q)
        hh = np.matmul(np.conj(np.swapaxes(h_batched, -1, -2)), h_batched)  # (B, Q, Q)
        if gamma > 0.0:
            # Scale gamma by 1/M^2 so reg_gamma is invariant to channel count M
            eye = (gamma / float(m_ch * m_ch)) * np.eye(m_ch, dtype=np.complex128)[None, :, :]
            hh_reg = hh + eye
        else:
            hh_reg = hh + 1e-12 * np.eye(m_ch, dtype=np.complex128)[None, :, :]
        rhs = np.conj(np.swapaxes(h_batched, -1, -2))  # (B, Q, M)
        p_batched = np.linalg.solve(hh_reg, rhs)        # (B, Q, M)
        p_mat = np.moveaxis(p_batched, 0, -1)           # (M_subband, M_ch, n_sub)
        return h_mat, p_mat

    def compute_system_metrics(
        self,
        n_sub: int = 86,
        residual_gains: Optional[np.ndarray] = None,
        residual_phases_rad: Optional[np.ndarray] = None,
        radial_velocity_mps: float = 0.0,
        reg_gamma: float | None = None,
    ) -> Dict[str, float]:
        """Compute condition number, SNR scaling loss (dB), and exact AASR (dB)."""
        m_ch = self.maps_cfg.num_channels
        h_true, p_nom = self.build_system_and_filters(n_sub=n_sub, reg_gamma=reg_gamma)

        # Batched matrices (B, M, M)
        h_b = np.moveaxis(h_true, -1, 0).copy()
        p_b = np.moveaxis(p_nom, -1, 0).copy()

        # Apply residual channel amplitude/phase mismatch to true forward path
        ch_vec = np.ones(m_ch, dtype=np.complex128)
        if residual_gains is not None:
            ch_vec *= np.asarray(residual_gains, dtype=np.float64)
        if residual_phases_rad is not None:
            ch_vec *= np.exp(1j * np.asarray(residual_phases_rad, dtype=np.float64))
        if abs(radial_velocity_mps) > 1e-9:
            df_v = -2.0 * float(radial_velocity_mps) / max(self.wavelength_m, 1e-6)
            dt = self.effective_time_offsets_s()
            ch_vec *= np.exp(1j * 2.0 * np.pi * df_v * dt)

        h_eff = h_b * ch_vec[None, :, None]
        g_eff = np.matmul(p_b, h_eff)  # (B, Q_out, Q_in)

        diag_idx = np.arange(m_ch)
        sig_power = float(np.sum(np.abs(g_eff[:, diag_idx, diag_idx]) ** 2))
        total_power = float(np.sum(np.abs(g_eff) ** 2))
        amb_power = max(total_power - sig_power, 1e-24)
        aasr_linear = amb_power / max(sig_power, 1e-24)
        aasr_db = 10.0 * math.log10(max(aasr_linear, 1e-18))

        # Noise amplification factor relative to uniform sampling (1.0 when uniform)
        noise_scale = float(np.mean(np.sum(np.abs(p_b) ** 2, axis=(-1, -2))) / float(m_ch * m_ch))
        snr_loss_db = 10.0 * math.log10(max(noise_scale, 1e-12))

        conds = np.linalg.cond(h_b)
        return {
            "condition_number_mean": float(np.mean(conds)),
            "condition_number_max": float(np.max(conds)),
            "snr_scaling_factor": noise_scale,
            "snr_loss_db": snr_loss_db,
            "aasr_db": aasr_db,
        }

    def sample_channel_errors(
        self,
        rng: np.random.Generator,
        scale: float = 1.0,
    ) -> ChannelErrors:
        """Draw reproducible channel gain, phase, and range-delay errors (channel 0 = reference)."""
        m_ch = self.maps_cfg.num_channels
        gains = np.ones(m_ch, dtype=np.float64)
        phases = np.zeros(m_ch, dtype=np.float64)
        delays = np.zeros(m_ch, dtype=np.float64)
        if m_ch > 1 and scale > 0.0:
            gains[1:] = np.clip(
                1.0 + rng.normal(0.0, self.maps_cfg.amplitude_error_std * scale, size=m_ch - 1),
                0.55,
                1.65,
            )
            phases[1:] = np.clip(
                rng.normal(0.0, self.maps_cfg.phase_error_std_rad * scale, size=m_ch - 1),
                -2.6,
                2.6,
            )
            delays[1:] = np.clip(
                rng.normal(0.0, self.maps_cfg.delay_error_std_bins * scale, size=m_ch - 1),
                -1.8,
                1.8,
            )
        return ChannelErrors(
            amplitude_gains=gains,
            phase_errors_rad=phases,
            delay_errors_bins=delays,
        )

    def _split_and_sample_stationary(
        self,
        scene_iq: np.ndarray,
        h_mat: np.ndarray,
        apply_beam: bool = True,
    ) -> np.ndarray:
        """Disperse scene with azimuth chirp (+ antenna beam) and sample into ``(M, H, N_sub)``."""
        m_ch, _, n_sub = h_mat.shape
        n_full = m_ch * n_sub
        chirp = _azimuth_chirp_spec(n_full)
        x_full = np.fft.fft(scene_iq, axis=-1) * chirp[None, :]  # unfocused slow-time Doppler spec
        if apply_beam:
            beam, _ = _azimuth_beam_pattern(n_full)
            x_full = x_full * beam[None, :]
        x_sub = x_full.reshape(scene_iq.shape[0], m_ch, n_sub)    # (H, Q, B)
        # Y[m, r, b] = sum_q H[m, q, b] * X[r, q, b]
        return np.einsum("mqb,rqb->mrb", h_mat, x_sub)

    def forward_multichannel(
        self,
        scene_stationary_iq: np.ndarray,
        moving_components: Sequence[MovingScattererComponent] = (),
        errors: ChannelErrors | None = None,
        channel_noise_std: float = 0.0,
        mwp_channel: MicrowavePhotonicsChannel | None = None,
        rng: np.random.Generator | None = None,
    ) -> Tuple[np.ndarray, int, Dict[str, float]]:
        """Generate multi-channel MAPS sub-sampled Doppler echoes ``(M, H, N_sub)``.

        Stationary ground clutter & moving shadows use the stationary MAPS manifold,
        while each moving vehicle body scatterer injects its radial-velocity ATI phase
        mismatch across channels, physically generating M-1 azimuth ghosts upon
        stationary reconstruction.
        """
        m_ch = self.maps_cfg.num_channels
        padded_stat, orig_w = _pad_azimuth_to_multiple(
            np.asarray(scene_stationary_iq, dtype=np.complex128), m_ch
        )
        n_full = padded_stat.shape[-1]
        n_sub = n_full // m_ch
        h_mat, _ = self.build_system_and_filters(n_sub=n_sub)
        dt = self.effective_time_offsets_s()

        # 1. Stationary clutter + shadow echo (v_r = 0)
        y_spec = self._split_and_sample_stationary(padded_stat, h_mat)  # (M, H, n_sub)

        # 2. Superimpose moving vehicle body scatterers with v_r ATI mismatch
        for comp in moving_components:
            padded_mv, _ = _pad_azimuth_to_multiple(
                np.asarray(comp.iq_field, dtype=np.complex128), m_ch
            )
            y_mv = self._split_and_sample_stationary(padded_mv, h_mat)
            if abs(comp.radial_velocity_mps) > 1e-9:
                df_v = -2.0 * float(comp.radial_velocity_mps) / max(self.wavelength_m, 1e-6)
                ati_phase = np.exp(1j * 2.0 * np.pi * df_v * dt)
                y_mv = y_mv * ati_phase[:, None, None]
            y_spec = y_spec + y_mv

        # Convert channel spectra to channel slow-time waveforms (M, H, n_sub)
        y_time = np.fft.ifft(y_spec, axis=-1)

        # 3. Apply inter-channel amplitude, phase, and range time-delay errors
        if errors is not None:
            for m in range(m_ch):
                g_m = float(errors.amplitude_gains[m])
                p_m = float(errors.phase_errors_rad[m])
                d_m = float(errors.delay_errors_bins[m])
                if abs(d_m) > 1e-9:
                    y_time[m] = _fractional_range_shift(y_time[m], d_m)
                y_time[m] = y_time[m] * (g_m * np.exp(1j * p_m))

        # 4. Receiver thermal noise + optional Microwave Photonics (MWP) link impairments
        gen = rng if rng is not None else np.random.default_rng(0)
        mwp_evms: List[float] = []
        if channel_noise_std > 0.0:
            noise = (
                gen.normal(0.0, channel_noise_std / math.sqrt(2.0), size=y_time.shape)
                + 1j * gen.normal(0.0, channel_noise_std / math.sqrt(2.0), size=y_time.shape)
            )
            y_time = y_time + noise

        if mwp_channel is not None and mwp_channel.config.enabled:
            for m in range(m_ch):
                y_time[m], diag = mwp_channel.apply(y_time[m], rng=gen)
                mwp_evms.append(float(diag["evm_rms"]))

        y_out_spec = np.fft.fft(y_time, axis=-1)
        info = {
            "mwp_mean_evm_rms": float(np.mean(mwp_evms)) if mwp_evms else 0.0,
            "n_sub": float(n_sub),
            "n_full": float(n_full),
        }
        return y_out_spec, orig_w, info

    def apply_calibration_correction(
        self,
        y_spec: np.ndarray,
        gains: np.ndarray,
        phases_rad: np.ndarray,
        delays_bins: np.ndarray,
    ) -> np.ndarray:
        """Compensate estimated channel amplitude, phase, and range-delay errors."""
        out = np.asarray(y_spec, dtype=np.complex128).copy()
        m_ch = out.shape[0]
        for m in range(m_ch):
            inv_gain = 1.0 / max(float(gains[m]), 1e-4)
            inv_phase = np.exp(-1j * float(phases_rad[m]))
            out[m] = out[m] * (inv_gain * inv_phase)
            if abs(float(delays_bins[m])) > 1e-7:
                y_t = np.fft.ifft(out[m], axis=-1)
                y_t = _fractional_range_shift(y_t, -float(delays_bins[m]))
                out[m] = np.fft.fft(y_t, axis=-1)
        return out

    def estimate_amplitude_and_delay(self, y_spec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate channel amplitude ratios and 16x sub-bin range-delay errors vs ch0."""
        m_ch = y_spec.shape[0]
        gains = np.ones(m_ch, dtype=np.float64)
        delays = np.zeros(m_ch, dtype=np.float64)

        y_time = np.fft.ifft(y_spec, axis=-1)  # (M, H, N_sub)
        ref_rms = float(np.sqrt(np.mean(np.abs(y_time[0]) ** 2)) + 1e-12)
        ref_r_fft = np.fft.fft(np.abs(y_time[0]), axis=-2)

        n_rng = y_time.shape[1]
        up = 16
        n_up = n_rng * up
        for m in range(1, m_ch):
            ch_rms = float(np.sqrt(np.mean(np.abs(y_time[m]) ** 2)) + 1e-12)
            gains[m] = float(np.clip(ch_rms / ref_rms, 0.5, 1.8))

            # Upsampled (16x) FFT cross-correlation of range envelopes for sub-bin delay
            cur_r_fft = np.fft.fft(np.abs(y_time[m]), axis=-2)
            xcorr_spec = np.sum(cur_r_fft * np.conj(ref_r_fft), axis=-1)  # (n_rng,)
            up_spec = np.zeros(n_up, dtype=np.complex128)
            half = n_rng // 2
            up_spec[:half] = xcorr_spec[:half]
            up_spec[n_up - (n_rng - half) :] = xcorr_spec[half:]
            xcorr_up = np.real(np.fft.ifft(up_spec))
            k0 = int(np.argmax(xcorr_up))
            signed_shift = (k0 if k0 <= n_up // 2 else k0 - n_up) / float(up)
            if abs(signed_shift) <= 3.0:
                delays[m] = float(signed_shift)
        return gains, delays

    def _reconstruct_from_spec(
        self,
        y_spec: np.ndarray,
        p_mat: np.ndarray,
    ) -> np.ndarray:
        """Reconstruct & azimuth-compress 2D complex image ``(H, M * N_sub)``."""
        m_ch, n_rng, n_sub = y_spec.shape
        n_full = m_ch * n_sub
        x_rec = np.einsum("qmb,mrb->rqb", p_mat, y_spec)  # (H, Q, B)
        x_flat = x_rec.reshape(n_rng, n_full) * np.conj(_azimuth_chirp_spec(n_full))[None, :]
        return np.fft.ifft(x_flat, axis=-1)

    def _calibrate_blind_joint(
        self,
        y_spec: np.ndarray,
        objective: str,
        p_mat: np.ndarray,
        warm_start: ChannelErrors | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint blind calibration of channel gains, delays, and phases.

        Uses out-of-band Doppler guard energy (channel inconsistency minimization)
        regularized with image-domain sharpness (``mnis``) or L1 sparsity (``l1``),
        followed by multi-dimensional Powell refinement to escape coordinate valleys.
        """
        m_ch, n_rng, n_sub = y_spec.shape
        n_full = m_ch * n_sub
        gains = np.ones(m_ch, dtype=np.float64)
        phases = np.zeros(m_ch, dtype=np.float64)
        delays = np.zeros(m_ch, dtype=np.float64)
        if m_ch <= 1:
            return gains, phases, delays

        # Initial gain balance via RMS power
        ref_rms = float(np.sqrt(np.mean(np.abs(y_spec[0]) ** 2)) + 1e-12)
        for m in range(1, m_ch):
            ch_rms = float(np.sqrt(np.mean(np.abs(y_spec[m]) ** 2)) + 1e-12)
            gains[m] = float(np.clip(ch_rms / ref_rms, 0.5, 1.8))
        y_g = y_spec / gains[:, None, None]

        # Select contiguous range strip centered around peak row energy for fast FFT range shift
        row_energy = np.sum(np.abs(y_g) ** 2, axis=(0, 2))
        strip_len = min(n_rng, 48)
        best_r = int(np.argmax(row_energy))
        r_start = max(0, min(n_rng - strip_len, best_r - strip_len // 2))
        y_strip = y_g[:, r_start : r_start + strip_len, :]

        # Sub-pixel range cross-correlation for initial delay guess
        y_t_strip = np.fft.ifft(y_strip, axis=-1)
        ref_r_fft = np.fft.fft(np.abs(y_t_strip[0]), axis=-2)
        up = 16
        n_up = strip_len * up
        for m in range(1, m_ch):
            cur_r_fft = np.fft.fft(np.abs(y_t_strip[m]), axis=-2)
            xcorr_spec = np.sum(cur_r_fft * np.conj(ref_r_fft), axis=-1)
            up_spec = np.zeros(n_up, dtype=np.complex128)
            half = strip_len // 2
            up_spec[:half] = xcorr_spec[:half]
            up_spec[n_up - (strip_len - half) :] = xcorr_spec[half:]
            xcorr_up = np.real(np.fft.ifft(up_spec))
            k0 = int(np.argmax(xcorr_up))
            shift_init = (k0 if k0 <= n_up // 2 else k0 - n_up) / float(up)
            if abs(shift_init) <= 2.5:
                delays[m] = float(shift_init)

        # Precompute range-frequency transform of strip for instant delay shifting
        y_rf_strip = np.fft.fft(y_t_strip, axis=-2)  # (M, strip_len, n_sub)
        freqs_r = np.fft.fftfreq(strip_len)[None, :, None]
        _, oob_mask = _azimuth_beam_pattern(n_full)
        chirp_c = np.conj(_azimuth_chirp_spec(n_full))[None, :]

        def _shift_ch(m_idx: int, d_val: float, p_val: float) -> np.ndarray:
            if abs(d_val) > 1e-6:
                st = np.fft.ifft(
                    y_rf_strip[m_idx : m_idx + 1] * np.exp(1j * 2.0 * np.pi * freqs_r * float(d_val)),
                    axis=-2,
                )
                sp = np.fft.fft(st, axis=-1)[0]
            else:
                sp = y_strip[m_idx]
            return sp * np.exp(-1j * float(p_val))

        cur_strip = [_shift_ch(m, delays[m], 0.0) for m in range(m_ch)]

        def _score_strip(stack_arr: np.ndarray) -> float:
            x_rec = np.einsum("qmb,mrb->rqb", p_mat, stack_arr).reshape(strip_len, n_full)
            tot_p = float(np.sum(np.abs(x_rec) ** 2)) + 1e-12
            oob_e = float(np.sum(np.abs(x_rec[:, oob_mask]) ** 2)) / tot_p
            img = np.fft.ifft(x_rec * chirp_c, axis=-1)
            if objective == "mnis":
                # Combine guard-band ambiguity rejection with normalized sharpness
                sharp = compute_normalized_sharpness(img)
                return oob_e - 0.02 * math.log1p(max(sharp, 0.0))
            return oob_e + 0.04 * compute_normalized_l1(img)

        if warm_start is not None:
            phases = warm_start.phase_errors_rad.copy()
            delays = warm_start.delay_errors_bins.copy()
            for m in range(1, m_ch):
                cur_strip[m] = _shift_ch(m, delays[m], phases[m])
        else:
            grid = np.linspace(-np.pi, np.pi, 24, endpoint=False)
            for sweep in range(2):
                span = (np.pi / 4.0) if sweep == 0 else 0.9
                for m in range(1, m_ch):
                    if sweep == 0:
                        best_t, best_v = 0.0, 1e12
                        for t in grid:
                            cur_strip[m] = _shift_ch(m, delays[m], float(t))
                            v = _score_strip(np.stack(cur_strip, axis=0))
                            if v < best_v:
                                best_v, best_t = v, float(t)
                        phases[m] = best_t

                    def _fp(t_val: float) -> float:
                        cur_strip[m] = _shift_ch(m, delays[m], float(t_val))
                        return _score_strip(np.stack(cur_strip, axis=0))

                    r1 = minimize_scalar(
                        _fp,
                        bounds=(phases[m] - span, phases[m] + span),
                        method="bounded",
                        options={"maxiter": 14, "xatol": 5e-3},
                    )
                    phases[m] = float((r1.x + np.pi) % (2.0 * np.pi) - np.pi)

                    def _fd(d_val: float) -> float:
                        cur_strip[m] = _shift_ch(m, float(d_val), phases[m])
                        return _score_strip(np.stack(cur_strip, axis=0))

                    r2 = minimize_scalar(
                        _fd,
                        bounds=(-1.6, 1.6),
                        method="bounded",
                        options={"maxiter": 14, "xatol": 5e-3},
                    )
                    delays[m] = float(r2.x)
                    cur_strip[m] = _shift_ch(m, delays[m], phases[m])

        # Joint multi-dimensional Powell polish on (phases[1:], delays[1:])
        y_pre_d = np.stack([_shift_ch(m, delays[m], 0.0) for m in range(m_ch)], axis=0)
        def _joint_phase_obj(phi_tail: np.ndarray) -> float:
            full_phi = np.concatenate(([0.0], phi_tail))
            st = y_pre_d * np.exp(-1j * full_phi)[:, None, None]
            return _score_strip(st)

        res_p = minimize(
            _joint_phase_obj,
            x0=phases[1:].copy(),
            method="Powell",
            options={"maxiter": 25 if warm_start is not None else 55, "ftol": 1e-5, "xtol": 4e-3},
        )
        phases[1:] = ((np.asarray(res_p.x, dtype=np.float64) + np.pi) % (2.0 * np.pi)) - np.pi

        # Quick joint delay polish when not warm-started
        if warm_start is None:
            def _joint_delay_obj(d_tail: np.ndarray) -> float:
                d_full = np.concatenate(([0.0], np.clip(d_tail, -2.0, 2.0)))
                st = np.stack([_shift_ch(m, d_full[m], phases[m]) for m in range(m_ch)], axis=0)
                return _score_strip(st)

            res_d = minimize(
                _joint_delay_obj,
                x0=delays[1:].copy(),
                method="Powell",
                options={"maxiter": 35, "ftol": 1e-5, "xtol": 4e-3},
            )
            delays[1:] = np.clip(np.asarray(res_d.x, dtype=np.float64), -2.0, 2.0)

        return gains, phases, delays

    def calibrate_and_reconstruct(
        self,
        y_spec: np.ndarray,
        method: str | None = None,
        oracle_errors: ChannelErrors | None = None,
        reg_gamma: float | None = None,
        suppress_ghosts: bool | None = None,
        warm_start: ChannelErrors | None = None,
    ) -> Tuple[np.ndarray, CalibrationResult, Dict[str, float]]:
        """Calibrate MAPS channels, reconstruct full-band complex SAR image, and
        optionally suppress moving-target azimuth ghosts.
        """
        cal_method = (method or self.maps_cfg.calibration_method).lower()
        m_ch, _, n_sub = y_spec.shape
        _, p_mat = self.build_system_and_filters(n_sub=n_sub, reg_gamma=reg_gamma)

        raw_img = self._reconstruct_from_spec(y_spec, p_mat)
        sharp_before = compute_normalized_sharpness(raw_img)
        l1_before = compute_normalized_l1(raw_img)

        est_gains = np.ones(m_ch, dtype=np.float64)
        est_phases = np.zeros(m_ch, dtype=np.float64)
        est_delays = np.zeros(m_ch, dtype=np.float64)

        if cal_method == "oracle":
            if oracle_errors is not None:
                est_gains = oracle_errors.amplitude_gains.copy()
                est_phases = oracle_errors.phase_errors_rad.copy()
                est_delays = oracle_errors.delay_errors_bins.copy()
        elif cal_method in {"mnis", "l1"}:
            est_gains, est_phases, est_delays = self._calibrate_blind_joint(
                y_spec,
                objective=cal_method,
                p_mat=p_mat,
                warm_start=warm_start,
            )
        elif cal_method != "none":
            raise ValueError(f"Unsupported MAPS calibration method: {cal_method!r}")

        y_cal = self.apply_calibration_correction(y_spec, est_gains, est_phases, est_delays)
        cal_img = self._reconstruct_from_spec(y_cal, p_mat)

        do_deghost = self.maps_cfg.ghost_suppression if suppress_ghosts is None else bool(suppress_ghosts)
        ghost_diag: Dict[str, float] = {
            "ghost_clusters_detected": 0.0,
            "ghost_pixels_suppressed": 0.0,
        }
        if do_deghost:
            cal_img, ghost_diag = self.suppress_moving_target_ghosts(cal_img, y_cal=y_cal, p_mat=p_mat)

        sharp_after = compute_normalized_sharpness(cal_img)
        l1_after = compute_normalized_l1(cal_img)
        cal_res = CalibrationResult(
            method=cal_method,
            estimated_gains=est_gains,
            estimated_phases_rad=est_phases,
            estimated_delays_bins=est_delays,
            sharpness_before=sharp_before,
            sharpness_after=sharp_after,
            l1_norm_before=l1_before,
            l1_norm_after=l1_after,
        )
        return cal_img, cal_res, ghost_diag

    def suppress_moving_target_ghosts(
        self,
        cal_img: np.ndarray,
        y_cal: Optional[np.ndarray] = None,
        p_mat: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Detect & suppress moving-target ``M-1`` azimuth ghost replicas.

        Only excess bright periodic spikes separated by ``n_sub = n_full // M`` that
        simultaneously exhibit azimuth periodicity AND sparse concentration under a
        non-zero ATI Doppler velocity phase compensation are treated as moving-target
        ghosts. Dark shadows (amplitude < local median) are untouched.
        """
        m_ch = self.maps_cfg.num_channels
        n_rng, n_full = cal_img.shape
        n_sub = n_full // m_ch
        if m_ch < 2 or n_sub <= 0:
            return cal_img.copy(), {"ghost_clusters_detected": 0.0, "ghost_pixels_suppressed": 0.0}

        out = cal_img.copy()
        mag = np.abs(cal_img)

        # Robust per-range-row background statistics
        row_med = np.median(mag, axis=1, keepdims=True)
        row_mad = np.median(np.abs(mag - row_med), axis=1, keepdims=True)
        sigma = np.maximum(1.4826 * row_mad, 1e-4)
        thresh = row_med + float(self.maps_cfg.ghost_threshold_sigma) * sigma

        # Excess bright amplitude strictly above clutter threshold (dark shadows stay <= 0)
        excess = np.maximum(mag - thresh, 0.0)
        # Reshape onto (H, M_subband_slots, n_sub) to test periodic W/M sibling excess
        ex_slots = excess.reshape(n_rng, m_ch, n_sub)
        active_slots = np.sum(ex_slots > 0.0, axis=1)  # (H, n_sub): count in 0..M

        # A moving-target ghost family excites >= 2 of the M periodic W/M ambiguity slots
        periodic_bins = active_slots >= 2
        row_has_ghost = np.any(periodic_bins, axis=1)
        ghost_rows = np.flatnonzero(row_has_ghost)

        if ghost_rows.size == 0:
            return out, {"ghost_clusters_detected": 0.0, "ghost_pixels_suppressed": 0.0}

        dt = self.effective_time_offsets_s()
        dt_norm = dt - dt[0]
        h_mat, p_default = self.build_system_and_filters(n_sub=n_sub)
        if p_mat is None:
            p_mat = p_default

        clusters = 0
        suppressed_pixels = 0

        # Candidate radial-velocity phase mismatch sweep across folded channels
        df_span = float(m_ch) * self.maps_cfg.prf_per_channel_hz
        cand_df = np.linspace(-0.5 * df_span, 0.5 * df_span, 31)

        for r in ghost_rows:
            cols_base = np.flatnonzero(periodic_bins[r])
            if cols_base.size == 0:
                continue

            # Expand slightly in azimuth (+-2 px) around detected periodic slots to form ghost support
            slot_mask = np.zeros(n_full, dtype=bool)
            for b in cols_base:
                for q in range(m_ch):
                    c = q * n_sub + int(b)
                    lo = max(0, c - 2)
                    hi = min(n_full, c + 3)
                    slot_mask[lo:hi] = True

            # Only suppress bright excess pixels inside periodic ambiguity mask
            target_mask = slot_mask & (mag[r] > thresh[r, 0])
            if not np.any(target_mask):
                continue

            # Compute phase-compensated refocusing on isolated excess moving scatterer
            row_excess_iq = np.where(target_mask, out[r] * (excess[r] / np.maximum(mag[r], 1e-12)), 0.0j)
            y_excess = self._split_and_sample_stationary(
                row_excess_iq[None, :], h_mat, apply_beam=False
            )  # (M, 1, n_sub)

            orig_sharp = compute_normalized_sharpness(row_excess_iq[None, :])
            best_sharp = orig_sharp
            best_df = 0.0
            best_img = row_excess_iq
            for df_v in cand_df:
                if abs(df_v) < 1.0:
                    continue
                comp = np.exp(-1j * 2.0 * np.pi * df_v * dt_norm)[:, None, None]
                cand_row = self._reconstruct_from_spec(y_excess * comp, p_mat)[0]
                s_val = compute_normalized_sharpness(cand_row[None, :])
                if s_val > best_sharp:
                    best_sharp = s_val
                    best_df = float(df_v)
                    best_img = cand_row

            # Replace periodic ghost replicas while clamping residual ghosts to local clutter floor
            if abs(best_df) > 1.0 and best_sharp > orig_sharp * 1.10:
                bg_row = out[r] - row_excess_iq
                # Keep only the primary refocused peak (suppress secondary residual sidelobes)
                best_mag = np.abs(best_img)
                peak_val = float(np.max(best_mag))
                # Preserve peak above half-max and blend rest cleanly to stationary background
                keep_peak = best_mag >= (0.35 * peak_val)
                cleaned_excess = np.where(keep_peak, best_img * 0.65, 0.0j)
                out[r] = bg_row + cleaned_excess
                clusters += 1
                suppressed_pixels += int(np.sum(target_mask))

        return out, {
            "ghost_clusters_detected": float(clusters),
            "ghost_pixels_suppressed": float(suppressed_pixels),
        }


def analyze_point_target_maps(
    maps_cfg: MAPSConfig,
    radar_cfg: RadarConfig | None = None,
    n_rng: int = 128,
    n_az: int = 258,
    radial_velocity_mps: float = 0.0,
    channel_errors: ChannelErrors | None = None,
    calibration_method: str = "none",
    suppress_ghosts: bool = False,
    noise_std: float = 1e-3,
    seed: int = 7,
) -> Dict[str, float]:
    """Run controlled MAPS point-target evaluation measuring PSLR, ISLR, GSSR, and calibration error."""
    proc = MAPSProcessor(maps_cfg, radar_cfg)
    m_ch = maps_cfg.num_channels
    rng = np.random.default_rng(seed)

    r0 = n_rng // 2
    a0 = n_az // 2
    # Bandlimited focused Ka-band SAR point scatterer PSF (finite Doppler beamwidth)
    yy, xx = np.mgrid[0:n_rng, 0:n_az].astype(np.float64)
    psf = np.exp(-0.5 * (((yy - r0) / 0.85) ** 2 + ((xx - a0) / 1.65) ** 2))
    psf = psf / max(float(np.max(psf)), 1e-12)

    scene_stat = np.zeros((n_rng, n_az), dtype=np.complex128)
    moving_comps: List[MovingScattererComponent] = []

    if abs(radial_velocity_mps) <= 1e-9:
        scene_stat = psf.astype(np.complex128)
    else:
        moving_comps.append(
            MovingScattererComponent(iq_field=psf.astype(np.complex128), radial_velocity_mps=radial_velocity_mps)
        )

    y_spec, orig_w, _ = proc.forward_multichannel(
        scene_stat,
        moving_components=moving_comps,
        errors=channel_errors,
        channel_noise_std=noise_std,
        rng=rng,
    )
    img, cal_res, g_diag = proc.calibrate_and_reconstruct(
        y_spec,
        method=calibration_method,
        oracle_errors=channel_errors,
        suppress_ghosts=suppress_ghosts,
    )
    img = img[:, :orig_w]
    n_sub = orig_w // m_ch

    profile = np.abs(img[r0, :])
    peak_idx = int(np.argmax(profile))
    peak_val = max(float(profile[peak_idx]), 1e-12)

    # Periodic ghost power at +- q * n_sub away from true/dominant peak
    ghost_peaks: List[float] = []
    for q in range(1, m_ch):
        g_center = (a0 + q * n_sub) % orig_w
        lo = max(0, g_center - 5)
        hi = min(orig_w, g_center + 6)
        if lo < hi:
            if not (lo <= peak_idx < hi):
                ghost_peaks.append(float(np.max(profile[lo:hi])))
    max_ghost = max(ghost_peaks) if ghost_peaks else 1e-12
    ghost_to_peak_db = 20.0 * math.log10(max(max_ghost / peak_val, 1e-12))

    # PSLR / ISLR outside +-6 px mainlobe
    ml_mask = np.zeros(orig_w, dtype=bool)
    ml_mask[max(0, peak_idx - 6) : min(orig_w, peak_idx + 7)] = True
    sidelobe_vals = profile[~ml_mask]
    pslr_db = 20.0 * math.log10(max(float(np.max(sidelobe_vals)) / peak_val, 1e-12))
    main_energy = float(np.sum(profile[ml_mask] ** 2))
    side_energy = float(np.sum(sidelobe_vals ** 2))
    islr_db = 10.0 * math.log10(max(side_energy / max(main_energy, 1e-24), 1e-12))

    res: Dict[str, float] = {
        "peak_idx": float(peak_idx),
        "target_idx": float(a0),
        "pslr_db": pslr_db,
        "islr_db": islr_db,
        "max_ghost_ratio_db": ghost_to_peak_db,
        "sharpness": cal_res.sharpness_after,
        "l1_norm": cal_res.l1_norm_after,
        "ghost_clusters_detected": g_diag["ghost_clusters_detected"],
    }
    if channel_errors is not None and m_ch > 1:
        # Wrap phase diff into [-pi, pi]
        d_phi = (cal_res.estimated_phases_rad[1:] - channel_errors.phase_errors_rad[1:] + np.pi) % (2.0 * np.pi) - np.pi
        res["phase_rmse_rad"] = float(np.sqrt(np.mean(d_phi ** 2)))
        res["gain_mae"] = float(np.mean(np.abs(cal_res.estimated_gains[1:] - channel_errors.amplitude_gains[1:])))
        res["delay_rmse_bins"] = float(np.sqrt(np.mean((cal_res.estimated_delays_bins[1:] - channel_errors.delay_errors_bins[1:]) ** 2)))
    return res
