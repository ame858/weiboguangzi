"""Strongly-typed Pydantic v2 runtime configuration schema for Video-SAR.

Bridges YAML/JSON configuration files cleanly into the existing dataclass-based
``VideoSARConfig`` while adding typed ``DetectorSpec`` controls for GPU feature
operators and Track-Before-Detect inference without breaking backward compatibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from videosar.config import (
    DatasetConfig,
    EvalConfig,
    MAPSConfig,
    MWPConfig,
    RadarConfig,
    SimulationConfig,
    VideoSARConfig,
)


class RadarSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    carrier_freq_hz: float = Field(default=35.0e9, gt=0.0)
    bandwidth_hz: float = Field(default=600.0e6, gt=0.0)
    prf_hz: float = Field(default=1000.0, gt=0.0)
    frame_rate_hz: float = Field(default=5.0, gt=0.0)
    grazing_angle_deg: float = Field(default=30.0, gt=0.0, lt=90.0)
    slant_range_m: float = Field(default=4000.0, gt=0.0)
    platform_speed_mps: float = Field(default=60.0, ge=0.0)
    pixel_spacing_m: float = Field(default=0.25, gt=0.0)
    azimuth_look_dir_deg: float = 90.0
    n_looks: float = Field(default=4.0, gt=0.0)


class MWPSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    laser_linewidth_hz: float = Field(default=10.0e3, ge=0.0)
    mzm_modulation_index: float = Field(default=0.35, gt=0.0)
    mzm_bias_drift_rad: float = 0.02
    pd_responsivity_a_per_w: float = Field(default=0.8, gt=0.0)
    optical_power_mw: float = Field(default=10.0, gt=0.0)
    thermal_noise_std: float = Field(default=1.5e-3, ge=0.0)
    include_shot_noise: bool = True
    include_phase_noise: bool = True
    include_mzm_nonlinearity: bool = True


class MAPSSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    num_channels: int = Field(default=3, ge=2)
    channel_spacing_m: float = Field(default=0.25, gt=0.0)
    prf_per_channel_hz: float = Field(default=350.0, gt=0.0)
    nonuniformity_ratio: float = 0.22
    reg_gamma: float = Field(default=1.0e-3, ge=0.0)
    amplitude_error_std: float = Field(default=0.08, ge=0.0)
    phase_error_std_rad: float = Field(default=0.75, ge=0.0)
    delay_error_std_bins: float = Field(default=0.35, ge=0.0)
    calibration_method: Literal["none", "oracle", "mnis", "l1"] = "mnis"
    ghost_suppression: bool = True
    ghost_threshold_sigma: float = Field(default=2.6, gt=0.0)

    @model_validator(mode="after")
    def _validate_nonuniformity(self) -> "MAPSSpec":
        if abs(self.nonuniformity_ratio) >= 0.45:
            raise ValueError(
                f"nonuniformity_ratio ({self.nonuniformity_ratio}) magnitude must stay < 0.45."
            )
        return self


class SimulationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["real_bg_injection", "coherent_pulse", "maps_coherent", "radarsimpy"] = "real_bg_injection"
    height: int = Field(default=256, ge=256)
    width: int = Field(default=256, ge=256)
    num_frames: int = Field(default=32, ge=2)
    min_targets: int = Field(default=3, ge=0)
    max_targets: int = Field(default=12, ge=0)
    num_static_distractors: int = Field(default=6, ge=0)
    min_speed_mps: float = Field(default=4.0, ge=0.0)
    max_speed_mps: float = Field(default=18.0, ge=0.0)
    max_accel_mps2: float = Field(default=2.5, ge=0.0)
    road_curvature: float = 0.008
    shadow_contrast_range: Tuple[float, float] = (0.18, 0.45)
    doppler_smear_gain: float = Field(default=1.25, ge=0.0)
    enable_stop_and_go: bool = False
    target_scale_preset: Literal["default", "snl_small"] = "default"
    rotation_deg_per_frame: float = 0.0
    crop_real_background: bool = False
    seed: int = 42
    background_image_path: Optional[str] = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> "SimulationSpec":
        if self.max_targets < self.min_targets:
            raise ValueError("max_targets must be >= min_targets.")
        return self


class DatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["vsmb", "snl", "synthetic"] = "vsmb"
    root_dir: str = "data/vsmb"
    window_size: int = Field(default=5, ge=1)
    window_stride: int = Field(default=1, ge=1)
    tile_size: int = Field(default=512, ge=32)
    tile_overlap: int = Field(default=64, ge=0)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    split_seed: int = 42
    snl_train_end_frame: int = Field(default=600, ge=1)
    snl_guard_gap_frames: int = Field(default=16, ge=0)
    normalize_db: bool = True
    return_tensors: Literal["numpy", "pt"] = "numpy"

    @model_validator(mode="after")
    def _validate_dataset(self) -> "DatasetSpec":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}.")
        if self.tile_overlap >= self.tile_size:
            raise ValueError("tile_overlap must be strictly smaller than tile_size.")
        return self


class EvalSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    iou_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    small_target_iou_threshold: float = Field(default=0.3, gt=0.0, le=1.0)
    froc_fa_points: Tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
    hota_iou_thresholds: Tuple[float, ...] = (
        0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95
    )
    allow_mixed_synthetic_real: Literal[False] = False


class DetectorSpec(BaseModel):
    """Typed runtime controls for causal detectors & GPU operators."""

    model_config = ConfigDict(extra="forbid")

    name: str = "radar_center_tbd"
    device: str = "auto"
    use_gpu_ops: bool = True
    batch_size: int = Field(default=8, ge=1)
    checkpoint_path: Optional[str] = None
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    tbd_enabled: Optional[bool] = None
    tbd_vel_lead: Optional[float] = None
    extra_kwargs: Dict[str, Any] = Field(default_factory=dict)


class RuntimePipelineConfig(BaseModel):
    """Unified Pydantic v2 pipeline config replacing scattered script flags."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = "videosar_v2_p0"
    seed: int = 42
    output_dir: str = "outputs/experiments"
    radar: RadarSpec = Field(default_factory=RadarSpec)
    mwp: MWPSpec = Field(default_factory=MWPSpec)
    maps: MAPSSpec = Field(default_factory=MAPSSpec)
    simulation: SimulationSpec = Field(default_factory=SimulationSpec)
    dataset: DatasetSpec = Field(default_factory=DatasetSpec)
    evaluation: EvalSpec = Field(default_factory=EvalSpec)
    detector: DetectorSpec = Field(default_factory=DetectorSpec)

    def to_legacy_config(self) -> VideoSARConfig:
        """Convert to dataclass-based ``VideoSARConfig`` for ``ExperimentRunner``."""
        cfg = VideoSARConfig(
            experiment_name=self.experiment_name,
            seed=self.seed,
            output_dir=self.output_dir,
            radar=RadarConfig(**self.radar.model_dump()),
            mwp=MWPConfig(**self.mwp.model_dump()),
            maps=MAPSConfig(**self.maps.model_dump()),
            simulation=SimulationConfig(**self.simulation.model_dump()),
            dataset=DatasetConfig(**self.dataset.model_dump()),
            evaluation=EvalConfig(**self.evaluation.model_dump()),
        )
        cfg.validate()
        return cfg

    def detector_kwargs(self) -> Dict[str, Any]:
        """Build keyword arguments accepted by ``videosar.detectors.get_detector``."""
        kw: Dict[str, Any] = dict(self.detector.extra_kwargs)
        kw.setdefault("device", self.detector.device)
        if self.detector.checkpoint_path is not None:
            kw.setdefault("checkpoint_path", self.detector.checkpoint_path)
        return kw

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json")
        if out_path.suffix.lower() in {".yaml", ".yml"}:
            out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        else:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "RuntimePipelineConfig":
        src = Path(path)
        raw = (
            yaml.safe_load(src.read_text(encoding="utf-8"))
            if src.suffix.lower() in {".yaml", ".yml"}
            else json.loads(src.read_text(encoding="utf-8"))
        )
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping in config file {src}, got {type(raw).__name__}.")
        return cls.model_validate(raw)
