"""Unified causal shadow detector interface and registry for Video-SAR v2.0.

Every detector exposes the same ``predict_sequence`` contract: it receives a
``(T, H, W)`` grayscale sequence and returns one ``List[BoxDetection]`` per
frame, in frame order. Implementations MUST be strictly causal -- detections at
index ``t`` may depend only on input frames ``0..t``, never on future pixels or
future global statistics.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Type

import cv2
import numpy as np

from videosar.datasets.base import compute_tile_grid
from videosar.metrics import BoxDetection, compute_iou_matrix
from videosar.snl_causal import CausalFeatures
from videosar.tracker import detect_moving_shadows_baseline

REPO_ROOT = Path(__file__).resolve().parents[1]


def _to_uint8_gray(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float32)
    if arr.size == 0:
        return arr.astype(np.uint8)
    max_val = float(np.max(arr))
    if max_val <= 1.5:
        arr = arr * 255.0
    return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)


def compute_causal_registered_rgb(
    frames: np.ndarray,
    profile: str = "registered",
) -> np.ndarray:
    """Compute strictly causal 3-channel uint8 RGB features ``(T, H, W, 3)``.

    Channel 0: current smoothed intensity
    Channel 1: registered lag-6 darkening (4x gain)
    Channel 2: registered multi-lag 75th-percentile background residual (4x gain)
    """
    n_frames, height, width = frames.shape[:3]
    out = np.zeros((n_frames, height, width, 3), dtype=np.uint8)
    scanner = CausalFeatures(profile=profile)
    for t in range(n_frames):
        gray_u8 = _to_uint8_gray(frames[t])
        ch_first = scanner.network_channels(gray_u8)  # (3, H, W) float32 in [0, 1]
        hwc = np.moveaxis(ch_first, 0, -1)
        out[t] = np.clip(np.rint(hwc * 255.0), 0.0, 255.0).astype(np.uint8)
    return out


def compute_causal_3frame_rgb(frames: np.ndarray) -> np.ndarray:
    """Stack strictly causal ``[I_{t-2}, I_{t-1}, I_t]`` as ``(T, H, W, 3)`` uint8."""
    n_frames, height, width = frames.shape[:3]
    out = np.zeros((n_frames, height, width, 3), dtype=np.uint8)
    u8 = [_to_uint8_gray(frames[t]) for t in range(n_frames)]
    for t in range(n_frames):
        out[t, :, :, 0] = u8[max(0, t - 2)]
        out[t, :, :, 1] = u8[max(0, t - 1)]
        out[t, :, :, 2] = u8[t]
    return out


def nms_detections(
    dets: Sequence[BoxDetection],
    iou_thresh: float = 0.45,
) -> List[BoxDetection]:
    """Class-agnostic score-sorted NMS over ``BoxDetection`` objects."""
    if not dets:
        return []
    ordered = sorted(dets, key=lambda d: d.score, reverse=True)
    arr = np.stack([d.as_xyxy() for d in ordered], axis=0)
    keep: List[int] = []
    remaining = np.arange(len(ordered))
    while remaining.size > 0:
        cur = int(remaining[0])
        keep.append(cur)
        if remaining.size == 1:
            break
        rest = remaining[1:]
        ious = compute_iou_matrix(arr[cur : cur + 1], arr[rest])[0]
        remaining = rest[ious <= iou_thresh]
    return [ordered[i] for i in keep]


class CausalShadowDetector:
    """Interface for shadow detectors that never peek at future frames."""

    name: str = "base"

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        """Detect shadows in a ``(T, H, W)`` sequence.

        Returns one list of :class:`BoxDetection` per input frame. The result at
        index ``t`` must be computable from frames ``0..t`` alone.
        """
        raise NotImplementedError


class BaselineCausalDetector(CausalShadowDetector):
    """Zero-GPU baseline wrapping :func:`detect_moving_shadows_baseline`.

    The underlying detector builds each frame's background from the per-pixel
    median of frames ``0..t`` only, so it is strictly causal by construction.
    """

    name = "baseline"

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        flat_detections = detect_moving_shadows_baseline(frames)
        per_frame: List[List[BoxDetection]] = [[] for _ in range(frames.shape[0])]
        for det in flat_detections:
            frame_index = det.frame_id - 1  # baseline uses 1-based frame ids
            if 0 <= frame_index < len(per_frame):
                per_frame[frame_index].append(det)
        return per_frame


class YOLORegisteredTileDetector(CausalShadowDetector):
    """Causal registered-feature + overlapping-tile YOLO11-P2 shadow detector."""

    name = "yolo11_p2_registered"

    def __init__(
        self,
        weights_path: str | Path | None = None,
        feature_mode: str = "registered",
        tile_size: int = 384,
        tile_overlap: int = 64,
        imgsz: int = 512,
        conf_thresh: float = 0.10,
        nms_iou: float = 0.45,
        device: str = "auto",
    ) -> None:
        default_w = REPO_ROOT / "runs" / "snl_phase2" / "weights" / "snl_plus_aug" / "weights" / "best.pt"
        env_w = os.environ.get("VIDEOSAR_YOLO_WEIGHTS")
        self.weights_path = Path(weights_path or env_w or default_w)
        self.feature_mode = feature_mode
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self.imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh)
        self.nms_iou = float(nms_iou)
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is not None:
            return self._model
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"YOLO weights not found at '{self.weights_path}'. "
                "Train via scripts/run_snl_phase2.py or set VIDEOSAR_YOLO_WEIGHTS."
            )
        os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / "runs" / ".ultralytics"))
        os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "runs" / ".matplotlib"))
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        from ultralytics import YOLO

        self._model = YOLO(str(self.weights_path))
        return self._model

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        model = self._get_model()
        n_frames, height, width = frames.shape[:3]
        if self.feature_mode == "3frame":
            rgb_seq = compute_causal_3frame_rgb(frames)
        else:
            rgb_seq = compute_causal_registered_rgb(frames, profile=self.feature_mode)

        tiles = compute_tile_grid(height, width, tile_size=self.tile_size, overlap=self.tile_overlap)
        dev = None if self.device == "auto" else self.device
        per_frame: List[List[BoxDetection]] = [[] for _ in range(n_frames)]

        for t in range(n_frames):
            rgb = rgb_seq[t]
            tile_imgs = [cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR) for x0, y0, x1, y1 in tiles]
            results = model.predict(
                source=tile_imgs,
                imgsz=self.imgsz,
                conf=self.conf_thresh,
                iou=self.nms_iou,
                device=dev,
                verbose=False,
            )
            raw_dets: List[BoxDetection] = []
            for (x0, y0, _, _), res in zip(tiles, results):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for box, score in zip(xyxy, confs):
                    raw_dets.append(
                        BoxDetection(
                            frame_id=t + 1,
                            x1=float(box[0]) + float(x0),
                            y1=float(box[1]) + float(y0),
                            x2=float(box[2]) + float(x0),
                            y2=float(box[3]) + float(y0),
                            score=float(score),
                            class_id=0,
                            track_id=-1,
                        )
                    )
            per_frame[t] = nms_detections(raw_dets, iou_thresh=self.nms_iou)
        return per_frame


DETECTOR_REGISTRY: Dict[str, Type[CausalShadowDetector]] = {
    "baseline": BaselineCausalDetector,
    "yolo11_p2_registered": YOLORegisteredTileDetector,
}


def list_detectors() -> List[str]:
    """Return the sorted names of all registered detectors."""
    return sorted(DETECTOR_REGISTRY)


def get_detector(name: str, **kwargs) -> CausalShadowDetector:
    """Instantiate a registered detector by name.

    Args:
        name: Key into :data:`DETECTOR_REGISTRY`.
        **kwargs: Forwarded to the detector constructor.

    Raises:
        ValueError: If ``name`` is not registered.
    """
    try:
        detector_cls = DETECTOR_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown detector '{name}'. Available detectors: {', '.join(list_detectors())}"
        ) from exc
    return detector_cls(**kwargs)
