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

from scipy.optimize import linear_sum_assignment

from videosar.datasets.base import compute_tile_grid
from videosar.metrics import BoxDetection, compute_iou_matrix
from videosar.snl_causal import CausalFeatures
from videosar.tracker import (
    detect_moving_shadows_baseline,
    detect_multi_interval_shadows_baseline,
)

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
        conf_thresh: Optional[float] = None,
        nms_iou: float = 0.45,
        device: str = "auto",
    ) -> None:
        default_w = REPO_ROOT / "runs" / "snl_phase2" / "weights" / "snl_plus_aug" / "weights" / "best.pt"
        env_w = os.environ.get("VIDEOSAR_YOLO_WEIGHTS")
        env_conf = os.environ.get("VIDEOSAR_YOLO_CONF")
        self.weights_path = Path(weights_path or env_w or default_w)
        self.feature_mode = feature_mode
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self.imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh if conf_thresh is not None else (env_conf or 0.30))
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


class CausalTrackConfirmFilter:
    """Causal multi-frame track confirmation filter to suppress single-frame & static clutter.

    High-confidence detections (``score >= high_conf``) pass immediately.
    Lower-confidence detections (``low_conf <= score < high_conf``) are admitted
    once associated across at least ``min_hits`` causal frames AND exhibiting
    net motion (``min_disp_px``) so stationary clutter distractors are rejected.
    """

    def __init__(
        self,
        high_conf: float = 0.34,
        low_conf: float = 0.20,
        min_hits: int = 3,
        min_disp_px: float = 2.5,
        match_iou: float = 0.15,
        max_dist_px: float = 14.0,
        max_age: int = 3,
    ) -> None:
        self.high_conf = float(high_conf)
        self.low_conf = float(low_conf)
        self.min_hits = int(min_hits)
        self.min_disp_px = float(min_disp_px)
        self.match_iou = float(match_iou)
        self.max_dist_px = float(max_dist_px)
        self.max_age = int(max_age)
        self._next_id = 1
        self._tracks: List[dict] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []

    def update(self, frame_id: int, dets: Sequence[BoxDetection]) -> List[BoxDetection]:
        eligible = [d for d in dets if d.score >= self.low_conf]
        if not eligible:
            for tr in self._tracks:
                tr["age"] += 1
            self._tracks = [tr for tr in self._tracks if tr["age"] <= self.max_age]
            return []

        det_boxes = np.stack([d.as_xyxy() for d in eligible], axis=0)
        det_centers = np.column_stack(((det_boxes[:, 0] + det_boxes[:, 2]) * 0.5, (det_boxes[:, 1] + det_boxes[:, 3]) * 0.5))

        matched_det_to_tr: Dict[int, int] = {}
        matched_tracks = set()
        if self._tracks:
            pred_boxes = np.stack([tr["box"] + np.array([tr["vx"], tr["vy"], tr["vx"], tr["vy"]]) for tr in self._tracks], axis=0)
            pred_centers = np.column_stack(((pred_boxes[:, 0] + pred_boxes[:, 2]) * 0.5, (pred_boxes[:, 1] + pred_boxes[:, 3]) * 0.5))
            ious = compute_iou_matrix(pred_boxes, det_boxes)
            dists = np.linalg.norm(pred_centers[:, None, :] - det_centers[None, :, :], axis=2)
            cost = dists / max(self.max_dist_px, 1.0) - ious
            valid = (ious >= self.match_iou) | (dists <= self.max_dist_px)
            cost = np.where(valid, cost, 1e6)
            r_idx, c_idx = linear_sum_assignment(cost)
            for r, c in zip(r_idx, c_idx):
                if valid[r, c]:
                    matched_det_to_tr[int(c)] = int(r)
                    matched_tracks.add(int(r))

        for ti, tr in enumerate(self._tracks):
            if ti not in matched_tracks:
                tr["age"] += 1

        emitted: List[BoxDetection] = []
        for di, d in enumerate(eligible):
            box = det_boxes[di]
            cx, cy = det_centers[di]
            if di in matched_det_to_tr:
                tr = self._tracks[matched_det_to_tr[di]]
                old_cx = 0.5 * (tr["box"][0] + tr["box"][2])
                old_cy = 0.5 * (tr["box"][1] + tr["box"][3])
                tr["vx"] = 0.6 * tr["vx"] + 0.4 * (float(cx) - float(old_cx))
                tr["vy"] = 0.6 * tr["vy"] + 0.4 * (float(cy) - float(old_cy))
                tr["box"] = box.copy()
                tr["hits"] += 1
                tr["age"] = 0
                hits = tr["hits"]
                disp = float(np.hypot(float(cx) - tr["init_cx"], float(cy) - tr["init_cy"]))
                tid = tr["id"]
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks.append({
                    "id": tid,
                    "box": box.copy(),
                    "init_cx": float(cx),
                    "init_cy": float(cy),
                    "vx": 0.0,
                    "vy": 0.0,
                    "hits": 1,
                    "age": 0,
                })
                hits = 1
                disp = 0.0

            if d.score >= self.high_conf or (hits >= self.min_hits and disp >= self.min_disp_px):
                emitted.append(
                    BoxDetection(
                        frame_id=d.frame_id,
                        x1=d.x1,
                        y1=d.y1,
                        x2=d.x2,
                        y2=d.y2,
                        score=d.score,
                        class_id=d.class_id,
                        track_id=tid,
                    )
                )

        self._tracks = [tr for tr in self._tracks if tr["age"] <= self.max_age]
        return emitted


class YOLOTrackedTileDetector(YOLORegisteredTileDetector):
    """Causal registered YOLO11-P2 paired with motion-verified track confirmation."""

    name = "yolo11_p2_tracked"

    def __init__(
        self,
        weights_path: str | Path | None = None,
        feature_mode: str = "registered",
        tile_size: int = 384,
        tile_overlap: int = 64,
        imgsz: int = 512,
        conf_thresh: Optional[float] = None,
        high_conf: float = 0.32,
        min_hits: int = 2,
        min_disp_px: float = 2.0,
        max_dist_px: float = 14.0,
        nms_iou: float = 0.45,
        device: str = "auto",
    ) -> None:
        env_low = os.environ.get("VIDEOSAR_YOLO_TRACK_LOW")
        low = float(conf_thresh if conf_thresh is not None else (env_low or 0.25))
        super().__init__(
            weights_path=weights_path,
            feature_mode=feature_mode,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            imgsz=imgsz,
            conf_thresh=low,
            nms_iou=nms_iou,
            device=device,
        )
        self.high_conf = float(high_conf)
        self.min_hits = int(min_hits)
        self.min_disp_px = float(min_disp_px)
        self.max_dist_px = float(max_dist_px)

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        raw_per_frame = super().predict_sequence(frames)
        tfilter = CausalTrackConfirmFilter(
            high_conf=self.high_conf,
            low_conf=self.conf_thresh,
            min_hits=self.min_hits,
            min_disp_px=self.min_disp_px,
            max_dist_px=self.max_dist_px,
        )
        return [tfilter.update(t + 1, fdets) for t, fdets in enumerate(raw_per_frame)]


class UNetTemporalCausalDetector(CausalShadowDetector):
    """5-channel strictly causal Temporal U-Net shadow detector."""

    name = "unet_temporal_causal"

    def __init__(
        self,
        settings_path: str | Path | None = None,
        prob_thresh: Optional[float] = None,
        min_area: int = 8,
        max_area: int = 1600,
        batch_size: int = 8,
        device: str = "auto",
    ) -> None:
        default_json = REPO_ROOT / "runs" / "unet_causal_v2" / "weights" / "unet_temporal_causal.json"
        env_json = os.environ.get("VIDEOSAR_UNET_SETTINGS")
        self.settings_path = Path(settings_path or env_json or default_json)
        self.prob_thresh = prob_thresh
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.batch_size = int(batch_size)
        self.device = device
        self._model = None
        self._settings = None

    def _get_model(self):
        if self._model is not None and self._settings is not None:
            return self._model, self._settings
        import json
        import torch
        import segmentation_models_pytorch as smp
        from videosar import unet

        if not self.settings_path.is_file():
            raise FileNotFoundError(
                f"U-Net settings JSON not found at '{self.settings_path}'. "
                "Train via scripts/train_unet_causal.py or set VIDEOSAR_UNET_SETTINGS."
            )
        settings = json.loads(self.settings_path.read_text(encoding="utf-8"))
        weight_path = self.settings_path.parent / settings["path"]
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        self._model = unet.load_weights(torch, smp, weight_path, settings, dev)
        self._model.eval()
        self._settings = settings
        self._resolved_device = dev
        return self._model, self._settings

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        import torch
        from videosar import unet

        model, settings = self._get_model()
        arr = np.asarray(frames, dtype=np.float32)
        if arr.size and float(arr.max()) > 1.5:
            arr = arr / 255.0
        feats = unet.input_features(
            arr,
            temporal=bool(settings["temporal"]),
            history_frames=int(settings.get("history_frames", 5)),
            local_contrast=bool(settings.get("local_contrast", True)),
        )
        feats = unet.normalize(feats, settings["mean"], settings["std"])
        probs = np.zeros(arr.shape, dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(feats), self.batch_size):
                x = torch.from_numpy(feats[i : i + self.batch_size]).to(self._resolved_device)
                logit = unet.logits(torch, model, x, int(settings.get("input_scale", 1)))
                probs[i : i + self.batch_size] = logit.sigmoid().float().cpu().numpy()

        env_thr = os.environ.get("VIDEOSAR_UNET_THRESH")
        thr = float(self.prob_thresh if self.prob_thresh is not None else (env_thr or settings.get("default_threshold", 0.55)))
        per_frame: List[List[BoxDetection]] = [[] for _ in range(arr.shape[0])]
        for t in range(arr.shape[0]):
            prob = probs[t]
            binary = (prob >= thr).astype(np.uint8)
            if binary.max() == 0:
                continue
            n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for lbl in range(1, n):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < self.min_area or area > self.max_area:
                    continue
                x = int(stats[lbl, cv2.CC_STAT_LEFT])
                y = int(stats[lbl, cv2.CC_STAT_TOP])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                sub_l = labels[y : y + bh, x : x + bw] == lbl
                score = float(prob[y : y + bh, x : x + bw][sub_l].max())
                per_frame[t].append(
                    BoxDetection(t + 1, float(x), float(y), float(x + bw), float(y + bh), score, 0, -1)
                )
        return per_frame


class MultiIntervalBaselineDetector(CausalShadowDetector):
    """Causal multi-interval frame-diff + background median residual baseline."""

    name = "multi_interval_baseline"

    def predict_sequence_with_masks(self, frames: np.ndarray) -> Tuple[List[List[BoxDetection]], np.ndarray]:
        flat, pred_masks = detect_multi_interval_shadows_baseline(frames, return_masks=True)
        per_frame: List[List[BoxDetection]] = [[] for _ in range(frames.shape[0])]
        for det in flat:
            idx = det.frame_id - 1
            if 0 <= idx < len(per_frame):
                per_frame[idx].append(det)
        return per_frame, pred_masks

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        per_frame, _ = self.predict_sequence_with_masks(frames)
        return per_frame


class SPDCausalSegDetector(CausalShadowDetector):
    """Registered multi-interval causal SPD-Conv encoder-decoder shadow detector."""

    name = "spd_unet_causal"

    def __init__(
        self,
        settings_path: str | Path | None = None,
        mask_thresh: Optional[float] = None,
        center_thresh: Optional[float] = None,
        min_area: int = 8,
        max_area: int = 1600,
        batch_size: int = 8,
        confirm_motion: Optional[bool] = None,
        use_gpu_ops: bool = True,
        device: str = "auto",
    ) -> None:
        default_p3 = REPO_ROOT / "runs" / "spd_unet_p3" / "weights" / "spd_unet_causal.json"
        default_v1 = REPO_ROOT / "runs" / "spd_unet_v1" / "weights" / "spd_unet_causal.json"
        default_json = default_p3 if default_p3.is_file() else default_v1
        env_json = os.environ.get("VIDEOSAR_SPD_SETTINGS")
        self.settings_path = Path(settings_path or env_json or default_json)
        self.mask_thresh = mask_thresh
        self.center_thresh = center_thresh
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.batch_size = int(batch_size)
        env_confirm = os.environ.get("VIDEOSAR_SPD_CONFIRM")
        self.confirm_motion = (env_confirm != "0") if confirm_motion is None else bool(confirm_motion)
        self.use_gpu_ops = bool(use_gpu_ops)
        self.device = device
        self._model = None
        self._settings = None
        self._resolved_device = "cpu"

    def _get_model(self):
        if self._model is not None and self._settings is not None:
            return self._model, self._settings
        import json
        import torch
        from videosar.spd_seg import load_spd_checkpoint

        if not self.settings_path.is_file():
            raise FileNotFoundError(
                f"SPD-UNet settings JSON not found at '{self.settings_path}'. "
                "Train via scripts/train_spd_unet.py or set VIDEOSAR_SPD_SETTINGS."
            )
        settings = json.loads(self.settings_path.read_text(encoding="utf-8"))
        w_path = self.settings_path.parent / settings["path"]
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        self._model = load_spd_checkpoint(w_path, settings, device=dev)
        self._settings = settings
        self._resolved_device = dev
        return self._model, self._settings

    def _predict_full_with_offsets(
        self, frames: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], dict]:
        import torch
        import torch.nn.functional as F
        from videosar.gpu_ops import extract_causal_multiscale_features_torch
        from videosar.spd_seg import extract_causal_multiscale_features, normalize_features

        model, settings = self._get_model()
        use_amp = str(self._resolved_device).startswith("cuda")
        use_gpu = self.use_gpu_ops and use_amp
        if use_gpu:
            feats_t = extract_causal_multiscale_features_torch(
                frames,
                register=bool(settings.get("register", True)),
                bg_window=int(settings.get("bg_window", 15)),
                lags=tuple(settings.get("lags", (1, 3, 5))),
                device=self._resolved_device,
            )
            mean_t = torch.tensor(settings["mean"], device=self._resolved_device, dtype=torch.float32).view(1, -1, 1, 1)
            std_t = torch.tensor(settings["std"], device=self._resolved_device, dtype=torch.float32).view(1, -1, 1, 1).clamp_min(1e-4)
            feats_t = (feats_t - mean_t) / std_t
            n_frames, _, h, w = feats_t.shape
        else:
            feats = extract_causal_multiscale_features(
                frames,
                register=bool(settings.get("register", True)),
                bg_window=int(settings.get("bg_window", 15)),
                lags=tuple(settings.get("lags", (1, 3, 5))),
            )
            feats_n = normalize_features(feats, settings["mean"], settings["std"])
            n_frames, _, h, w = feats_n.shape

        mask_probs = np.zeros((n_frames, h, w), dtype=np.float32)
        has_center = bool(settings.get("center_head", True))
        has_wh = bool(settings.get("box_wh_head", False))
        has_off = bool(settings.get("offset_head", False))
        center_probs = np.zeros((n_frames, h, w), dtype=np.float32) if has_center else None
        box_wh = np.zeros((n_frames, 2, h, w), dtype=np.float32) if has_wh else None
        box_offsets = np.zeros((n_frames, 2, h, w), dtype=np.float32) if has_off else None

        eff_bs = min(self.batch_size, 4) if max(h, w) > 384 else self.batch_size
        with torch.inference_mode():
            for i in range(0, n_frames, eff_bs):
                xb = feats_t[i : i + eff_bs] if use_gpu else torch.from_numpy(feats_n[i : i + eff_bs]).to(self._resolved_device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(xb)
                mask_probs[i : i + eff_bs] = out[:, 0].sigmoid().float().cpu().numpy()
                if center_probs is not None and out.shape[1] >= 2:
                    center_probs[i : i + eff_bs] = out[:, 1].sigmoid().float().cpu().numpy()
                if box_wh is not None and out.shape[1] >= 4:
                    box_wh[i : i + eff_bs] = (F.softplus(out[:, 2:4]) + 1.0).float().cpu().numpy()
                if box_offsets is not None and out.shape[1] >= 6:
                    box_offsets[i : i + eff_bs] = (4.0 * torch.tanh(out[:, 4:6])).float().cpu().numpy()
        return mask_probs, center_probs, box_wh, box_offsets, settings

    def _predict_full(self, frames: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], dict]:
        mask_probs, center_probs, box_wh, _box_offsets, settings = self._predict_full_with_offsets(frames)
        return mask_probs, center_probs, box_wh, settings

    def predict_probs(self, frames: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
        mask_probs, center_probs, _box_wh, settings = self._predict_full(frames)
        return mask_probs, center_probs, settings

    def predict_sequence_with_masks(self, frames: np.ndarray) -> Tuple[List[List[BoxDetection]], np.ndarray]:
        from videosar.spd_seg import decode_spd_outputs

        mask_probs, center_probs, box_wh, box_offsets, settings = self._predict_full_with_offsets(frames)
        env_thr = os.environ.get("VIDEOSAR_SPD_THRESH")
        m_thr = float(
            self.mask_thresh
            if self.mask_thresh is not None
            else (env_thr or settings.get("default_threshold", 0.48))
        )
        c_thr = float(
            self.center_thresh
            if self.center_thresh is not None
            else settings.get("center_threshold", max(0.20, m_thr * 0.62))
        )
        raw_per_frame, pred_masks = decode_spd_outputs(
            mask_probs,
            center_probs,
            box_wh=box_wh,
            box_offsets=box_offsets,
            mask_thresh=m_thr,
            center_thresh=c_thr,
            min_area=self.min_area,
            max_area=self.max_area,
            require_center=True,
        )
        if not self.confirm_motion:
            return raw_per_frame, pred_masks

        tfilter = CausalTrackConfirmFilter(
            high_conf=min(0.88, max(0.58, m_thr + 0.10)),
            low_conf=max(0.20, min(m_thr, c_thr)),
            min_hits=2,
            min_disp_px=1.2,
            max_dist_px=16.0,
        )
        confirmed = [tfilter.update(t + 1, fdets) for t, fdets in enumerate(raw_per_frame)]
        return confirmed, pred_masks

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        per_frame, _ = self.predict_sequence_with_masks(frames)
        return per_frame


class RadarCenterCausalDetectorWrapper(CausalShadowDetector):
    """Registered adapter around ``videosar.center_causal.RadarCenterCausalDetector``."""

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/snl_center_v2/weights/radar_center_causal.json",
        high_thresh: Optional[float] = None,
        low_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        contrast_gain: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        track_confirmations: Optional[int] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.name = "radar_center_causal"
        from videosar.center_causal import RadarCenterCausalDetector

        self._impl = RadarCenterCausalDetector(
            checkpoint_path=checkpoint_path,
            high_thresh=high_thresh,
            low_thresh=low_thresh,
            nms_iou=nms_iou,
            contrast_gain=contrast_gain,
            occupancy_power=occupancy_power,
            track_confirmations=track_confirmations,
            use_affine=use_affine,
            device=device,
        )

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        return self._impl.predict_sequence(frames)


class RadarCenterTBDDetectorWrapper(CausalShadowDetector):
    """Registered adapter for causal affine Track-Before-Detect ``radar_center_tbd``."""

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/snl_center_v2/weights/radar_center_tbd.json",
        high_thresh: Optional[float] = None,
        low_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        contrast_gain: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        track_confirmations: Optional[int] = None,
        tbd_enabled: bool = True,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.name = "radar_center_tbd"
        from videosar.center_causal import RadarCenterCausalDetector

        self._impl = RadarCenterCausalDetector(
            checkpoint_path=checkpoint_path,
            high_thresh=high_thresh,
            low_thresh=low_thresh,
            nms_iou=nms_iou,
            contrast_gain=contrast_gain,
            occupancy_power=occupancy_power,
            track_confirmations=track_confirmations,
            tbd_enabled=tbd_enabled,
            tbd_vel_lead=tbd_vel_lead,
            use_affine=use_affine,
            device=device,
        )

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        return self._impl.predict_sequence(frames)


class CausalAffineTBDWrapper(CausalShadowDetector):
    """Generic causal affine-compensated TBD & rescoring wrapper for any detector."""

    def __init__(
        self,
        base_detector: CausalShadowDetector,
        *,
        name: str,
        cand_min: float = 0.15,
        out_thresh: float = 0.25,
        box_smooth: float = 0.40,
        vel_lead: float = 0.0,
        coast_frames: int = 1,
        unconf_mult: float = 0.60,
        static_mult: float = 0.25,
        boost_coeff: float = 0.05,
        use_affine: bool = True,
    ) -> None:
        self.name = name
        self.base_detector = base_detector
        self.cand_min = float(cand_min)
        self.out_thresh = float(out_thresh)
        self.box_smooth = float(box_smooth)
        self.vel_lead = float(vel_lead)
        self.coast_frames = int(coast_frames)
        self.unconf_mult = float(unconf_mult)
        self.static_mult = float(static_mult)
        self.boost_coeff = float(boost_coeff)
        self.use_affine = bool(use_affine)

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        from videosar.center_causal import CausalAffineStack, CausalAffineTBDTracker
        from videosar.gpu_ops import affine_stack_to_rgb_pair_torch, resolve_torch_device

        arr = np.asarray(frames)
        if arr.ndim != 3:
            raise ValueError(f"Expected (T, H, W) sequence, got {arr.shape}")
        t_len, height, width = arr.shape
        raw_per_frame = self.base_detector.predict_sequence(arr)
        dev = resolve_torch_device(getattr(self.base_detector, "_resolved_device", getattr(self.base_detector, "device", "auto")))
        aligner = CausalAffineStack(lags=(1, 3, 6, 12), use_affine=self.use_affine, device=dev)
        tracker = CausalAffineTBDTracker(
            cand_min=self.cand_min,
            out_thresh=self.out_thresh,
            box_smooth=self.box_smooth,
            vel_lead=self.vel_lead,
            coast_frames=self.coast_frames,
            tbd_probe=False,
            unconf_mult=self.unconf_mult,
            static_mult=self.static_mult,
            boost_coeff=self.boost_coeff,
        )
        results: List[List[BoxDetection]] = []
        for t in range(t_len):
            stack_t = aligner.push_tensor(arr[t])
            fdets = raw_per_frame[t] if t < len(raw_per_frame) else []
            if fdets:
                boxes = np.asarray([d.as_xyxy() for d in fdets], dtype=np.float32)
                scores = np.asarray([d.score for d in fdets], dtype=np.float32)
            else:
                boxes = np.empty((0, 4), dtype=np.float32)
                scores = np.empty(0, dtype=np.float32)
            _, _, shadow_maps = affine_stack_to_rgb_pair_torch(
                stack_t, need_unsigned=False, need_signed=False, return_shadow_maps=True
            )
            ob, os_arr, tids = tracker.update(
                aligner.last_step_matrix,
                boxes,
                scores,
                height,
                width,
                shadow_maps=shadow_maps,
            )
            frame_id = t + 1
            results.append(
                [
                    BoxDetection(
                        frame_id=frame_id,
                        x1=float(b[0]),
                        y1=float(b[1]),
                        x2=float(b[2]),
                        y2=float(b[3]),
                        score=float(s),
                        class_id=0,
                        track_id=int(tid),
                        cx=0.5 * float(b[0] + b[2]),
                        cy=0.5 * float(b[1] + b[3]),
                    )
                    for b, s, tid in zip(ob, os_arr, tids, strict=True)
                ]
            )
        return results


class SPDCausalTBDDetector(CausalAffineTBDWrapper):
    """SPD-UNet + generic causal affine TBD & motion-consistency rescoring."""

    name = "spd_unet_tbd"

    def __init__(
        self,
        settings_path: str | Path | None = None,
        mask_thresh: float = 0.24,
        center_thresh: float = 0.11,
        out_thresh: float = 0.22,
        vel_lead: float = 0.0,
        device: str = "auto",
    ) -> None:
        base = SPDCausalSegDetector(
            settings_path=settings_path,
            mask_thresh=mask_thresh,
            center_thresh=center_thresh,
            confirm_motion=False,
            device=device,
        )
        super().__init__(
            base,
            name="spd_unet_tbd",
            cand_min=0.18,
            out_thresh=out_thresh,
            box_smooth=0.25,
            vel_lead=vel_lead,
            coast_frames=1,
            unconf_mult=0.75,
            static_mult=0.25,
            boost_coeff=0.05,
        )


class YOLOP2TBDDetector(CausalAffineTBDWrapper):
    """YOLO11s-P2 Registered + generic causal affine TBD & motion-consistency rescoring."""

    name = "yolo11_p2_tbd"

    def __init__(
        self,
        weights_path: str | Path | None = None,
        conf_thresh: float = 0.05,
        out_thresh: float = 0.09,
        vel_lead: float = 0.0,
        device: str = "auto",
    ) -> None:
        base = YOLORegisteredTileDetector(
            weights_path=weights_path,
            conf_thresh=conf_thresh,
            device=device,
        )
        super().__init__(
            base,
            name="yolo11_p2_tbd",
            cand_min=conf_thresh,
            out_thresh=out_thresh,
            box_smooth=0.40,
            vel_lead=vel_lead,
            coast_frames=1,
            unconf_mult=0.60,
            static_mult=0.25,
            boost_coeff=0.05,
        )


class RotCenterCausalDetectorWrapper(CausalShadowDetector):
    """Registered adapter for P1 C4-equivariant single-stage ``RotCausalCenterNet``."""

    name = "rot_center_causal"

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p1_rot_center/weights/rot_center_causal.json",
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: bool = False,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.threshold = threshold
        self.nms_iou = nms_iou
        self.occupancy_power = occupancy_power
        self.tbd_enabled = bool(tbd_enabled)
        self.tbd_vel_lead = tbd_vel_lead
        self.use_affine = bool(use_affine)
        self.device = device
        self._impl = None

    def _get_impl(self):
        if self._impl is None:
            from videosar.rot_center_net import RotCenterCausalDetector

            self._impl = RotCenterCausalDetector(
                checkpoint_path=self.checkpoint_path,
                threshold=self.threshold,
                nms_iou=self.nms_iou,
                occupancy_power=self.occupancy_power,
                tbd_enabled=self.tbd_enabled,
                tbd_vel_lead=self.tbd_vel_lead,
                use_affine=self.use_affine,
                device=self.device,
            )
        return self._impl

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        return self._get_impl().predict_sequence(frames)


class RotCenterTBDDetectorWrapper(RotCenterCausalDetectorWrapper):
    """Registered adapter for P1 ``RotCausalCenterNet`` + ``CausalAffineTBDTracker``."""

    name = "rot_center_tbd"

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p1_rot_center/weights/rot_center_tbd.json",
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: bool = True,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__(
            checkpoint_path=checkpoint_path,
            threshold=threshold,
            nms_iou=nms_iou,
            occupancy_power=occupancy_power,
            tbd_enabled=tbd_enabled,
            tbd_vel_lead=tbd_vel_lead,
            use_affine=use_affine,
            device=device,
        )


class RotCenterP2CausalDetectorWrapper(RotCenterCausalDetectorWrapper):
    """Registered adapter for P2 SAR-MAE pretrained multi-source ``RotCausalCenterNet``."""

    name = "rot_center_p2_causal"

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p2_rot_center/weights/rot_center_p2_causal.json",
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: bool = False,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__(
            checkpoint_path=checkpoint_path,
            threshold=threshold,
            nms_iou=nms_iou,
            occupancy_power=occupancy_power,
            tbd_enabled=tbd_enabled,
            tbd_vel_lead=tbd_vel_lead,
            use_affine=use_affine,
            device=device,
        )


class RotCenterP2TBDDetectorWrapper(RotCenterCausalDetectorWrapper):
    """Registered adapter for P2 SAR-MAE pretrained ``RotCausalCenterNet`` + TBD."""

    name = "rot_center_p2_tbd"

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p2_rot_center/weights/rot_center_p2_tbd.json",
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: bool = True,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__(
            checkpoint_path=checkpoint_path,
            threshold=threshold,
            nms_iou=nms_iou,
            occupancy_power=occupancy_power,
            tbd_enabled=tbd_enabled,
            tbd_vel_lead=tbd_vel_lead,
            use_affine=use_affine,
            device=device,
        )


class RotSoftTBDDetectorWrapper(CausalShadowDetector):
    """Registered adapter for P3 end-to-end differentiable Soft-TBD detector."""

    name = "rot_soft_tbd"

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p3_soft_tbd/weights/rot_soft_tbd.json",
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: bool = False,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.threshold = threshold
        self.nms_iou = nms_iou
        self.occupancy_power = occupancy_power
        self.tbd_enabled = bool(tbd_enabled)
        self.tbd_vel_lead = tbd_vel_lead
        self.use_affine = bool(use_affine)
        self.device = device
        self._impl = None

    def _get_impl(self):
        if self._impl is None:
            from videosar.soft_tbd import RotSoftTBDCausalDetector

            self._impl = RotSoftTBDCausalDetector(
                checkpoint_path=self.checkpoint_path,
                threshold=self.threshold,
                nms_iou=self.nms_iou,
                occupancy_power=self.occupancy_power,
                tbd_enabled=self.tbd_enabled,
                tbd_vel_lead=self.tbd_vel_lead,
                use_affine=self.use_affine,
                device=self.device,
            )
        return self._impl

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        return self._get_impl().predict_sequence(frames)


class RotSoftTBDTrackedDetectorWrapper(RotSoftTBDDetectorWrapper):
    """Registered adapter for ``rot_soft_tbd`` + long-horizon ``CausalAffineTBDTracker``."""

    name = "rot_soft_tbd_tracked"

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p3_soft_tbd/weights/rot_soft_tbd_tracked.json",
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: bool = True,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__(
            checkpoint_path=checkpoint_path,
            threshold=threshold,
            nms_iou=nms_iou,
            occupancy_power=occupancy_power,
            tbd_enabled=tbd_enabled,
            tbd_vel_lead=tbd_vel_lead,
            use_affine=use_affine,
            device=device,
        )


class RotHRCausalDetectorWrapper(CausalShadowDetector):
    """Registered adapter for Route C full-resolution ``stride=1`` C4-equivariant detector."""

    name = "rot_hr_causal"

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p4_rot_hr/weights/rot_hr_causal.json",
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: bool = False,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.threshold = threshold
        self.nms_iou = nms_iou
        self.occupancy_power = occupancy_power
        self.tbd_enabled = bool(tbd_enabled)
        self.tbd_vel_lead = tbd_vel_lead
        self.use_affine = bool(use_affine)
        self.device = device
        self._impl = None

    def _get_impl(self):
        if self._impl is None:
            from videosar.rot_hr_center import RotHRCausalDetector

            self._impl = RotHRCausalDetector(
                checkpoint_path=self.checkpoint_path,
                threshold=self.threshold,
                nms_iou=self.nms_iou,
                occupancy_power=self.occupancy_power,
                tbd_enabled=self.tbd_enabled,
                tbd_vel_lead=self.tbd_vel_lead,
                use_affine=self.use_affine,
                device=self.device,
            )
        return self._impl

    def predict_sequence(self, frames: np.ndarray) -> List[List[BoxDetection]]:
        return self._get_impl().predict_sequence(frames)


class RotHRTBDDetectorWrapper(RotHRCausalDetectorWrapper):
    """Registered adapter for full-resolution ``stride=1`` C4 detector + ``CausalAffineTBDTracker``."""

    name = "rot_hr_tbd"

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/p4_rot_hr/weights/rot_hr_tbd.json",
        threshold: Optional[float] = None,
        nms_iou: Optional[float] = None,
        occupancy_power: Optional[float] = None,
        tbd_enabled: bool = True,
        tbd_vel_lead: Optional[float] = None,
        use_affine: bool = True,
        device: str = "auto",
    ) -> None:
        super().__init__(
            checkpoint_path=checkpoint_path,
            threshold=threshold,
            nms_iou=nms_iou,
            occupancy_power=occupancy_power,
            tbd_enabled=tbd_enabled,
            tbd_vel_lead=tbd_vel_lead,
            use_affine=use_affine,
            device=device,
        )


DETECTOR_REGISTRY: Dict[str, Type[CausalShadowDetector]] = {
    "baseline": BaselineCausalDetector,
    "multi_interval_baseline": MultiIntervalBaselineDetector,
    "yolo11_p2_registered": YOLORegisteredTileDetector,
    "yolo11_p2_tracked": YOLOTrackedTileDetector,
    "yolo11_p2_tbd": YOLOP2TBDDetector,
    "unet_temporal_causal": UNetTemporalCausalDetector,
    "spd_unet_causal": SPDCausalSegDetector,
    "spd_unet_tbd": SPDCausalTBDDetector,
    "radar_center_causal": RadarCenterCausalDetectorWrapper,
    "radar_center_tbd": RadarCenterTBDDetectorWrapper,
    "rot_center_causal": RotCenterCausalDetectorWrapper,
    "rot_center_tbd": RotCenterTBDDetectorWrapper,
    "rot_center_p2_causal": RotCenterP2CausalDetectorWrapper,
    "rot_center_p2_tbd": RotCenterP2TBDDetectorWrapper,
    "rot_soft_tbd": RotSoftTBDDetectorWrapper,
    "rot_soft_tbd_tracked": RotSoftTBDTrackedDetectorWrapper,
    "rot_hr_causal": RotHRCausalDetectorWrapper,
    "rot_hr_tbd": RotHRTBDDetectorWrapper,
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
