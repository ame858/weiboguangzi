"""Lightweight ByteTrack-style multi-object tracker & temporal shadow baseline.

Provides an immediate, zero-GPU baseline so the refactored repository can run
end-to-end detection + tracking + FROC/mAP/MOTA/IDF1/HOTA evaluation right out
of the box before plugging in heavy deep detectors (e.g., DINO / YOLO / RT-DETR).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, Union
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from videosar.metrics import BoxDetection, compute_iou_matrix


@dataclass
class _TrackState:
    track_id: int
    box: np.ndarray          # [x1, y1, x2, y2]
    velocity: np.ndarray     # [vx, vy]
    class_id: int
    score: float
    age: int = 0
    hits: int = 1

    def predict(self) -> np.ndarray:
        shifted = self.box.copy()
        shifted[0] += self.velocity[0]
        shifted[1] += self.velocity[1]
        shifted[2] += self.velocity[0]
        shifted[3] += self.velocity[1]
        return shifted

    def update(self, new_box: np.ndarray, score: float) -> None:
        old_c = np.array(
            [(self.box[0] + self.box[2]) * 0.5, (self.box[1] + self.box[3]) * 0.5]
        )
        new_c = np.array(
            [(new_box[0] + new_box[2]) * 0.5, (new_box[1] + new_box[3]) * 0.5]
        )
        self.velocity = 0.6 * self.velocity + 0.4 * (new_c - old_c)
        self.box = new_box.copy()
        self.score = score
        self.age = 0
        self.hits += 1


class ByteTrackLite:
    """Two-stage (high-score + low-score) motion-assisted IoU tracker."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        match_iou_thresh: float = 0.25,
        max_age: int = 5,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou_thresh = match_iou_thresh
        self.max_age = max_age
        self._next_id = 1
        self._tracks: List[_TrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []

    def _associate(
        self,
        tracks: List[_TrackState],
        dets: List[BoxDetection],
        iou_thresh: float,
    ):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        tr_boxes = np.stack([t.predict() for t in tracks], axis=0)
        det_boxes = np.stack([d.as_xyxy() for d in dets], axis=0)
        iou = compute_iou_matrix(tr_boxes, det_boxes)
        row_idx, col_idx = linear_sum_assignment(1.0 - iou)

        matches = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_idx, col_idx):
            if iou[r, c] >= iou_thresh:
                matches.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))
        unm_t = [i for i in range(len(tracks)) if i not in matched_t]
        unm_d = [j for j in range(len(dets)) if j not in matched_d]
        return matches, unm_t, unm_d

    def update(self, frame_id: int, detections: Sequence[BoxDetection]) -> List[BoxDetection]:
        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        # Stage 1: match active tracks to high-confidence detections
        m1, unm_t1, unm_d1 = self._associate(self._tracks, high_dets, self.match_iou_thresh)
        for ti, di in m1:
            self._tracks[ti].update(high_dets[di].as_xyxy(), high_dets[di].score)

        # Stage 2: recover occluded/defocused targets using low-confidence detections
        rem_tracks = [self._tracks[i] for i in unm_t1]
        m2, unm_t2_local, _ = self._associate(rem_tracks, low_dets, max(0.15, self.match_iou_thresh - 0.1))
        for local_ti, di in m2:
            rem_tracks[local_ti].update(low_dets[di].as_xyxy(), low_dets[di].score)

        # Age unmatched tracks
        for local_ti in unm_t2_local:
            tr = rem_tracks[local_ti]
            tr.box = tr.predict()
            tr.age += 1

        # Spawn new tracks from unmatched high-confidence detections
        for di in unm_d1:
            d = high_dets[di]
            self._tracks.append(
                _TrackState(
                    track_id=self._next_id,
                    box=d.as_xyxy(),
                    velocity=np.zeros(2, dtype=np.float64),
                    class_id=d.class_id,
                    score=d.score,
                )
            )
            self._next_id += 1

        # Prune expired tracks
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]

        outputs: List[BoxDetection] = []
        for tr in self._tracks:
            if tr.age == 0:
                outputs.append(
                    BoxDetection(
                        frame_id=frame_id,
                        x1=float(tr.box[0]),
                        y1=float(tr.box[1]),
                        x2=float(tr.box[2]),
                        y2=float(tr.box[3]),
                        score=float(tr.score),
                        class_id=tr.class_id,
                        track_id=tr.track_id,
                    )
                )
        return outputs


def detect_low_intensity_threshold_baseline(
    frames: np.ndarray,
    low_percentile: float = 8.0,
    min_area_px: int = 24,
    max_area_px: int = 1800,
) -> Tuple[List[BoxDetection], np.ndarray]:
    """Single-frame low-intensity threshold baseline (no temporal context).

    Segments each frame at its own ``low_percentile`` gray-level threshold,
    removes isolated noise with morphological open/close, and filters connected
    components by area. Returns detections and a ``(T, H, W)`` uint8 mask with
    values in ``{0, 255}`` for pixel-level evaluation.
    """
    if frames.ndim != 3 or frames.shape[0] < 1:
        raise ValueError("Expected frames array of shape (T, H, W) with T >= 1.")

    detections: List[BoxDetection] = []
    pred_masks = np.zeros(frames.shape, dtype=np.uint8)
    kernel = np.ones((3, 3), np.uint8)

    for t_idx in range(frames.shape[0]):
        frame = frames[t_idx]
        thresh = float(np.percentile(frame, low_percentile))
        mask = (frame <= thresh).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        pred_masks[t_idx] = mask * 255

        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px or area > max_area_px:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            detections.append(
                BoxDetection(
                    frame_id=t_idx + 1,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                    score=float(area / max(h * w, 1)),
                    class_id=1,
                    track_id=-1,
                )
            )
    return detections, pred_masks


def detect_moving_shadows_baseline(
    frames: np.ndarray,
    z_thresh: float = 2.2,
    min_area_px: int = 24,
    max_area_px: int = 1800,
    return_masks: bool = False,
) -> Union[List[BoxDetection], Tuple[List[BoxDetection], np.ndarray]]:
    """Causal prefix-median background shadow detector baseline.

    At frame t the background is the median of frames 0..t only, so no future
    frame can influence a detection. Static building shadows persist in the
    prefix median and are suppressed; moving dark shadows appear as deficits.
    """
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError("Expected frames array of shape (T, H, W) with T >= 2.")

    detections: List[BoxDetection] = []
    history: List[np.ndarray] = []
    pred_masks = np.zeros(frames.shape, dtype=np.uint8) if return_masks else None

    for t_idx in range(frames.shape[0]):
        history.append(frames[t_idx])
        bg_median = np.median(np.stack(history), axis=0).astype(np.float32)
        # Positive deficit where current frame is significantly darker than causal bg
        deficit = bg_median - frames[t_idx]
        smooth = cv2.GaussianBlur(deficit, (5, 5), 1.0)
        std = float(np.std(smooth)) + 1e-6
        z_map = smooth / std
        mask = (z_map >= z_thresh).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if pred_masks is not None:
            pred_masks[t_idx] = mask * 255

        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px or area > max_area_px:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            peak_z = float(np.max(z_map[y : y + h, x : x + w]))
            score = float(1.0 / (1.0 + np.exp(-(peak_z - z_thresh))))
            detections.append(
                BoxDetection(
                    frame_id=t_idx + 1,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                    score=score,
                    class_id=1,
                    track_id=-1,
                    cx=float(centroids[lbl, 0]),
                    cy=float(centroids[lbl, 1]),
                )
            )
    if return_masks:
        return detections, pred_masks  # type: ignore[return-value]
    return detections


@dataclass
class _SOTrackItem:
    """Kalman-filtered track state for SOTrack-inspired confidence-scaled association."""

    track_id: int
    mean: np.ndarray        # [cx, cy, w, h, vx, vy]
    cov: np.ndarray         # (6, 6) state covariance
    score: float
    class_id: int = 0
    state: str = "tentative"  # tentative | confirmed | lost
    hits: int = 1
    age: int = 0
    init_cx: float = 0.0
    init_cy: float = 0.0
    last_cx: float = 0.0
    last_cy: float = 0.0

    def as_xyxy(self) -> np.ndarray:
        cx, cy, w, h = self.mean[:4]
        w = max(float(w), 2.0)
        h = max(float(h), 2.0)
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


class SOTrackTracker:
    """Confidence-adaptive Kalman + two-stage ByteTrack + 4-state shadow tracker.

    Adapts measurement covariance with detection confidence ``(1.15 - c) * R``,
    performs high-confidence matching followed by low-confidence flicker recall,
    and confirms tracks only after sufficient hits and motion displacement to
    suppress stationary dark clutter.
    """

    def __init__(
        self,
        high_thresh: float = 0.40,
        low_thresh: float = 0.18,
        match_iou_thresh: float = 0.18,
        max_dist_px: float = 16.0,
        max_age: int = 6,
        min_hits: int = 2,
        min_disp_px: float = 1.5,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_iou_thresh = float(match_iou_thresh)
        self.max_dist_px = float(max_dist_px)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.min_disp_px = float(min_disp_px)
        self._next_id = 1
        self._tracks: List[_SOTrackItem] = []

        self._F = np.eye(6, dtype=np.float64)
        self._F[0, 4] = 1.0
        self._F[1, 5] = 1.0
        self._H = np.zeros((4, 6), dtype=np.float64)
        self._H[:4, :4] = np.eye(4, dtype=np.float64)
        self._Q = np.diag([0.8, 0.8, 0.5, 0.5, 0.6, 0.6]).astype(np.float64)

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []

    def _predict_all(self) -> None:
        for tr in self._tracks:
            tr.mean = self._F @ tr.mean
            tr.mean[2] = max(tr.mean[2], 2.0)
            tr.mean[3] = max(tr.mean[3], 2.0)
            tr.cov = self._F @ tr.cov @ self._F.T + self._Q

    def _update_item(self, tr: _SOTrackItem, det: BoxDetection) -> None:
        cx, cy = det.center_xy()
        w = max(float(det.x2 - det.x1), 2.0)
        h = max(float(det.y2 - det.y1), 2.0)
        z = np.array([cx, cy, w, h], dtype=np.float64)
        c = float(np.clip(det.score, 0.05, 0.99))
        r_scale = max(0.15, 1.15 - c)
        R = np.diag([2.5 * r_scale, 2.5 * r_scale, 3.5 * r_scale, 3.5 * r_scale])
        S = self._H @ tr.cov @ self._H.T + R
        K = np.linalg.solve(S.T, (tr.cov @ self._H.T).T).T
        tr.mean = tr.mean + K @ (z - self._H @ tr.mean)
        tr.cov = (np.eye(6) - K @ self._H) @ tr.cov
        tr.score = float(det.score)
        tr.hits += 1
        tr.age = 0
        tr.last_cx = float(cx)
        tr.last_cy = float(cy)
        disp = float(np.hypot(tr.last_cx - tr.init_cx, tr.last_cy - tr.init_cy))
        if tr.state == "tentative" and tr.hits >= self.min_hits and (disp >= self.min_disp_px or c >= self.high_thresh):
            tr.state = "confirmed"
        elif tr.state == "lost":
            tr.state = "confirmed"

    def _associate(
        self,
        tracks: Sequence[_SOTrackItem],
        dets: Sequence[BoxDetection],
        iou_gate: float,
        dist_gate: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        tr_boxes = np.stack([t.as_xyxy() for t in tracks], axis=0)
        det_boxes = np.stack([d.as_xyxy() for d in dets], axis=0)
        tr_c = np.array([[t.mean[0], t.mean[1]] for t in tracks], dtype=np.float64)
        det_c = np.array([d.center_xy() for d in dets], dtype=np.float64)
        ious = compute_iou_matrix(tr_boxes, det_boxes)
        dists = np.linalg.norm(tr_c[:, None, :] - det_c[None, :, :], axis=2)
        valid = (ious >= iou_gate) | (dists <= dist_gate)
        cost = (dists / max(dist_gate, 1.0)) - 0.8 * ious
        cost = np.where(valid, cost, 1e6)
        rows, cols = linear_sum_assignment(cost)
        matches, m_t, m_d = [], set(), set()
        for r, c in zip(rows, cols):
            if valid[r, c]:
                matches.append((int(r), int(c)))
                m_t.add(int(r))
                m_d.add(int(c))
        return (
            matches,
            [i for i in range(len(tracks)) if i not in m_t],
            [j for j in range(len(dets)) if j not in m_d],
        )

    def update(self, frame_id: int, detections: Sequence[BoxDetection]) -> List[BoxDetection]:
        self._predict_all()
        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        confirmed = [t for t in self._tracks if t.state != "tentative"]
        tentative = [t for t in self._tracks if t.state == "tentative"]

        m1, unm_c1, unm_h1 = self._associate(confirmed, high_dets, self.match_iou_thresh, self.max_dist_px)
        matched_dets_for_tr: Dict[int, BoxDetection] = {}
        for ti, di in m1:
            self._update_item(confirmed[ti], high_dets[di])
            matched_dets_for_tr[confirmed[ti].track_id] = high_dets[di]

        rem_conf = [confirmed[i] for i in unm_c1]
        m2, unm_c2, _ = self._associate(rem_conf, low_dets, max(0.08, self.match_iou_thresh - 0.1), self.max_dist_px * 1.15)
        for lti, di in m2:
            self._update_item(rem_conf[lti], low_dets[di])
            matched_dets_for_tr[rem_conf[lti].track_id] = low_dets[di]

        for lti in unm_c2:
            tr = rem_conf[lti]
            tr.age += 1
            tr.state = "lost"

        rem_high = [high_dets[j] for j in unm_h1]
        m_tent, unm_tent, unm_h2 = self._associate(tentative, rem_high, self.match_iou_thresh, self.max_dist_px)
        for ti, di in m_tent:
            self._update_item(tentative[ti], rem_high[di])
            matched_dets_for_tr[tentative[ti].track_id] = rem_high[di]
        for ti in unm_tent:
            tentative[ti].age += 1

        for di in unm_h2:
            d = rem_high[di]
            cx, cy = d.center_xy()
            w = max(float(d.x2 - d.x1), 2.0)
            h = max(float(d.y2 - d.y1), 2.0)
            tr = _SOTrackItem(
                track_id=self._next_id,
                mean=np.array([cx, cy, w, h, 0.0, 0.0], dtype=np.float64),
                cov=np.diag([4.0, 4.0, 6.0, 6.0, 9.0, 9.0]).astype(np.float64),
                score=float(d.score),
                class_id=d.class_id,
                state="confirmed" if self.min_hits <= 1 else "tentative",
                init_cx=float(cx),
                init_cy=float(cy),
                last_cx=float(cx),
                last_cy=float(cy),
            )
            self._next_id += 1
            self._tracks.append(tr)
            if tr.state == "confirmed":
                matched_dets_for_tr[tr.track_id] = d

        self._tracks = [
            t for t in self._tracks
            if (t.state != "tentative" and t.age <= self.max_age) or (t.state == "tentative" and t.age <= 2)
        ]

        outputs: List[BoxDetection] = []
        for tr in self._tracks:
            if tr.age == 0 and tr.state == "confirmed":
                det_src = matched_dets_for_tr.get(tr.track_id)
                box = det_src.as_xyxy() if det_src is not None else tr.as_xyxy()
                cx, cy = det_src.center_xy() if det_src is not None else (float(tr.mean[0]), float(tr.mean[1]))
                outputs.append(
                    BoxDetection(
                        frame_id=frame_id,
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                        score=float(tr.score),
                        class_id=tr.class_id,
                        track_id=tr.track_id,
                        cx=float(cx),
                        cy=float(cy),
                    )
                )
        return outputs


def interpolate_track_gaps(
    tracked_boxes: Sequence[BoxDetection],
    max_gap: int = 3,
) -> List[BoxDetection]:
    """Smoothly interpolate short 1..max_gap missed frames along confirmed tracks."""
    by_track: Dict[int, List[BoxDetection]] = {}
    for b in tracked_boxes:
        if int(b.track_id) >= 0:
            by_track.setdefault(int(b.track_id), []).append(b)

    filled: List[BoxDetection] = []
    for tid, items in by_track.items():
        ordered = sorted(items, key=lambda x: x.frame_id)
        for idx, cur in enumerate(ordered):
            filled.append(cur)
            if idx + 1 >= len(ordered):
                continue
            nxt = ordered[idx + 1]
            gap = nxt.frame_id - cur.frame_id - 1
            if 1 <= gap <= max_gap:
                cx0, cy0 = cur.center_xy()
                cx1, cy1 = nxt.center_xy()
                for step in range(1, gap + 1):
                    alpha = step / float(gap + 1)
                    filled.append(
                        BoxDetection(
                            frame_id=cur.frame_id + step,
                            x1=float((1.0 - alpha) * cur.x1 + alpha * nxt.x1),
                            y1=float((1.0 - alpha) * cur.y1 + alpha * nxt.y1),
                            x2=float((1.0 - alpha) * cur.x2 + alpha * nxt.x2),
                            y2=float((1.0 - alpha) * cur.y2 + alpha * nxt.y2),
                            score=float(0.8 * min(cur.score, nxt.score)),
                            class_id=cur.class_id,
                            track_id=tid,
                            cx=float((1.0 - alpha) * cx0 + alpha * cx1),
                            cy=float((1.0 - alpha) * cy0 + alpha * cy1),
                        )
                    )
    filled.sort(key=lambda b: (b.frame_id, b.track_id))
    return filled


def detect_multi_interval_shadows_baseline(
    frames: np.ndarray,
    lags: Sequence[int] = (1, 3, 5),
    z_thresh: float = 2.2,
    min_area_px: int = 12,
    max_area_px: int = 1600,
    return_masks: bool = False,
) -> Union[List[BoxDetection], Tuple[List[BoxDetection], np.ndarray]]:
    """Causal multi-interval frame-diff + background residual + local ring contrast detector.

    Fuses causal multi-step temporal lags ``(1, 3, 5)`` with causal running background
    median deficit and local 13x13 neighborhood darkness contrast to suppress both
    static building shadows and random bright-background speckle false alarms.
    """
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError("Expected frames array of shape (T, H, W) with T >= 2.")

    arr = np.asarray(frames, dtype=np.float32)
    if arr.size and float(arr.max()) > 1.5:
        arr = arr / 255.0

    detections: List[BoxDetection] = []
    history: List[np.ndarray] = []
    pred_masks = np.zeros(arr.shape, dtype=np.uint8) if return_masks else None
    kernel = np.ones((3, 3), np.uint8)

    for t_idx in range(arr.shape[0]):
        cur = arr[t_idx]
        history.append(cur)
        if len(history) > 15:
            history.pop(0)

        bg_med = np.median(np.stack(history), axis=0).astype(np.float32)
        bg_deficit = np.maximum(bg_med - cur, 0.0)
        local_bg = cv2.GaussianBlur(cur, (15, 15), 4.0)
        local_dark = np.maximum(local_bg - cur, 0.0)

        if t_idx == 0:
            fused = np.sqrt(np.maximum(bg_deficit * local_dark, 0.0))
        else:
            diff_maps = []
            for lag in lags:
                src_idx = max(0, len(history) - 1 - lag)
                diff_maps.append(np.maximum(history[src_idx] - cur, 0.0))
            multi_diff = np.maximum.reduce(diff_maps)
            fused = np.cbrt(np.maximum(bg_deficit * multi_diff * local_dark, 0.0))

        smooth = cv2.GaussianBlur(fused, (5, 5), 1.0)
        std = float(np.std(smooth)) + 1e-6
        z_map = (smooth - float(np.mean(smooth))) / std
        mask = (z_map >= z_thresh).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if pred_masks is not None:
            pred_masks[t_idx] = mask * 255

        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for lbl in range(1, n_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px or area > max_area_px:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            peak_z = float(np.max(z_map[y : y + h, x : x + w]))
            score = float(1.0 / (1.0 + np.exp(-(peak_z - z_thresh))))
            detections.append(
                BoxDetection(
                    frame_id=t_idx + 1,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                    score=score,
                    class_id=1,
                    track_id=-1,
                    cx=float(centroids[lbl, 0]),
                    cy=float(centroids[lbl, 1]),
                )
            )
    if return_masks:
        return detections, pred_masks  # type: ignore[return-value]
    return detections
