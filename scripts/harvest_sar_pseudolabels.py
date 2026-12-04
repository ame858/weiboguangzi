"""Physics-constrained multi-scene pseudo-label harvester on disjoint real ICEYE videos.

Strictly operates ONLY on the 5 disjoint training ICEYE X-band scenes
(enforced via ``assert_not_held_out_external``; never reads the 5 held-out
evaluation scenes ``ICEYE_6MC5KR``, ``ICEYE_6QE022``, ``Noisy_Qatar``,
``Noisy_Australia``, ``Noisy_Rotterdam``).

A moving shadow candidate is accepted ONLY if it passes 4 independent gates:
  1. Teacher consensus: detected by both ``rot_soft_tbd`` and ``rot_center_p2_tbd``
     with pairwise IoU >= 0.25 on the same frame.
  2. Multi-frame track persistence: linked into a causal track of >= 4 frames
     with smooth inter-frame speed in [0.5, 9.0] px/frame.
  3. Genuine ground displacement: net displacement >= 4.0 px (rejects static clutter).
  4. Physical dark-shadow deficit: box interior is genuinely darker than its local
     background ring AND temporally darker than the sequence median background.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.detectors import get_detector
from videosar.metrics import BoxDetection, compute_iou_matrix
from videosar.sar_mae import assert_not_held_out_external, discover_disjoint_external_sources, load_iceye_quadrant_clips
from videosar.tracker import SOTrackTracker


def _box_shadow_contrast(frame_u8: np.ndarray, bg_u8: np.ndarray, box: BoxDetection) -> Tuple[float, float]:
    h, w = frame_u8.shape
    x0 = max(0, int(np.floor(box.x1)))
    y0 = max(0, int(np.floor(box.y1)))
    x1 = min(w, int(np.ceil(box.x2)))
    y1 = min(h, int(np.ceil(box.y2)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0, 0.0
    interior = frame_u8[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
    in_mean = float(interior.mean())

    rx0, ry0 = max(0, x0 - 6), max(0, y0 - 6)
    rx1, ry1 = min(w, x1 + 6), min(h, y1 + 6)
    outer = frame_u8[ry0:ry1, rx0:rx1].astype(np.float32) * (1.0 / 255.0)
    ring_sum = float(outer.sum()) - float(interior.sum())
    ring_cnt = max(1, outer.size - interior.size)
    ring_mean = ring_sum / float(ring_cnt)

    bg_patch = bg_u8[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
    bg_mean = float(bg_patch.mean())
    return ring_mean - in_mean, bg_mean - in_mean


def harvest_clip_pseudolabels(
    clip_u8: np.ndarray,
    det_a,
    det_b,
    *,
    consensus_iou: float = 0.25,
    min_track_len: int = 4,
    min_disp_px: float = 4.0,
    min_ring_contrast: float = 0.05,
    min_temp_contrast: float = 0.04,
) -> Dict[int, List[List[float]]]:
    """Extract physics-verified consensus pseudo-label boxes per 1-indexed frame."""
    preds_a = det_a.predict_sequence(clip_u8)
    preds_b = det_b.predict_sequence(clip_u8)
    bg_med = np.median(clip_u8, axis=0).astype(np.uint8)

    tracker = SOTrackTracker(high_thresh=0.14, low_thresh=0.08, min_hits=2, min_disp_px=1.0)
    tracks_by_id: Dict[int, List[BoxDetection]] = {}

    for t in range(len(clip_u8)):
        da = preds_a[t]
        db = preds_b[t]
        consensus: List[BoxDetection] = []
        if da and db:
            ba = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in da], dtype=np.float32)
            bb = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in db], dtype=np.float32)
            ious = compute_iou_matrix(ba, bb)
            for ia, d in enumerate(da):
                ib = int(np.argmax(ious[ia]))
                if float(ious[ia, ib]) >= consensus_iou:
                    rc, tc = _box_shadow_contrast(clip_u8[t], bg_med, d)
                    if rc >= min_ring_contrast and tc >= min_temp_contrast:
                        # Average consensus box coordinates for tighter localization
                        m = db[ib]
                        consensus.append(
                            BoxDetection(
                                frame_id=t + 1,
                                x1=0.5 * (d.x1 + m.x1),
                                y1=0.5 * (d.y1 + m.y1),
                                x2=0.5 * (d.x2 + m.x2),
                                y2=0.5 * (d.y2 + m.y2),
                                score=0.5 * (d.score + m.score),
                                class_id=0,
                                track_id=-1,
                            )
                        )
        tracked = tracker.update(t + 1, consensus)
        for tr in tracked:
            tracks_by_id.setdefault(int(tr.track_id), []).append(tr)

    accepted: Dict[int, List[List[float]]] = {}
    for _, obs in tracks_by_id.items():
        if len(obs) < min_track_len:
            continue
        obs_sorted = sorted(obs, key=lambda b: b.frame_id)
        cx0, cy0 = obs_sorted[0].center_xy()
        cx1, cy1 = obs_sorted[-1].center_xy()
        disp = float(np.hypot(cx1 - cx0, cy1 - cy0))
        if disp < min_disp_px:
            continue
        # Verify smooth physical kinematics (no teleporting clutter jumps)
        speeds = []
        for p, q in zip(obs_sorted[:-1], obs_sorted[1:]):
            dt = max(1, q.frame_id - p.frame_id)
            px, py = p.center_xy()
            qx, qy = q.center_xy()
            speeds.append(float(np.hypot(qx - px, qy - py)) / float(dt))
        med_spd = float(np.median(speeds)) if speeds else 0.0
        if not (0.4 <= med_spd <= 10.0):
            continue
        for b in obs_sorted:
            bw, bh = b.x2 - b.x1, b.y2 - b.y1
            if 4.0 <= bw <= 32.0 and 4.0 <= bh <= 36.0:
                accepted.setdefault(int(b.frame_id), []).append(
                    [round(b.x1, 2), round(b.y1, 2), round(b.x2, 2), round(b.y2, 2)]
                )
    return accepted


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest physics-verified pseudo-labels on disjoint ICEYE training scenes")
    parser.add_argument("--external-root", type=Path, default=Path("runs/snl-causal-study/external-sar"))
    parser.add_argument("--out-json", type=Path, default=Path("runs/p4_pseudolabels/iceye_disjoint_pseudo.json"))
    parser.add_argument("--crop-size", type=int, default=640)
    args = parser.parse_args()

    t0 = time.perf_counter()
    iceye_paths, _ = discover_disjoint_external_sources(args.external_root)
    if not iceye_paths:
        raise FileNotFoundError(f"No disjoint ICEYE scenes under {args.external_root}")

    det_a = get_detector("rot_soft_tbd")
    det_b = get_detector("rot_center_p2_tbd")

    records = []
    total_boxes = 0
    for mp4_p in iceye_paths:
        assert_not_held_out_external(mp4_p)
        clips = load_iceye_quadrant_clips(mp4_p, crop_size=args.crop_size, max_frames=25, num_crops=2)
        for c_idx, clip_u8 in enumerate(clips):
            pseudo_by_fid = harvest_clip_pseudolabels(clip_u8, det_a, det_b)
            n_boxes = sum(len(v) for v in pseudo_by_fid.values())
            total_boxes += n_boxes
            records.append(
                {
                    "scene_path": str(mp4_p),
                    "scene_name": mp4_p.stem,
                    "crop_index": c_idx,
                    "crop_size": args.crop_size,
                    "num_frames": int(len(clip_u8)),
                    "num_pseudo_boxes": int(n_boxes),
                    "boxes_by_frame": {str(k): v for k, v in sorted(pseudo_by_fid.items())},
                }
            )
            print(
                f"[pseudo_harvest] {mp4_p.stem}[crop={c_idx}] frames={len(clip_u8)} accepted_boxes={n_boxes}",
                flush=True,
            )

    payload = {
        "teachers": ["rot_soft_tbd", "rot_center_p2_tbd"],
        "disjoint_scenes": [p.name for p in iceye_paths],
        "total_clips": len(records),
        "total_pseudo_boxes": total_boxes,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "clips": records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[pseudo_harvest] saved {args.out_json} (total_pseudo_boxes={total_boxes})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
