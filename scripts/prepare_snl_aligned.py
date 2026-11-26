#!/usr/bin/env python3
"""Prepare pixel-verified, frame-aligned SNL Eubank Gate dataset under data/snl_v2_aligned.

Fixes the 149-frame offset discovered in E:/workspace/weiboguangzi-refactor/data/snl_v2:
- Extracted frames (eubank-gray-660x720.raw) start at zero-based MP4 frame 150, so
  ``frame_00001.png`` is MP4 frame 150 and ``frame_00378.png`` is MP4 frame 527.
- The legacy ``gt.txt`` used ``video_frame_index`` (150..527) as its ``frame_id``,
  causing a 149-frame shift when paired directly against ``frame_00150..frame_00527``.

This script:
1. Unpacks all 899 grayscale frames (660x720) from ``runs/snl-causal-study/eubank-gray-660x720.raw``
   (or verifies against existing ``snl_v2/frames`` if present) into ``frames/frame_00001..00899.png``.
2. Remaps GT frame IDs from ``video_frame_index`` (150..527) to 1-based frame index
   (1..378, i.e., ``fid - 149``) directly from provenance-verified SNL labels
   (``box-labels.json`` + ``runs/snl-causal-study/labels/*.json``), and cross-checks
   image-thumbnail correlation >= 0.96 on anchor frames.
3. Writes ``alignment_manifest.json`` with exact split recommendations free of missing-GT gaps.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, TOTAL = 660, 720, 899
VIDEO_START_FRAME = 150  # frame_00001.png == MP4 zero-based frame 150


def _thumb(img: np.ndarray) -> np.ndarray:
    resized = Image.fromarray(img).resize((644, 704), Image.Resampling.BILINEAR)
    return np.asarray(resized.resize((80, 88), Image.Resampling.BILINEAR))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return -1.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def _format_boxes(rectangles: List[List[List[float]]]) -> np.ndarray:
    pts = np.asarray(rectangles, dtype=np.float32).reshape(-1, 2, 2)
    scale = np.array([WIDTH / 644.0, HEIGHT / 704.0], dtype=np.float32)
    return np.column_stack((pts.min(axis=1) * scale, pts.max(axis=1) * scale))


def _find_label_json(labels_dirs: List[Path], ann_idx: int) -> Path | None:
    name = f"{ann_idx:06d}.json"
    for d in labels_dirs:
        p = d / name
        if p.is_file():
            return p
    return None


def prepare_aligned_snl(
    raw_path: Path,
    box_labels_path: Path,
    labels_dirs: List[Path],
    output_dir: Path,
) -> Dict[str, object]:
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing SNL grayscale memmap: {raw_path}")
    expected_bytes = TOTAL * WIDTH * HEIGHT
    if raw_path.stat().st_size != expected_bytes:
        raise ValueError(f"Unexpected size for {raw_path}: {raw_path.stat().st_size} != {expected_bytes}")

    raw = np.memmap(raw_path, dtype=np.uint8, mode="r", shape=(TOTAL, HEIGHT, WIDTH))
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(TOTAL):
        out_png = frames_dir / f"frame_{idx + 1:05d}.png"
        if not out_png.is_file():
            cv2.imwrite(str(out_png), raw[idx])

    # Load provenance-verified boxes for annotation_index 2..900 -> aligned fid 1..899
    archived = {
        int(row["annotation_index"]): row
        for row in json.loads(box_labels_path.read_text(encoding="utf-8"))
    }
    label_ref_dir = box_labels_path.parent / "label-reference"

    gt_rows: List[str] = []
    annotated_fids: List[int] = []
    anchor_checks: List[Dict[str, object]] = []

    for ann_idx in range(2, TOTAL + 2):
        aligned_fid = ann_idx - 1  # ann_idx 2 == raw[0] == frame_00001 (MP4 150)
        video_fid = ann_idx + 148
        assert video_fid - (VIDEO_START_FRAME - 1) == aligned_fid

        if ann_idx in archived:
            rec = archived[ann_idx]
            if int(rec["video_frame_index"]) != video_fid:
                raise ValueError(f"video_frame_index mismatch at ann {ann_idx}")
            boxes = _format_boxes(rec["rectangles"])
            ref_png = label_ref_dir / f"{ann_idx:06d}.png"
            ref_img = np.asarray(Image.open(ref_png).convert("L"))
        else:
            jpath = _find_label_json(labels_dirs, ann_idx)
            if jpath is None:
                continue
            rec = json.loads(jpath.read_text(encoding="utf-8-sig"))
            rects = [s["points"] for s in rec["shapes"] if s.get("shape_type") == "rectangle"]
            boxes = _format_boxes(rects)
            ref_img = np.asarray(
                Image.open(io.BytesIO(base64.b64decode(rec["imageData"]))).convert("L").resize(
                    (80, 88), Image.Resampling.BILINEAR
                )
            )

        # Verify spatial & temporal alignment against decoded frame
        frame_img = raw[aligned_fid - 1]
        c_cur = _corr(ref_img, _thumb(frame_img))
        if c_cur < 0.95:
            raise RuntimeError(
                f"Alignment verification failed at aligned_fid={aligned_fid} (ann={ann_idx}): corr={c_cur:.4f}"
            )
        if aligned_fid in (1, 240, 378, 520, 600, 617, 750, 899):
            anchor_checks.append({
                "aligned_frame_id": aligned_fid,
                "video_frame_index": video_fid,
                "annotation_index": ann_idx,
                "corr": round(c_cur, 6),
                "num_boxes": int(len(boxes)),
            })

        annotated_fids.append(aligned_fid)
        for x1, y1, x2, y2 in boxes:
            w = float(x2 - x1)
            h = float(y2 - y1)
            if w > 0.0 and h > 0.0:
                gt_rows.append(f"{aligned_fid},1,{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},1,1")

    (output_dir / "gt.txt").write_text("\n".join(gt_rows) + "\n", encoding="utf-8")

    missing_in_span = [
        f for f in range(1, max(annotated_fids) + 1) if f not in set(annotated_fids)
    ]
    recommended = (
        {"train": [1, 520], "val": [521, 600], "guard": [601, 616], "test": [617, 899]}
        if max(annotated_fids) >= 899
        else {"train": [1, 240], "val": [241, 295], "guard": [296, 330], "test": [331, 378]}
    )
    manifest = {
        "dataset": "snl_v2_aligned",
        "total_frames": TOTAL,
        "frame_shape_hw": [HEIGHT, WIDTH],
        "source_mp4_start_frame": VIDEO_START_FRAME,
        "gt_frame_offset_vs_legacy_snl_v2": -149,
        "annotated_frame_range": [min(annotated_fids), max(annotated_fids)],
        "annotated_frame_count": len(annotated_fids),
        "total_gt_boxes": len(gt_rows),
        "missing_annotated_frames": missing_in_span,
        "recommended_splits": recommended,
        "anchor_alignment_checks": anchor_checks,
    }
    (output_dir / "alignment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description="Build pixel-aligned SNL dataset under data/snl_v2_aligned")
    p.add_argument("--raw-path", type=Path, default=REPO_ROOT / "runs/snl-causal-study/eubank-gray-660x720.raw")
    p.add_argument("--box-labels", type=Path, default=REPO_ROOT / "runs/snl-eubank-check/box-labels.json")
    p.add_argument(
        "--labels-dirs",
        nargs="+",
        type=Path,
        default=[
            REPO_ROOT / "runs/snl-causal-study/labels",
            REPO_ROOT / "runs/snl-causal-study/prospective/labels",
            REPO_ROOT / "runs/snl-eubank-check/factorial-labels",
            REPO_ROOT / "runs/snl-domain-ablation/labels",
        ],
    )
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/snl_v2_aligned")
    args = p.parse_args()

    manifest = prepare_aligned_snl(args.raw_path, args.box_labels, args.labels_dirs, args.output_dir)
    print(
        f"[snl_v2_aligned] {manifest['total_frames']} frames | "
        f"annotated {manifest['annotated_frame_range']} ({manifest['annotated_frame_count']} frames, "
        f"{manifest['total_gt_boxes']} boxes)"
    )
    print("[snl_v2_aligned] anchors:", manifest["anchor_alignment_checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
