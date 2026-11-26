"""Sandia National Laboratories (SNL) Eubank Gate Ka-band Video-SAR dataset loader.

Reference:
- Footage: https://www.sandia.gov/app/uploads/sites/124/2021/08/eubankgateandtrafficvideosar.mp4
- Protocol: 660x720, 900 consecutive frames; standard split frames 1-600 train,
  601-900 test (with an explicit temporal guard gap so causal sliding windows
  never cross the train/test boundary).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import warnings
import cv2
import numpy as np

from videosar.datasets.base import SequenceRecord, VideoSARSequenceDataset
from videosar.datasets.vsmb import parse_mot_or_darklabel_gt
from videosar.metrics import BoxDetection

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def extract_snl_mp4_to_frames(mp4_path: str | Path, out_dir: str | Path) -> List[Path]:
    """Utility to unpack SNL Eubank Gate MP4 footage into numbered PNG frames."""
    src = Path(mp4_path)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open SNL video file: {src}")

    saved: List[Path] = []
    idx = 1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            frame_path = dst / f"frame_{idx:04d}.png"
            cv2.imwrite(str(frame_path), gray)
            saved.append(frame_path)
            idx += 1
    finally:
        cap.release()
    return saved


class SNLDataset(VideoSARSequenceDataset):
    """SNL Eubank Gate Ka-band Video-SAR dataset with temporal guard-gap splitting.

    All frame boundaries are 1-based. Default reproduces the standard protocol
    (train 1..600, guard 601..616, test 617..end). For the annotated subset
    (GT covers 150..527) pass e.g. ``train_start_frame=150``,
    ``train_end_frame=399``, ``guard_gap_frames=16``, ``test_end_frame=527`` to
    obtain train 150..399 / guard 400..415 / test 416..527.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "test",
        gt_path: Optional[str | Path] = None,
        train_end_frame: int = 600,
        guard_gap_frames: int = 16,
        train_start_frame: int = 1,
        test_end_frame: Optional[int] = None,
        gt_frame_offset: int = 0,
        window_size: int = 5,
        window_stride: int = 1,
        tile_size: int = 512,
        tile_overlap: int = 64,
        normalize_db: bool = True,
        return_tensors: str = "numpy",
    ) -> None:
        if split not in {"train", "test", "all"}:
            raise ValueError(f"Unsupported SNL split '{split}'. Expected train/test/all.")

        root = Path(root_dir)
        frames_dir = root / "frames" if (root / "frames").is_dir() else root
        all_frames = sorted(
            p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if not all_frames:
            raise FileNotFoundError(
                f"No image frames found under {frames_dir}. "
                "Use extract_snl_mp4_to_frames() to unpack the SNL MP4 first."
            )

        if gt_path is not None:
            resolved_gt = Path(gt_path)
        else:
            candidates = [root / "gt.txt", root / "gt" / "gt.txt", root / "annotations.csv"]
            resolved_gt = next((p for p in candidates if p.exists()), None)  # type: ignore[assignment]

        raw_ann: Dict[int, List[BoxDetection]] = (
            parse_mot_or_darklabel_gt(resolved_gt) if resolved_gt is not None else {}
        )
        if gt_frame_offset != 0 and raw_ann:
            shifted_ann: Dict[int, List[BoxDetection]] = {}
            for fid, boxes in raw_ann.items():
                new_fid = fid + int(gt_frame_offset)
                if new_fid < 1:
                    continue
                shifted_ann[new_fid] = [
                    BoxDetection(
                        frame_id=new_fid,
                        x1=b.x1,
                        y1=b.y1,
                        x2=b.x2,
                        y2=b.y2,
                        score=b.score,
                        class_id=b.class_id,
                        track_id=b.track_id,
                    )
                    for b in boxes
                ]
            raw_ann = shifted_ann

        # Temporal block split with guard gap to prevent window-overlap leakage.
        # All frame arguments are 1-based (matching GT frame_id and file names);
        # internally we slice the 0-based ``all_frames`` list.
        n_total = len(all_frames)
        train_start_idx = max(0, int(train_start_frame) - 1)
        train_end_idx = min(int(train_end_frame), n_total)       # inclusive 1-based end
        test_start_idx = min(train_end_idx + guard_gap_frames, n_total)
        test_end_idx = min(int(test_end_frame), n_total) if test_end_frame is not None else n_total

        if train_start_idx >= train_end_idx:
            raise ValueError(
                f"Invalid SNL train window: frames {train_start_frame}..{train_end_frame} "
                f"(n_frames={n_total})."
            )
        if test_start_idx >= test_end_idx:
            raise ValueError(
                f"Invalid SNL test window: frames {test_start_idx + 1}..{test_end_idx} "
                f"after guard gap {guard_gap_frames}."
            )

        if split == "train":
            selected_indices = list(range(train_start_idx, train_end_idx))
        elif split == "test":
            selected_indices = list(range(test_start_idx, test_end_idx))
        else:
            selected_indices = list(range(train_start_idx, test_end_idx))

        selected_frames = [all_frames[i] for i in selected_indices]
        remapped_ann: Dict[int, List[BoxDetection]] = {}
        for new_pos, orig_idx in enumerate(selected_indices, start=1):
            orig_fid = orig_idx + 1
            if orig_fid in raw_ann:
                remapped_ann[new_pos] = [
                    BoxDetection(
                        frame_id=new_pos,
                        x1=b.x1,
                        y1=b.y1,
                        x2=b.x2,
                        y2=b.y2,
                        score=b.score,
                        class_id=b.class_id,
                        track_id=b.track_id,
                    )
                    for b in raw_ann[orig_fid]
                ]

        if raw_ann and not remapped_ann:
            min_gt, max_gt = min(raw_ann), max(raw_ann)
            min_sel, max_sel = selected_indices[0] + 1, selected_indices[-1] + 1
            warnings.warn(
                f"SNLDataset split='{split}' selected frame indices {min_sel}..{max_sel}, "
                f"which contains 0 GT boxes while gt.txt covers {min_gt}..{max_gt}. "
                "Verify whether gt_frame_offset is needed.",
                UserWarning,
                stacklevel=2,
            )

        self.split = split
        self.original_frame_indices = [i + 1 for i in selected_indices]
        seq = SequenceRecord(
            sequence_id=f"snl_eubank_gate_{split}",
            frame_paths=selected_frames,
            annotations_by_frame=remapped_ann,
            source="real_snl",
        )
        super().__init__(
            sequences=[seq],
            window_size=window_size,
            window_stride=window_stride,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            normalize_db=normalize_db,
            return_tensors=return_tensors,
        )
