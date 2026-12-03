#!/usr/bin/env python3
"""Unified CLI entrypoint for Video-SAR v2.0 simulation & benchmark evaluation.

Examples:
    python3 scripts/run_benchmark.py --mode smoke --output-dir outputs/smoke
    python3 scripts/run_benchmark.py --mode simulate --mwp-enabled --output-dir outputs/mwp_ablation
    python3 scripts/run_benchmark.py --mode eval-vsmb --data-root /path/to/VSMB --output-dir outputs/vsmb
    python3 scripts/run_benchmark.py --mode eval-snl --data-root /path/to/SNL --output-dir outputs/snl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

# Ensure repository root is importable when executed directly as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.config import DatasetConfig, MAPSConfig, MWPConfig, SimulationConfig, VideoSARConfig
from videosar.datasets.base import load_grayscale_frame
from videosar.datasets.snl import SNLDataset
from videosar.datasets.vsmb import VSMBDataset
from videosar.detectors import get_detector, list_detectors
from videosar.experiment import ExperimentRunner
from videosar.schema import RuntimePipelineConfig
from videosar.simulation import VideoSARSimulator
from videosar.tracker import SOTrackTracker, detect_moving_shadows_baseline, interpolate_track_gaps
from videosar.metrics import BoxDetection, evaluate_kinematics_error, evaluate_pixel_mask_metrics


def _run_tracker_on_detections(detections, num_frames: int):
    scores = [d.score for d in detections]
    hi = float(np.percentile(scores, 35)) if scores else 0.35
    tracker = SOTrackTracker(high_thresh=max(0.22, hi), low_thresh=min(0.18, hi * 0.6), min_hits=2, min_disp_px=1.0)
    by_frame = {}
    for d in detections:
        by_frame.setdefault(d.frame_id, []).append(d)
    raw = []
    for fid in range(1, num_frames + 1):
        raw.extend(tracker.update(fid, by_frame.get(fid, [])))
    return interpolate_track_gaps(raw, max_gap=3)


def _flatten_detections(per_frame) -> list:
    """Flatten ``List[List[BoxDetection]]`` from a detector into a flat list."""
    return [det for frame_dets in per_frame for det in frame_dets]


def _record_detector_metadata(artifacts: dict, detector_name: str) -> None:
    """Add the selected detector name to the reproducibility snapshots.

    Injects a single ``detector`` key into ``config.json`` and ``metrics.json``
    without changing any of their existing fields.
    """
    for key in ("config", "metrics"):
        path = artifacts.get(key)
        if path is None:
            continue
        path = Path(path)
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["detector"] = detector_name
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def evaluate_real_dataset(dataset, runner: ExperimentRunner, split_prefix: str, dataset_name: str, detector=None):
    """Run the baseline detector + tracker on every sequence of a real benchmark.

    Each sequence is evaluated as its own ``domain="real"`` split so that no
    frames from different videos are ever pooled. Ground-truth boxes come from
    the dataset's frame-indexed annotations (never from the detector).
    """
    if detector is None:
        detector = get_detector("baseline")
    results = []
    for seq in dataset.sequences:
        frames = np.stack(
            [load_grayscale_frame(p, normalize_db=dataset.normalize_db) for p in seq.frame_paths],
            axis=0,
        )
        num_frames = frames.shape[0]
        if num_frames < 2:
            continue

        ground_truths: list[BoxDetection] = []
        for frame_id in range(1, num_frames + 1):
            ground_truths.extend(seq.annotations_by_frame.get(frame_id, []))

        if hasattr(detector, "predict_sequence_with_masks"):
            per_f, pred_masks = detector.predict_sequence_with_masks(frames)
            raw_dets = _flatten_detections(per_f)
        else:
            pred_masks = None
            raw_dets = _flatten_detections(detector.predict_sequence(frames))
        tracked = _run_tracker_on_detections(raw_dets, num_frames)
        res = runner.evaluate_split(
            split_name=f"{split_prefix}_{seq.sequence_id}",
            domain="real",
            predictions=raw_dets,
            ground_truths=ground_truths,
            num_frames=num_frames,
            tracked_predictions=tracked,
        )
        results.append((seq.sequence_id, res))

    artifacts = runner.save_artifacts()
    return results, artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description="Video-SAR v2.0 Benchmark & Simulation CLI")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional Pydantic YAML/JSON pipeline configuration path.",
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "simulate", "eval-vsmb", "eval-snl"],
        default="smoke",
    )
    parser.add_argument("--data-root", type=str, default="data/vsmb")
    parser.add_argument("--output-dir", type=str, default="outputs/benchmark_run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--num-frames", type=int, default=24)
    parser.add_argument("--mwp-enabled", action="store_true")
    parser.add_argument("--maps-enabled", action="store_true")
    parser.add_argument(
        "--backend",
        choices=["real_bg_injection", "coherent_pulse", "maps_coherent"],
        default="real_bg_injection",
    )
    parser.add_argument("--bg-image", type=str, default=None)
    parser.add_argument(
        "--detector",
        choices=list_detectors(),
        default=None,
        help="Causal shadow detector to use for all modes (default: baseline)",
    )
    args = parser.parse_args()

    if args.config is not None:
        pipe_cfg = RuntimePipelineConfig.load(args.config)
        cfg = pipe_cfg.to_legacy_config()
        detector_name = args.detector or pipe_cfg.detector.name
        detector = get_detector(detector_name, **pipe_cfg.detector_kwargs())
        data_root = pipe_cfg.dataset.root_dir if args.data_root == "data/vsmb" else args.data_root
        out_dir = pipe_cfg.output_dir if args.output_dir == "outputs/benchmark_run" else args.output_dir
        seed = pipe_cfg.seed if args.seed == 42 else args.seed
        mwp_enabled = pipe_cfg.mwp.enabled or args.mwp_enabled
    else:
        detector_name = args.detector or "baseline"
        data_root = args.data_root
        out_dir = args.output_dir
        seed = args.seed
        mwp_enabled = args.mwp_enabled
        cfg = VideoSARConfig(
            experiment_name=f"videosar_{args.mode}",
            seed=seed,
            output_dir=out_dir,
            mwp=MWPConfig(enabled=mwp_enabled),
            maps=MAPSConfig(enabled=args.maps_enabled or (args.backend == "maps_coherent")),
            simulation=SimulationConfig(
                backend=args.backend,
                height=args.resolution,
                width=args.resolution,
                num_frames=args.num_frames,
                seed=seed,
                background_image_path=args.bg_image,
            ),
            dataset=DatasetConfig(root_dir=data_root),
        )
        cfg.validate()
        detector = get_detector(detector_name)

    args.detector = detector_name
    args.data_root = data_root
    args.output_dir = out_dir
    args.seed = seed
    args.mwp_enabled = mwp_enabled
    runner = ExperimentRunner(cfg, run_dir=args.output_dir)

    if args.mode in {"smoke", "simulate"}:
        sim = VideoSARSimulator(cfg.simulation, cfg.radar, cfg.mwp, cfg.maps)
        seq = sim.generate_sequence(sequence_id="sim_ka_curved_01", seed=args.seed)
        if args.mode == "simulate":
            seq.export_mot_directory(Path(args.output_dir) / "simulated_mot")

        raw_dets = _flatten_detections(detector.predict_sequence(seq.frames))
        tracked = _run_tracker_on_detections(raw_dets, num_frames=seq.frames.shape[0])
        kin_eval = evaluate_kinematics_error(
            tracked,
            seq.kinematics,
            pixel_spacing_m=cfg.radar.pixel_spacing_m,
            frame_rate_hz=cfg.radar.frame_rate_hz,
            method="poly2",
        )
        px_eval = None
        if hasattr(detector, "predict_sequence_with_masks"):
            _, pred_m = detector.predict_sequence_with_masks(seq.frames)
            px_eval = evaluate_pixel_mask_metrics(pred_m, seq.shadow_masks, static_distractor_mask=seq.static_distractor_mask)
        res = runner.evaluate_split(
            split_name="synthetic_ka_baseline" + ("_mwp" if args.mwp_enabled else ""),
            domain="synthetic",
            predictions=raw_dets,
            ground_truths=seq.ground_truths,
            num_frames=seq.frames.shape[0],
            tracked_predictions=tracked,
            pixel_metrics=px_eval,
            kinematics_metrics=kin_eval,
        )
        artifacts = runner.save_artifacts()
        _record_detector_metadata(artifacts, args.detector)
        print(
            f"[{args.mode}] mAP@0.5={res['map_50']:.4f} | mAP@0.3={res['map_30']:.4f} | "
            f"FA/frame={res['fa_per_frame_50']:.3f} | MOTA={res['mot']['mota']:.4f} | "
            f"IDF1={res['mot']['idf1']:.4f} | HOTA={res['mot']['hota']:.4f}"
        )
        print(f"Saved artifacts to: {artifacts['metrics'].parent}")
        return 0

    if args.mode == "eval-vsmb":
        vsmb_dir = Path(args.data_root)
        if not vsmb_dir.is_dir():
            print(
                f"[eval-vsmb] VSMB dataset directory not found: {vsmb_dir}\n"
                "Official VSMB release (45 videos, 4,394 frames):\n"
                "  Repo: https://github.com/softwarePupil/VSMB\n"
                "  Note: The README Baidu Netdisk link has been canceled/expired (see Issues #2-#5).\n"
                "  Request a fresh link by emailing author Haoxiang Chen: hxchen1230@buaa.edu.cn\n"
                "  (include your name, affiliation, intended use, and contact info).\n"
                f"Extract into '{vsmb_dir}/<seq>/img1/*.png' + 'gt/gt.txt' and re-run.",
                file=sys.stderr,
            )
            return 1
        ds = VSMBDataset(
            root_dir=args.data_root,
            split="test",
            tile_size=1024,
            tile_overlap=0,
            normalize_db=(args.detector == "baseline"),
        )
        results, artifacts = evaluate_real_dataset(ds, runner, "vsmb", "vsmb", detector)
        _record_detector_metadata(artifacts, args.detector)
        if not results:
            print(f"[eval-vsmb] no test sequences with >=2 frames under {args.data_root}")
        for seq_id, res in results:
            print(
                f"[eval-vsmb:{seq_id}] mAP@0.5={res['map_50']:.4f} | "
                f"mAP@0.3={res['map_30']:.4f} | FA/frame={res['fa_per_frame_50']:.3f} | "
                f"MOTA={res['mot']['mota']:.4f}"
            )
        print(f"Saved artifacts to: {artifacts['metrics'].parent}")
        return 0

    if args.mode == "eval-snl":
        ds = SNLDataset(
            root_dir=args.data_root,
            split="test",
            normalize_db=(args.detector == "baseline"),
        )
        results, artifacts = evaluate_real_dataset(ds, runner, "snl", "snl", detector)
        _record_detector_metadata(artifacts, args.detector)
        if not results:
            print(f"[eval-snl] no test frames under {args.data_root}")
        for seq_id, res in results:
            print(
                f"[eval-snl:{seq_id}] mAP@0.5={res['map_50']:.4f} | "
                f"mAP@0.3={res['map_30']:.4f} | FA/frame={res['fa_per_frame_50']:.3f} | "
                f"MOTA={res['mot']['mota']:.4f}"
            )
        print(f"Saved artifacts to: {artifacts['metrics'].parent}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
