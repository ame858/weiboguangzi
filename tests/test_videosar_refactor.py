"""Comprehensive unit & end-to-end integration tests for Video-SAR v2.0 refactor."""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import math
import tempfile
import unittest
import cv2
import numpy as np

from videosar.config import (
    DatasetConfig,
    MAPSConfig,
    MWPConfig,
    RadarConfig,
    SimulationConfig,
    VideoSARConfig,
)
from videosar.data import verify_no_sequence_leakage
from videosar.detectors import (
    CausalTrackConfirmFilter,
    compute_causal_registered_rgb,
    get_detector,
    list_detectors,
    nms_detections,
)
from videosar.datasets.base import compute_tile_grid, split_sequence_ids
from videosar.datasets.snl import SNLDataset
from videosar.datasets.vsmb import VSMBDataset
from videosar.experiment import ExperimentRunner
from videosar.metrics import (
    BoxDetection,
    evaluate_detection_and_froc,
    evaluate_mot,
    evaluate_pixel_mask_metrics,
    evaluate_kinematics_error,
    fit_local_polynomial_kinematics,
)
from videosar.mwp import MicrowavePhotonicsChannel
from videosar.maps import ChannelErrors, MAPSProcessor, analyze_point_target_maps
from videosar.proposal_data import (
    LegacyProposalDataRemovedError,
    load_proposal_dataset,
)
from videosar.simulation import VideoSARSimulator
from videosar.spd_seg import (
    build_spd_shadow_model,
    decode_spd_outputs,
    extract_causal_multiscale_features,
    make_box_supervision_targets,
    make_gaussian_center_targets,
    spd_loss,
)
from videosar.tracker import (
    ByteTrackLite,
    SOTrackTracker,
    detect_moving_shadows_baseline,
    detect_multi_interval_shadows_baseline,
    detect_low_intensity_threshold_baseline,
    interpolate_track_gaps,
)


class TestVideoSARRefactor(unittest.TestCase):
    def test_legacy_proposal_data_is_disabled(self) -> None:
        with self.assertWarns(DeprecationWarning):
            with self.assertRaises(LegacyProposalDataRemovedError):
                load_proposal_dataset()

    def test_config_rejects_legacy_low_resolution_and_mixed_eval(self) -> None:
        with self.assertRaises(ValueError):
            SimulationConfig(height=96, width=64).validate()

        cfg = VideoSARConfig()
        cfg.evaluation.allow_mixed_synthetic_real = True
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_empty_scene_metrics_produce_no_nans(self) -> None:
        false_alarms = [
            BoxDetection(frame_id=1, x1=10, y1=10, x2=24, y2=24, score=0.9),
            BoxDetection(frame_id=3, x1=50, y1=50, x2=66, y2=66, score=0.7),
        ]
        det = evaluate_detection_and_froc(
            predictions=false_alarms,
            ground_truths=[],
            num_frames=10,
            iou_threshold=0.5,
        )
        self.assertTrue(det["empty_scene"])
        self.assertAlmostEqual(float(det["fa_per_frame"]), 0.2, places=6)
        self.assertFalse(math.isnan(float(det["ap"])))
        self.assertFalse(math.isnan(float(det["precision"])))

        mot = evaluate_mot(predictions=false_alarms, ground_truths=[])
        for v in mot.values():
            self.assertFalse(math.isnan(float(v)))

    def test_experiment_runner_forbids_mixed_domain_pooling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = VideoSARConfig(experiment_name="guard_test", output_dir=tmp)
            runner = ExperimentRunner(cfg, run_dir=Path(tmp) / "run1")
            box = BoxDetection(frame_id=1, x1=10, y1=10, x2=30, y2=30, score=0.9, track_id=1)

            runner.evaluate_split("vsmb_test", "real", [box], [box], num_frames=1)
            runner.evaluate_split("sim_ka", "synthetic", [box], [box], num_frames=1)

            with self.assertRaises(ValueError):
                runner.assert_no_mixed_pooling(["vsmb_test", "sim_ka"])

            with self.assertRaises(ValueError):
                runner.evaluate_split("bad", "mixed", [box], [box], num_frames=1)

            paths = runner.save_artifacts()
            payload = json.loads(paths["metrics"].read_text(encoding="utf-8"))
            self.assertIn("vsmb_test", payload["real_blind_eval"])
            self.assertIn("sim_ka", payload["synthetic_ablation"])
            self.assertTrue(paths["summary"].exists())
            self.assertTrue(paths["froc"].exists())

    def test_sequence_id_split_and_vsmb_snl_loaders(self) -> None:
        seq_ids = [f"vsmb_seq_{i:02d}" for i in range(10)]
        splits = split_sequence_ids(seq_ids, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=7)
        counts = verify_no_sequence_leakage(splits["train"], splits["val"], splits["test"])
        self.assertEqual(sum(counts.values()), 10)

        tiles = compute_tile_grid(1024, 1024, tile_size=512, overlap=64)
        self.assertGreaterEqual(len(tiles), 4)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create 4 mini VSMB sequences (640x640) with MOT gt.txt
            for s_idx in range(4):
                seq_dir = root / "vsmb" / f"seq_{s_idx:02d}"
                img_dir = seq_dir / "img1"
                gt_dir = seq_dir / "gt"
                img_dir.mkdir(parents=True)
                gt_dir.mkdir(parents=True)
                gt_rows = []
                for f in range(1, 8):
                    frame = np.full((640, 640), 120, dtype=np.uint8)
                    cv2.imwrite(str(img_dir / f"{f:06d}.png"), frame)
                    gt_rows.append(f"{f},1,{40 + f * 4},100,24,18,1,car,1.0")
                (gt_dir / "gt.txt").write_text("\n".join(gt_rows) + "\n", encoding="utf-8")

            ds_train = VSMBDataset(root / "vsmb", split="train", window_size=5, tile_size=512, tile_overlap=64)
            ds_test = VSMBDataset(root / "vsmb", split="test", window_size=5, tile_size=512, tile_overlap=64)
            verify_no_sequence_leakage(ds_train.sequence_ids, [], ds_test.sequence_ids)
            sample = ds_train[0]
            self.assertEqual(sample.frames.shape, (5, 512, 512))
            self.assertEqual(len(sample.frame_indices), 5)
            # Causal window check: strictly non-decreasing and ends at current frame
            self.assertEqual(sample.frame_indices, sorted(sample.frame_indices))

            # Create mini SNL directory (30 frames) with temporal guard gap
            snl_frames = root / "snl" / "frames"
            snl_frames.mkdir(parents=True)
            snl_gt = []
            for f in range(1, 31):
                cv2.imwrite(str(snl_frames / f"frame_{f:04d}.png"), np.full((320, 360), 100, dtype=np.uint8))
                snl_gt.append(f"{f},1,{30 + f * 2},120,16,12,1,1,1.0")
            (root / "snl" / "gt.txt").write_text("\n".join(snl_gt) + "\n", encoding="utf-8")

            snl_train = SNLDataset(root / "snl", split="train", train_end_frame=18, guard_gap_frames=4, window_size=5)
            snl_test = SNLDataset(root / "snl", split="test", train_end_frame=18, guard_gap_frames=4, window_size=5)
            self.assertEqual(max(snl_train.original_frame_indices), 18)
            self.assertEqual(min(snl_test.original_frame_indices), 23)
            self.assertTrue(len(snl_test) > 0)

            # Verify gt_frame_offset repairs shifted GT frame IDs cleanly
            shifted_gt = "\n".join(f"{f + 149},1,{30 + f * 2},120,16,12,1,1,1.0" for f in range(1, 31))
            (root / "snl" / "shifted_gt.txt").write_text(shifted_gt + "\n", encoding="utf-8")
            snl_shifted = SNLDataset(
                root / "snl", split="test", gt_path=root / "snl" / "shifted_gt.txt",
                train_end_frame=18, guard_gap_frames=4, gt_frame_offset=-149, window_size=5,
            )
            self.assertTrue(len(snl_shifted.sequences[0].annotations_by_frame) > 0)

    def test_eval_vsmb_writes_real_only_blind_metrics(self) -> None:
        """eval-vsmb logic must populate real_blind_eval and leave synthetic_ablation empty."""
        import importlib.util

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        spec = importlib.util.spec_from_file_location("run_benchmark", scripts_dir / "run_benchmark.py")
        self.assertIsNotNone(spec and spec.loader)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vsmb_root = root / "vsmb"
            # 4 mini sequences so the 70/15/15 split yields a non-empty test partition.
            for s_idx in range(4):
                seq_dir = vsmb_root / f"seq_{s_idx:02d}"
                img_dir = seq_dir / "img1"
                gt_dir = seq_dir / "gt"
                img_dir.mkdir(parents=True)
                gt_dir.mkdir(parents=True)
                gt_rows = []
                for f in range(1, 9):
                    frame = np.full((128, 128), 100 + s_idx * 10, dtype=np.uint8)
                    cv2.imwrite(str(img_dir / f"{f:06d}.png"), frame)
                    gt_rows.append(f"{f},1,20,20,16,12,1,car,1.0")
                (gt_dir / "gt.txt").write_text("\n".join(gt_rows) + "\n", encoding="utf-8")

            cfg = VideoSARConfig(
                experiment_name="vsmb_blind_test",
                seed=7,
                output_dir=str(root / "out"),
                dataset=DatasetConfig(root_dir=str(vsmb_root), split_seed=7),
            )
            runner = ExperimentRunner(cfg, run_dir=root / "out")
            ds = VSMBDataset(root_dir=vsmb_root, split="test", tile_size=128, tile_overlap=0, split_seed=7)
            results, artifacts = mod.evaluate_real_dataset(ds, runner, "vsmb", "vsmb")

            self.assertGreater(len(results), 0)
            self.assertTrue(artifacts["metrics"].exists())
            payload = json.loads((root / "out" / "metrics.json").read_text(encoding="utf-8"))
            self.assertGreater(len(payload["real_blind_eval"]), 0)
            self.assertEqual(payload["synthetic_ablation"], {})
            for name in ("config", "summary", "froc"):
                self.assertTrue(artifacts[name].exists())

    def test_simulation_mwp_and_end_to_end_tracking(self) -> None:
        sim_cfg = SimulationConfig(height=256, width=256, num_frames=16, min_targets=3, max_targets=5, seed=123)
        sim_clean = VideoSARSimulator(sim_cfg, RadarConfig(), MWPConfig(enabled=False))
        seq_clean = sim_clean.generate_sequence("sim_clean", seed=123)
        self.assertEqual(seq_clean.frames.shape, (16, 256, 256))
        self.assertGreater(len(seq_clean.ground_truths), 0)
        self.assertEqual(len(seq_clean.static_distractors), sim_cfg.num_static_distractors)

        # Test circular SAR rotation simulator option preserves finite frames and rotated GT
        rot_cfg = SimulationConfig(
            height=256, width=256, num_frames=8, min_targets=2, max_targets=3,
            rotation_deg_per_frame=0.5, seed=321,
        )
        seq_rot = VideoSARSimulator(rot_cfg, RadarConfig(), MWPConfig(enabled=False)).generate_sequence("sim_rot", seed=321)
        self.assertEqual(seq_rot.frames.shape, (8, 256, 256))
        self.assertGreater(len(seq_rot.ground_truths), 0)
        self.assertAlmostEqual(float(seq_rot.metadata["rotation_deg_per_frame"]), 0.5)

        # Verify MWP channel measurably perturbs complex echoes & is reproducible
        mwp = MicrowavePhotonicsChannel(MWPConfig(enabled=True))
        iq = np.exp(1j * np.linspace(0, 8 * np.pi, 512))
        deg1, diag1 = mwp.apply(iq, rng=np.random.default_rng(99))
        deg2, _ = mwp.apply(iq, rng=np.random.default_rng(99))
        np.testing.assert_allclose(deg1, deg2)
        self.assertGreater(diag1["evm_rms"], 0.0)

        # End-to-end detection + ByteTrackLite + FROC/MOT
        dets = detect_moving_shadows_baseline(seq_clean.frames)
        tracker = ByteTrackLite()
        by_f = {}
        for d in dets:
            by_f.setdefault(d.frame_id, []).append(d)
        tracked = []
        for fid in range(1, seq_clean.frames.shape[0] + 1):
            tracked.extend(tracker.update(fid, by_f.get(fid, [])))

        det_res = evaluate_detection_and_froc(dets, seq_clean.ground_truths, num_frames=16, iou_threshold=0.3)
        mot_res = evaluate_mot(tracked, seq_clean.ground_truths, iou_threshold=0.3)
        self.assertGreater(float(det_res["ap"]), 0.0)
        self.assertGreaterEqual(float(mot_res["hota"]), 0.0)


class TestCausalEvaluationContract(unittest.TestCase):
    """Protocol rules carried over from the SNL research branch.

    These are invariants, not model-quality checks: no detector may read future
    frames, blocks must be split by time, and normalization statistics must come
    from the training partition only.
    """

    def test_detector_is_strictly_causal(self) -> None:
        """Changing any future frame must not alter detections on earlier frames."""
        rng = np.random.default_rng(58)
        frames = rng.integers(0, 170, (24, 32, 32), dtype=np.uint8)
        check_frame = 12  # 0-based; frames after this index are "future"

        baseline = detect_moving_shadows_baseline(frames)
        tampered = frames.copy()
        tampered[check_frame + 1:] = rng.integers(180, 255, tampered[check_frame + 1:].shape, dtype=np.uint8)
        after = detect_moving_shadows_baseline(tampered)

        def positions(dets):
            return sorted((d.frame_id, d.x1, d.y1, d.x2, d.y2, d.score) for d in dets
                          if d.frame_id <= check_frame)

        self.assertEqual(positions(baseline), positions(after),
                         "Future frames changed detections at or before the current frame")

    def test_temporal_block_split_has_guard_gap(self) -> None:
        """Frame-block splits must never overlap, and the guard gap is respected."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "frames"
            frames_dir.mkdir()
            for i in range(1, 41):
                cv2.imwrite(str(frames_dir / f"frame_{i:04d}.png"), np.full((16, 16), i, np.uint8))
            train = SNLDataset(root, split="train", train_end_frame=24, guard_gap_frames=4,
                               window_size=3, tile_size=16, tile_overlap=0)
            test = SNLDataset(root, split="test", train_end_frame=24, guard_gap_frames=4,
                              window_size=3, tile_size=16, tile_overlap=0)
            self.assertEqual(max(train.original_frame_indices), 24)
            self.assertEqual(min(test.original_frame_indices), 29)
            self.assertTrue(set(train.original_frame_indices).isdisjoint(test.original_frame_indices))

    def test_normalization_uses_training_statistics_only(self) -> None:
        """Fitted normalization must ignore held-out frames entirely.

        v2.0 currently only has stateless per-frame normalization (normalize_db),
        so there is no fitted statistic to audit yet. This test guards the
        contract once a train-fitted normalizer is added: it must expose fit over
        training frames and apply without refitting on hold-out frames.
        """
        try:
            from videosar.datasets.base import fit_normalization_stats, apply_normalization
        except ImportError:
            self.skipTest("v2.0 has no train-fitted normalizer yet; contract pending implementation")

        train = np.array([[[10, 20], [30, 40]], [[20, 30], [40, 50]]], dtype=np.float32)
        held_out = np.full((2, 2), 250.0, dtype=np.float32)
        stats = fit_normalization_stats([train])
        first = apply_normalization(held_out, stats).copy()
        contaminated = fit_normalization_stats([train, held_out])
        self.assertNotAlmostEqual(float(contaminated["mean"]), float(stats["mean"]))
        np.testing.assert_array_equal(apply_normalization(held_out, stats), first)


class TestDetectorRegistry(unittest.TestCase):
    """Registry lookups and the strict no-future-leakage guarantee of detectors."""

    def test_registry_lists_baseline_and_rejects_unknown(self) -> None:
        self.assertIn("baseline", list_detectors())
        self.assertIn("multi_interval_baseline", list_detectors())
        self.assertIn("yolo11_p2_registered", list_detectors())
        self.assertIn("yolo11_p2_tracked", list_detectors())
        self.assertIn("unet_temporal_causal", list_detectors())
        self.assertIn("spd_unet_causal", list_detectors())
        self.assertIn("radar_center_causal", list_detectors())
        self.assertIn("radar_center_tbd", list_detectors())
        self.assertIn("spd_unet_tbd", list_detectors())
        self.assertIn("yolo11_p2_tbd", list_detectors())
        detector = get_detector("baseline")
        self.assertEqual(detector.name, "baseline")
        with self.assertRaises(ValueError):
            get_detector("unknown")

    def test_registered_features_and_nms_are_strictly_causal(self) -> None:
        rng = np.random.default_rng(77)
        frames_a = rng.integers(30, 180, size=(12, 64, 64), dtype=np.uint8)
        frames_a[1, 20:30, 20:30] = 5  # dark shadow appearing on frame 1 (cold-start test)
        frames_b = frames_a.copy()
        frames_b[8:] = 250

        feat_a = compute_causal_registered_rgb(frames_a, profile="registered")
        feat_b = compute_causal_registered_rgb(frames_b, profile="registered")
        np.testing.assert_array_equal(feat_a[:8], feat_b[:8])
        # Cold-start: frame 1 must already emit causal motion signal before lag=6
        self.assertGreater(int(feat_a[1, 20:30, 20:30, 1].max()), 0)

        # Track confirmation filter rejects stationary weak clutter and keeps moving targets
        tf = CausalTrackConfirmFilter(high_conf=0.35, low_conf=0.20, min_hits=2, min_disp_px=2.0, max_dist_px=12.0)
        static_det = [BoxDetection(1, 10, 10, 18, 20, 0.25, 0, -1)]
        moving_seq = [
            [BoxDetection(1, 40, 40, 48, 50, 0.25, 0, -1), static_det[0]],
            [BoxDetection(2, 44, 40, 52, 50, 0.25, 0, -1), BoxDetection(2, 10, 10, 18, 20, 0.25, 0, -1)],
        ]
        out1 = tf.update(1, moving_seq[0])
        out2 = tf.update(2, moving_seq[1])
        self.assertEqual(len(out1), 0)  # weak detections wait for confirmation
        self.assertEqual(len(out2), 1)  # stationary weak box rejected; moving box confirmed
        self.assertAlmostEqual(out2[0].x1, 44.0)

        boxes = [
            BoxDetection(frame_id=1, x1=10, y1=10, x2=20, y2=20, score=0.9),
            BoxDetection(frame_id=1, x1=11, y1=11, x2=21, y2=21, score=0.4),
            BoxDetection(frame_id=1, x1=40, y1=40, x2=50, y2=50, score=0.7),
        ]
        kept = nms_detections(boxes, iou_thresh=0.45)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0].score, 0.9)

    def test_predict_sequence_is_strictly_causal(self) -> None:
        """Corrupting frames 8..11 must not change the outputs for frames 0..7."""
        rng = np.random.default_rng(1234)
        frames_a = rng.integers(0, 180, size=(12, 48, 48), dtype=np.int16).astype(np.float32)
        frames_b = frames_a.copy()
        frames_b[8:] = np.float32(255.0)  # float32 avoids uint8 overflow on extremes

        detector = get_detector("baseline")
        out_a = detector.predict_sequence(frames_a)
        out_b = detector.predict_sequence(frames_b)

        self.assertEqual(len(out_a), 12)
        self.assertEqual(len(out_b), 12)
        for t in range(8):
            self.assertEqual(
                len(out_a[t]), len(out_b[t]), f"detection count changed at frame {t}"
            )
            for da, db in zip(out_a[t], out_b[t]):
                self.assertEqual(
                    (da.x1, da.y1, da.x2, da.y2),
                    (db.x1, db.y1, db.x2, db.y2),
                    f"coordinates changed at frame {t}",
                )
                self.assertEqual(da.score, db.score, f"confidence changed at frame {t}")


    def test_export_mot_directory_writes_all_truth_products(self) -> None:
        cfg = SimulationConfig(height=256, width=256, num_frames=6, num_static_distractors=2, seed=3)
        seq = VideoSARSimulator(cfg).generate_sequence("truth_seq", seed=3)
        self.assertEqual(seq.shadow_masks.shape, (6, 256, 256))
        self.assertEqual(set(np.unique(seq.shadow_masks)), {0, 255})
        self.assertEqual(seq.static_distractor_mask.shape, (256, 256))
        self.assertGreater(len(seq.kinematics), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = seq.export_mot_directory(tmp)
            expected = [
                "img1", "gt/gt.txt", "masks", "static_distractor_mask.png",
                "kinematics.csv", "meta.json",
            ]
            for rel in expected:
                self.assertTrue((root / rel).exists(), rel)
            self.assertEqual(len(list((root / "masks").glob("*.png"))), 6)
            kin_header = (root / "kinematics.csv").read_text(encoding="utf-8").splitlines()[0]
            self.assertEqual(
                kin_header,
                "frame_id,track_id,x_px,y_px,v_mps,theta_rad,motion_state",
            )

    def test_build_proposal_dataset_smoke_splits_and_train_only_norm(self) -> None:
        import importlib.util

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        spec = importlib.util.spec_from_file_location("build_proposal_dataset", scripts_dir / "build_proposal_dataset.py")
        self.assertIsNotNone(spec and spec.loader)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]

        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(
                output_dir=str(Path(tmp) / "out"),
                resolution=256,
                num_frames=8,
                seed=11,
                snl_train_frames_dir=None,
                smoke_scale=True,
            )
            manifest = mod.build_dataset(args)
            self.assertEqual(manifest["total_sequences"], 12)
            self.assertEqual(manifest["total_frames"], 96)
            all_ids = [r["sequence_id"] for recs in manifest["splits"].values() for r in recs]
            self.assertEqual(len(all_ids), len(set(all_ids)))
            self.assertEqual(
                set(manifest["splits"]),
                {"id_train", "id_val", "id_test", "ood_speed", "ood_background", "ood_mwp_noise"},
            )
            self.assertIn("mean", manifest["train_norm_stats"])
            self.assertTrue((Path(tmp) / "out" / "dataset_manifest.json").exists())

    def test_dual_baselines_return_boxes_and_masks(self) -> None:
        rng = np.random.default_rng(21)
        frames = np.full((6, 96, 96), 0.7, dtype=np.float32)
        # ~17% dark area so the 15th-percentile threshold segments the patch.
        frames[:, 28:68, 28:68] = 0.05  # persistent dark patch (1600 px)
        frames[3, 78:88, 78:88] = 0.02  # transient dark patch

        sboxes, smasks = detect_low_intensity_threshold_baseline(frames, low_percentile=15.0)
        self.assertEqual(smasks.shape, frames.shape)
        self.assertGreater(len(sboxes), 0)
        self.assertTrue(set(np.unique(smasks)).issubset({0, 255}))

        tresult = detect_moving_shadows_baseline(frames, return_masks=True)
        self.assertIsInstance(tresult, tuple)
        tboxes, tmask = tresult  # type: ignore[misc]
        self.assertEqual(tmask.shape, frames.shape)
        self.assertGreater(len(tboxes), 0)
        # Backward-compatible call still returns a bare list.
        self.assertIsInstance(detect_moving_shadows_baseline(frames), list)

    def test_pixel_metrics_no_nan_on_empty_and_distractor(self) -> None:
        empty = np.zeros((3, 48, 48), dtype=np.uint8)
        perfect = evaluate_pixel_mask_metrics(empty, empty)
        self.assertEqual(perfect["pixel_f1"], 1.0)
        self.assertEqual(perfect["region_iou"], 1.0)
        for v in perfect.values():
            self.assertTrue(math.isfinite(float(v)))

        gt = np.zeros((2, 48, 48), dtype=np.uint8)
        gt[:, 5:15, 5:15] = 255
        pred = gt.copy()
        distractor = np.zeros((48, 48), dtype=np.uint8)
        distractor[30:40, 30:40] = 255
        res = evaluate_pixel_mask_metrics(pred, gt, static_distractor_mask=distractor)
        self.assertEqual(res["pixel_f1"], 1.0)
        self.assertEqual(res["static_distractor_fp_rate"], 0.0)
        for v in res.values():
            self.assertTrue(math.isfinite(float(v)))

        pred[:, 30:40, 30:40] = 255  # false positives on distractor
        res2 = evaluate_pixel_mask_metrics(pred, gt, static_distractor_mask=distractor)
        self.assertGreater(res2["static_distractor_fp_rate"], 0.0)

    def test_kinematics_error_finite(self) -> None:
        empty = evaluate_kinematics_error([], [])
        self.assertEqual(empty["speed_mae_mps"], 0.0)
        self.assertEqual(empty["heading_mae_deg"], 0.0)
        self.assertEqual(empty["matched_velocity_samples"], 0.0)

        boxes = [
            BoxDetection(frame_id=1, x1=10, y1=10, x2=20, y2=20, track_id=1),
            BoxDetection(frame_id=2, x1=14, y1=10, x2=24, y2=20, track_id=1),
        ]
        gt = [
            {"frame_id": 1, "x_px": 15.0, "y_px": 15.0, "v_mps": 1.0, "theta_rad": 0.0},
            {"frame_id": 2, "x_px": 19.0, "y_px": 15.0, "v_mps": 0.9, "theta_rad": 0.0},
        ]
        res = evaluate_kinematics_error(boxes, gt, pixel_spacing_m=0.25, frame_rate_hz=5.0)
        self.assertEqual(res["matched_velocity_samples"], 1.0)
        for v in res.values():
            self.assertTrue(math.isfinite(float(v)))

    def test_coherent_pulse_mwp_degrades_contrast_with_linewidth(self) -> None:
        sim_cfg = SimulationConfig(
            backend="coherent_pulse",
            height=256,
            width=256,
            num_frames=6,
            min_targets=2,
            max_targets=2,
            num_static_distractors=1,
            seed=19,
        )
        ideal = VideoSARSimulator(sim_cfg, RadarConfig(), MWPConfig(enabled=False)).generate_sequence("ideal", seed=19)
        narrow = VideoSARSimulator(
            sim_cfg,
            RadarConfig(),
            MWPConfig(enabled=True, laser_linewidth_hz=1.0e3, mzm_modulation_index=0.25, optical_power_mw=10.0),
        ).generate_sequence("narrow", seed=19)
        severe = VideoSARSimulator(
            sim_cfg,
            RadarConfig(),
            MWPConfig(enabled=True, laser_linewidth_hz=1.0e6, mzm_modulation_index=0.85, mzm_bias_drift_rad=0.15, optical_power_mw=2.0),
        ).generate_sequence("severe", seed=19)

        self.assertEqual(ideal.metadata["mwp_mean_evm_rms"], 0.0)
        self.assertGreater(severe.metadata["mwp_mean_evm_rms"], narrow.metadata["mwp_mean_evm_rms"])

        def _contrast(seq) -> float:
            fg = seq.shadow_masks > 127
            bg = ~fg
            return float((seq.frames[bg].mean() - seq.frames[fg].mean()) / max(float(seq.frames[bg].mean()), 1e-6))

        self.assertGreater(_contrast(ideal), _contrast(severe))

    def test_p1_spd_unet_causality_sotrack_and_poly_kinematics(self) -> None:
        import torch

        rng = np.random.default_rng(105)
        frames_a = rng.integers(60, 170, size=(12, 64, 64), dtype=np.uint8)
        frames_a[3, 20:28, 22:30] = 10
        frames_b = frames_a.copy()
        frames_b[8:] = 240

        fa = extract_causal_multiscale_features(frames_a, register=True)
        fb = extract_causal_multiscale_features(frames_b, register=True)
        np.testing.assert_array_equal(fa[:8], fb[:8])

        mi_a = get_detector("multi_interval_baseline").predict_sequence(frames_a)
        mi_b = get_detector("multi_interval_baseline").predict_sequence(frames_b)
        self.assertEqual(len(mi_a[:8]), len(mi_b[:8]))
        for da, db in zip(mi_a[:8], mi_b[:8]):
            self.assertEqual([(x.x1, x.y1, x.x2, x.y2) for x in da], [(x.x1, x.y1, x.x2, x.y2) for x in db])

        model = build_spd_shadow_model(in_channels=8, base_ch=16, center_head=True)
        x_t = torch.from_numpy(fa[:4])
        y_t = torch.zeros((4, 64, 64), dtype=torch.float32)
        y_t[3, 20:28, 22:30] = 1.0
        c_t = torch.from_numpy(make_gaussian_center_targets(y_t.numpy()))
        out = model(x_t)
        self.assertEqual(tuple(out.shape), (4, 2, 64, 64))
        loss = spd_loss(out, y_t, c_t)
        self.assertTrue(math.isfinite(float(loss.detach())))

        # Adjacent target peak splitting + probability-weighted centroids
        mp = np.zeros((1, 64, 64), dtype=np.float32)
        cp = np.zeros((1, 64, 64), dtype=np.float32)
        mp[0, 20:28, 16:36] = 0.85
        cp[0, 24, 20] = 0.90
        cp[0, 24, 32] = 0.92
        boxes, _ = decode_spd_outputs(mp, cp, mask_thresh=0.5, center_thresh=0.4, min_area=6)
        self.assertEqual(len(boxes[0]), 2)
        self.assertIsNotNone(boxes[0][0].cx)

        # Curved track + SOTrackTracker + gap fill + polynomial kinematics accuracy
        tr = SOTrackTracker(high_thresh=0.5, low_thresh=0.2, min_hits=2, min_disp_px=0.5)
        gt_kin = []
        raw_tr = []
        for f in range(1, 15):
            t_s = (f - 1) * 0.2
            x_true = 20.0 + 12.0 * t_s
            y_true = 30.0 + 3.0 * (t_s ** 2)
            vx_true = 12.0 * 0.25
            vy_true = 6.0 * t_s * 0.25
            gt_kin.append({
                "frame_id": f,
                "track_id": 1,
                "x_px": x_true,
                "y_px": y_true,
                "v_mps": float(np.hypot(vx_true, vy_true)),
                "theta_rad": float(np.arctan2(vy_true, vx_true)),
            })
            if f == 7:
                raw_tr.extend(tr.update(f, []))  # inject 1-frame flicker gap
            else:
                raw_tr.extend(
                    tr.update(
                        f,
                        [BoxDetection(f, x_true - 4, y_true - 4, x_true + 4, y_true + 4, 0.85, 0, -1, x_true, y_true)],
                    )
                )
        filled = interpolate_track_gaps(raw_tr, max_gap=2)
        self.assertGreater(len(filled), len(raw_tr))
        kin_res = evaluate_kinematics_error(filled, gt_kin, pixel_spacing_m=0.25, frame_rate_hz=5.0, method="poly2")
        self.assertLess(kin_res["speed_mae_mps"], 0.35)
        self.assertLess(kin_res["heading_mae_deg"], 10.0)

        px_res = evaluate_pixel_mask_metrics(np.zeros((2, 16, 16), dtype=np.uint8), np.zeros((2, 16, 16), dtype=np.uint8))
        self.assertEqual(px_res["ber"], 0.0)

    def test_maps_system_matrix_snr_aasr_tradeoff(self) -> None:
        rad = RadarConfig()
        p_unif = MAPSProcessor(MAPSConfig(enabled=True, nonuniformity_ratio=0.0, reg_gamma=1e-6), rad)
        m_unif = p_unif.compute_system_metrics(n_sub=86)
        self.assertAlmostEqual(m_unif["condition_number_mean"], 1.0, places=3)
        self.assertAlmostEqual(m_unif["snr_loss_db"], 0.0, places=2)
        self.assertLess(m_unif["aasr_db"], -100.0)

        p_nu_low = MAPSProcessor(MAPSConfig(enabled=True, nonuniformity_ratio=0.25, reg_gamma=1e-5), rad)
        p_nu_reg = MAPSProcessor(MAPSConfig(enabled=True, nonuniformity_ratio=0.25, reg_gamma=0.1), rad)
        m_low = p_nu_low.compute_system_metrics(n_sub=86)
        m_reg = p_nu_reg.compute_system_metrics(n_sub=86)
        self.assertGreater(m_low["condition_number_mean"], 1.3)
        self.assertGreater(m_low["snr_loss_db"], 0.2)
        # Regularization reduces noise amplification (lower snr_loss) at the cost of higher AASR
        self.assertLess(m_reg["snr_scaling_factor"], m_low["snr_scaling_factor"])
        self.assertGreater(m_reg["aasr_db"], m_low["aasr_db"])

        # Non-zero moving-target radial velocity induces large ambiguity leakage
        m_mov = p_nu_low.compute_system_metrics(n_sub=86, radial_velocity_mps=1.2)
        self.assertGreater(m_mov["aasr_db"], -20.0)

        with self.assertRaises(ValueError):
            MAPSConfig(enabled=True, nonuniformity_ratio=0.48).validate()

    def test_maps_blind_calibration_mnis_and_l1(self) -> None:
        rad = RadarConfig()
        cfg = MAPSConfig(enabled=True, nonuniformity_ratio=0.22, reg_gamma=1e-4)
        errs = ChannelErrors(
            amplitude_gains=np.array([1.0, 1.12, 0.89]),
            phase_errors_rad=np.array([0.0, 1.15, -0.82]),
            delay_errors_bins=np.array([0.0, 0.48, -0.35]),
        )
        uncal = analyze_point_target_maps(cfg, rad, channel_errors=errs, calibration_method="none", noise_std=1e-3)
        for method in ("mnis", "l1"):
            cal = analyze_point_target_maps(cfg, rad, channel_errors=errs, calibration_method=method, noise_std=1e-3)
            self.assertEqual(cal["peak_idx"], cal["target_idx"])
            self.assertLess(cal["phase_rmse_rad"], 0.05)
            self.assertLess(cal["delay_rmse_bins"], 0.08)
            self.assertLess(cal["gain_mae"], 0.03)
            self.assertLess(cal["pslr_db"], uncal["pslr_db"] - 20.0)

    def test_maps_moving_target_ghost_suppression_and_simulator_backend(self) -> None:
        rad = RadarConfig()
        cfg = MAPSConfig(enabled=True, nonuniformity_ratio=0.22, reg_gamma=1e-4)
        no_sg = analyze_point_target_maps(
            cfg, rad, radial_velocity_mps=1.2, calibration_method="oracle", suppress_ghosts=False, noise_std=1e-3
        )
        with_sg = analyze_point_target_maps(
            cfg, rad, radial_velocity_mps=1.2, calibration_method="oracle", suppress_ghosts=True, noise_std=1e-3
        )
        self.assertEqual(with_sg["peak_idx"], with_sg["target_idx"])
        self.assertGreater(with_sg["ghost_clusters_detected"], 0.0)
        self.assertLess(with_sg["max_ghost_ratio_db"], no_sg["max_ghost_ratio_db"] - 12.0)

        sim_cfg = SimulationConfig(backend="maps_coherent", height=256, width=256, num_frames=4, seed=21)
        mwp_cfg = MWPConfig(enabled=True, laser_linewidth_hz=1000.0, mzm_modulation_index=0.5, optical_power_mw=5.0)
        maps_cfg = MAPSConfig(enabled=True, calibration_method="mnis", ghost_suppression=True)
        seq = VideoSARSimulator(sim_cfg, rad, mwp_cfg, maps_cfg).generate_sequence("test_maps_mwp", seed=21)
        self.assertEqual(seq.frames.shape, (4, 256, 256))
        self.assertGreater(int(np.sum(seq.shadow_masks > 0)), 0)
        self.assertGreater(seq.metadata["mwp_mean_evm_rms"], 0.0)
        self.assertIn("maps", seq.metadata)
        self.assertEqual(seq.metadata["maps"]["num_channels"], 3)
        self.assertTrue(math.isfinite(float(seq.metadata["maps"]["snr_loss_db"])))

    def test_load_v2_sequence_bundle_remaps_gt_on_tail_slice(self) -> None:
        from scripts.detect_v2_sequence import load_v2_sequence_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "seq_snl_like"
            (root / "frames").mkdir(parents=True)
            (root / "masks").mkdir(parents=True)
            (root / "gt").mkdir(parents=True)
            for fid in range(1, 11):
                img = np.zeros((32, 32), dtype=np.uint8)
                cv2.imwrite(str(root / "frames" / f"frame_{fid:04d}.png"), img)
                msk = np.zeros((32, 32), dtype=np.uint8)
                msk[fid : fid + 4, 10:14] = 255
                cv2.imwrite(str(root / "masks" / f"mask_{fid:04d}.png"), msk)
            # Write GT only for frames 7..10 (tail slice) with distinct coordinates
            lines = [f"{fid},1,{10 + fid},20,6,6,1,1,1.0" for fid in range(7, 11)]
            (root / "gt" / "gt.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

            frames, masks, gts, start_idx = load_v2_sequence_bundle(root, max_frames=4, return_start_offset=True)
            self.assertEqual(start_idx, 6)
            self.assertEqual(frames.shape, (4, 32, 32))
            self.assertEqual([g.frame_id for g in gts], [1, 2, 3, 4])
            # Frame 1 of tail slice corresponds to original frame 7 (x1 = 17)
            self.assertAlmostEqual(gts[0].x1, 17.0)
            self.assertTrue(bool(np.any(masks[0, 7:11, 10:14])))

    def test_spd_6ch_offset_diou_and_per_box_supervision(self) -> None:
        import torch

        # Adjacent small vertical SNL-like boxes should remain two distinct peaks (no merge)
        boxes = [[
            BoxDetection(1, 10.3, 20.4, 17.7, 36.6, 1.0, 0, 1),
            BoxDetection(1, 18.2, 21.1, 25.4, 37.3, 1.0, 0, 2),
        ]]
        masks, centers, wh_maps, off_maps = make_box_supervision_targets((64, 64), boxes)
        model = build_spd_shadow_model(in_channels=8, base_ch=16, center_head=True, box_wh_head=True, offset_head=True)
        x = torch.randn(1, 8, 64, 64)
        out = model(x)
        self.assertEqual(tuple(out.shape), (1, 6, 64, 64))
        loss = spd_loss(
            out,
            torch.from_numpy(masks),
            torch.from_numpy(centers),
            torch.from_numpy(wh_maps),
            torch.from_numpy(off_maps),
        )
        self.assertTrue(math.isfinite(float(loss.detach())))

        decoded, _ = decode_spd_outputs(
            np.clip(masks, 0.1, 0.9),
            centers,
            box_wh=wh_maps,
            box_offsets=off_maps,
            mask_thresh=0.4,
            center_thresh=0.5,
        )
        self.assertEqual(len(decoded[0]), 2)
        np.testing.assert_allclose(decoded[0][0].as_xyxy(), [10.3, 20.4, 17.7, 36.6], atol=0.1)

    def test_radar_center_causal_architecture_and_causality(self) -> None:
        import torch
        from videosar.center_causal import (
            RadarCenterCausalDetector,
            RadarCenterNet,
            _wbf_single_frame,
            affine_stack_to_rgb,
            center_detection_loss,
            decode_center_map,
            extract_causal_affine_stack,
            save_center_checkpoint,
        )

        rng = np.random.default_rng(2026)
        frames_a = rng.integers(50, 180, size=(10, 64, 64), dtype=np.uint8)
        frames_a[4, 20:36, 24:32] = 5
        frames_b = frames_a.copy()
        frames_b[7:] = 240

        sa = extract_causal_affine_stack(frames_a, use_affine=True)
        sb = extract_causal_affine_stack(frames_b, use_affine=True)
        self.assertEqual(sa.shape, (10, 7, 64, 64))
        np.testing.assert_array_equal(sa[:7], sb[:7])

        rgb_rect = affine_stack_to_rgb(sa[4], signed=False)
        rgb_sig = affine_stack_to_rgb(sa[4], signed=True)
        self.assertEqual(rgb_rect.shape, (64, 64, 3))
        self.assertEqual(rgb_sig.dtype, np.uint8)

        for stride in (1, 2):
            net = RadarCenterNet(backbone="tiny_wide", pretrained_backbone=False, out_stride=stride)
            x = torch.from_numpy(sa[:2])
            out = net(x)
            self.assertEqual(tuple(out.shape), (2, 6, 64 // stride, 64 // stride))
            boxes_list = [np.empty((0, 4), dtype=np.float32), np.array([[24.0, 20.0, 32.0, 36.0]], dtype=np.float32)]
            loss = center_detection_loss(net, out, boxes_list, nwd_scale=6.0)
            self.assertTrue(math.isfinite(float(loss.detach())))
            boxes_dec, scores_dec = decode_center_map(net, out[0].detach(), 64, 64, score_thresh=0.0)
            self.assertEqual(boxes_dec.ndim, 2)
            self.assertEqual(len(boxes_dec), len(scores_dec))

        # Test WBF + standalone checkpoint causal predict_sequence invariance
        b1 = np.array([[10.0, 10.0, 18.0, 26.0]], dtype=np.float32)
        s1 = np.array([0.8], dtype=np.float32)
        b2 = np.array([[11.0, 11.0, 19.0, 27.0]], dtype=np.float32)
        s2 = np.array([0.6], dtype=np.float32)
        bf, sf = _wbf_single_frame([(b1, s1), (b2, s2)], [1.0, 0.5])
        self.assertEqual(len(bf), 1)
        self.assertGreater(float(sf[0]), 0.6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model = RadarCenterNet(backbone="tiny_wide", pretrained_backbone=False, out_stride=1)
            meta_p = tmp_dir / "test_rc.json"
            save_center_checkpoint(
                model,
                tmp_dir / "test_rc.pt",
                meta_p,
                {
                    "architecture": "radar_center_causal",
                    "backbone": "tiny_wide",
                    "out_stride": 1,
                    "threshold": 0.15,
                    "low_threshold": 0.15,
                    "track_support": 0,
                    "contrast_gain": 0.0,
                },
            )
            det = RadarCenterCausalDetector(checkpoint_path=meta_p, device="cpu")
            pa = det.predict_sequence(frames_a)
            pb = det.predict_sequence(frames_b)
            self.assertEqual(len(pa), 10)
            for da, db in zip(pa[:7], pb[:7]):
                self.assertEqual([(d.x1, d.y1, d.x2, d.y2, d.score) for d in da], [(d.x1, d.y1, d.x2, d.y2, d.score) for d in db])

            # Verify TBD mode causality and ego-motion-compensated static clutter suppression
            det_tbd = RadarCenterCausalDetector(checkpoint_path=meta_p, tbd_enabled=True, device="cpu")
            ta = det_tbd.predict_sequence(frames_a)
            tb = det_tbd.predict_sequence(frames_b)
            self.assertEqual(len(ta), 10)
            for da, db in zip(ta[:7], tb[:7]):
                self.assertEqual([(d.x1, d.y1, d.x2, d.y2, d.score) for d in da], [(d.x1, d.y1, d.x2, d.y2, d.score) for d in db])

        from videosar.center_causal import CausalAffineTBDTracker

        tbd = CausalAffineTBDTracker(out_thresh=0.02, box_smooth=0.5, vel_lead=0.0, coast_frames=0)
        theta = np.deg2rad(1.0)
        rot_m = np.array(
            [[np.cos(theta), -np.sin(theta), 1.5], [np.sin(theta), np.cos(theta), -0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        static_pt = np.array([100.0, 100.0, 1.0])
        moving_pt = np.array([40.0, 60.0, 1.0])
        scores_static, scores_moving = [], []
        for step_idx in range(4):
            step_m = np.eye(3, dtype=np.float64) if step_idx == 0 else rot_m
            if step_idx > 0:
                static_pt = step_m @ static_pt
                moving_pt = step_m @ moving_pt + np.array([5.0, 0.0, 0.0])
            boxes_in = np.array(
                [
                    [static_pt[0] - 4.0, static_pt[1] - 7.0, static_pt[0] + 4.0, static_pt[1] + 7.0],
                    [moving_pt[0] - 4.0, moving_pt[1] - 7.0, moving_pt[0] + 4.0, moving_pt[1] + 7.0],
                ],
                dtype=np.float32,
            )
            scores_in = np.array([0.20, 0.20], dtype=np.float32)
            ob, os_arr, _ = tbd.update(step_m, boxes_in, scores_in, 200, 200)
            self.assertEqual(len(ob), 2)
            # Match back by x coordinate
            if abs(ob[0, 0] - boxes_in[0, 0]) < abs(ob[1, 0] - boxes_in[0, 0]):
                scores_static.append(float(os_arr[0]))
                scores_moving.append(float(os_arr[1]))
            else:
                scores_static.append(float(os_arr[1]))
                scores_moving.append(float(os_arr[0]))
        self.assertGreater(scores_moving[-1], scores_static[-1] * 2.0)

    def test_pydantic_runtime_pipeline_config_yaml_and_guards(self) -> None:
        from pydantic import ValidationError
        from videosar.schema import RuntimePipelineConfig

        default_yaml = Path(__file__).resolve().parents[1] / "configs" / "p0_default.yaml"
        loaded = RuntimePipelineConfig.load(default_yaml)
        self.assertEqual(loaded.detector.name, "radar_center_tbd")
        self.assertTrue(loaded.detector.use_gpu_ops)
        legacy = loaded.to_legacy_config()
        self.assertEqual(legacy.dataset.snl_guard_gap_frames, 16)
        self.assertFalse(legacy.evaluation.allow_mixed_synthetic_real)

        with tempfile.TemporaryDirectory() as tmp:
            saved_p = loaded.save(Path(tmp) / "roundtrip.yaml")
            reloaded = RuntimePipelineConfig.load(saved_p)
            self.assertEqual(reloaded.model_dump(), loaded.model_dump())

        with self.assertRaises(ValidationError):
            RuntimePipelineConfig.model_validate({"evaluation": {"allow_mixed_synthetic_real": True}})
        with self.assertRaises(ValidationError):
            RuntimePipelineConfig.model_validate({"simulation": {"height": 96, "width": 64}})
        with self.assertRaises(ValidationError):
            RuntimePipelineConfig.model_validate({"unknown_top_level_key": 123})

    def test_gpu_ops_multiscale_features_parity_and_causality(self) -> None:
        import torch
        from videosar.gpu_ops import extract_causal_multiscale_features_torch

        rng = np.random.default_rng(2026)
        frames_a = rng.integers(50, 180, size=(12, 64, 64), dtype=np.uint8)
        frames_a[4, 24:32, 20:28] = 12
        frames_b = frames_a.copy()
        frames_b[8:] = 235

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        cpu_f = extract_causal_multiscale_features(frames_a, register=True)
        gpu_a = extract_causal_multiscale_features_torch(frames_a, register=True, device=dev).cpu().numpy()
        gpu_b = extract_causal_multiscale_features_torch(frames_b, register=True, device=dev).cpu().numpy()

        # Strict causality: corrupting frames >= 8 must not affect frames 0..7
        np.testing.assert_array_equal(gpu_a[:8], gpu_b[:8])

        diff = np.abs(cpu_f - gpu_a)
        self.assertLess(float(diff.mean()), 1e-4)
        self.assertLess(float(np.percentile(diff, 99.9)), 1e-3)
        self.assertLess(float(diff[:, :7].max()), 1e-3)

    def test_gpu_ops_affine_stack_and_rgb_parity_and_causality(self) -> None:
        import torch
        from videosar.center_causal import CausalAffineStack, affine_stack_to_rgb
        from videosar.gpu_ops import affine_stack_to_rgb_pair_torch

        rng = np.random.default_rng(2027)
        frames_a = rng.integers(40, 200, size=(10, 64, 64), dtype=np.uint8)
        frames_b = frames_a.copy()
        frames_b[7:] = 10

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cpu_align = CausalAffineStack(lags=(1, 3, 6), use_affine=True)
        gpu_align_a = CausalAffineStack(lags=(1, 3, 6), use_affine=True, device=dev)
        gpu_align_b = CausalAffineStack(lags=(1, 3, 6), use_affine=True, device=dev)

        for t in range(10):
            s_cpu = cpu_align.push(frames_a[t])
            st_a = gpu_align_a.push_tensor(frames_a[t])
            st_b = gpu_align_b.push_tensor(frames_b[t])
            s_gpu = st_a.cpu().numpy()
            if t < 7:
                np.testing.assert_array_equal(s_gpu, st_b.cpu().numpy())
            self.assertLess(float(np.abs(s_cpu - s_gpu).mean()), 1e-4)
            self.assertLess(float(np.abs(s_cpu - s_gpu).max()), 5e-3)

        # RGB pair + shadow maps parity on a 7-channel stack
        stack_7 = rng.random((7, 64, 64), dtype=np.float32)
        rgb_u_cpu = affine_stack_to_rgb(stack_7, signed=False)
        rgb_s_cpu = affine_stack_to_rgb(stack_7, signed=True)
        rgb_u_gpu, rgb_s_gpu, smaps = affine_stack_to_rgb_pair_torch(
            torch.from_numpy(stack_7).to(dev),
            need_unsigned=True,
            need_signed=True,
            return_shadow_maps=True,
        )
        assert rgb_u_gpu is not None and rgb_s_gpu is not None and smaps is not None
        self.assertLessEqual(float(np.abs(rgb_u_cpu.astype(np.int16) - rgb_u_gpu.astype(np.int16)).mean()), 0.5)
        self.assertLessEqual(float(np.abs(rgb_s_cpu.astype(np.int16) - rgb_s_gpu.astype(np.int16)).mean()), 0.5)
        self.assertLess(float(np.abs(smaps[0] - (np.quantile(stack_7[3:], 0.75, axis=0) - stack_7[0])).max()), 1e-4)

    def test_p1_rot_center_c4_equivariance_causality_and_loss(self) -> None:
        import torch
        from videosar.rot_center_net import (
            RotCausalCenterNet,
            RotCenterCausalDetector,
            rot_center_nwd_loss,
            save_rot_center_checkpoint,
        )

        torch.manual_seed(77)
        model = RotCausalCenterNet(base_ori_ch=8, use_gru=True).eval()
        x = torch.rand(1, 7, 64, 64)
        with torch.inference_mode():
            y0 = model(x)
            self.assertEqual(tuple(y0.shape), (1, 6, 32, 32))
            for k in (1, 2, 3):
                yk = model(torch.rot90(x, k=k, dims=(-2, -1)))
                y0_r = torch.rot90(y0[:, 0], k=k, dims=(-2, -1))
                self.assertLess(float((yk[:, 0] - y0_r).abs().max().item()), 2e-3)

        # Verify NWD + quality-focal loss finiteness & gradient flow
        model.train()
        out, _ = model.forward_step(x)
        loss = rot_center_nwd_loss(model, out, [np.array([[20.0, 22.0, 30.0, 36.0]], dtype=np.float32)], 64, 64)
        self.assertTrue(math.isfinite(float(loss.detach().item())))
        loss.backward()
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.parameters()))

        # Verify strict streaming causality (including CausalEgoConvGRU & TBD)
        rng = np.random.default_rng(78)
        frames_a = rng.integers(50, 170, size=(10, 64, 64), dtype=np.uint8)
        frames_a[4, 24:32, 20:28] = 10
        frames_b = frames_a.copy()
        frames_b[7:] = 240

        with tempfile.TemporaryDirectory() as tmp:
            w_p = Path(tmp) / "rot.pt"
            m_p = Path(tmp) / "rot.json"
            save_rot_center_checkpoint(model.eval(), w_p, m_p, {"threshold": 0.15, "tbd_enabled": False})
            for tbd_flag in (False, True):
                det = RotCenterCausalDetector(checkpoint_path=m_p, tbd_enabled=tbd_flag, device="cpu")
                pa = det.predict_sequence(frames_a)
                pb = det.predict_sequence(frames_b)
                self.assertEqual(len(pa), 10)
                for da, db in zip(pa[:7], pb[:7]):
                    self.assertEqual(
                        [(d.x1, d.y1, d.x2, d.y2, d.score) for d in da],
                        [(d.x1, d.y1, d.x2, d.y2, d.score) for d in db],
                    )

    def test_p2_sar_mae_guard_loss_and_weight_transfer(self) -> None:
        import torch
        from videosar.rot_center_net import RotCausalCenterNet
        from videosar.sar_mae import (
            SARMAEModel,
            apply_causal_sar_mask,
            assert_not_held_out_external,
            load_sar_mae_into_rot_center,
            sar_mae_loss,
            save_sar_mae_encoder,
        )

        # Anti-leakage guard must reject all 5 held-out external benchmark scenes
        for forbidden in (
            "iceye-open/ICEYE_6MC5KR_VID.mp4",
            "iceye-open/ICEYE_6QE022_VID.mp4",
            "vsdformer/Noisy_Qatar.mp4",
            "vsdformer/Noisy_Australia.mp4",
            "vsdformer/Noisy_Rotterdam.mp4",
        ):
            with self.assertRaises(ValueError):
                assert_not_held_out_external(forbidden)
        self.assertEqual(assert_not_held_out_external("iceye-open/ICEYE_9G3MZC_VID.mp4").name, "ICEYE_9G3MZC_VID.mp4")

        torch.manual_seed(91)
        mae = SARMAEModel(base_ori_ch=8, use_dual_pool=True)
        x = torch.rand(2, 7, 64, 64)
        masked_x, m = apply_causal_sar_mask(x, mask_ratio=0.5, block_size=8)
        pred = mae(masked_x)
        self.assertEqual(tuple(pred.shape), (2, 2, 64, 64))
        loss = sar_mae_loss(pred, x, m)
        self.assertTrue(math.isfinite(float(loss.detach().item())))
        loss.backward()
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in mae.parameters()))

        # Weight transfer into RotCausalCenterNet preserves exact C4 equivariance
        with tempfile.TemporaryDirectory() as tmp:
            wp = save_sar_mae_encoder(mae, Path(tmp) / "mae_enc.pt", metadata={"test": True})
            det_net = RotCausalCenterNet(base_ori_ch=8, use_gru=True, use_dual_pool=True).eval()
            n_loaded = load_sar_mae_into_rot_center(det_net, wp)
            self.assertGreater(n_loaded, 20)
            with torch.inference_mode():
                y0 = det_net(x[:1])
                y1 = det_net(torch.rot90(x[:1], k=1, dims=(-2, -1)))
                self.assertLess(float((y1[:, 0] - torch.rot90(y0[:, 0], k=1, dims=(-2, -1))).abs().max().item()), 2e-3)

    def test_p3_diff_physics_mwp_maps_and_soft_tbd_causality_export(self) -> None:
        import torch
        from videosar.detectors import list_detectors
        from videosar.diff_physics import (
            DifferentiableMAPSLayer,
            DifferentiableMWPLayer,
            DifferentiableMWPMAPSLayer,
        )
        from videosar.soft_tbd import (
            ExportableRotSoftTBDStep,
            RotSoftTBDCausalDetector,
            RotSoftTBDCenterNet,
            save_soft_tbd_checkpoint,
        )

        self.assertIn("rot_soft_tbd", list_detectors())
        self.assertIn("rot_soft_tbd_tracked", list_detectors())

        # 1. Differentiable MWP + MAPS layers: monotonic EVM and autograd flow
        torch.manual_seed(123)
        x_in = torch.rand(2, 1, 64, 64, requires_grad=True)
        mwp = DifferentiableMWPLayer(prf_hz=1000.0)
        y_id, info_id = mwp(x_in, linewidth_hz=0.0, include_mzm=False, include_noise=False)
        y_mid, info_mid = mwp(x_in, linewidth_hz=500.0)
        y_hi, info_hi = mwp(x_in, linewidth_hz=20000.0)
        self.assertEqual(info_id["mwp_evm_rms"], 0.0)
        self.assertGreater(info_mid["mwp_evm_rms"], 0.0)
        self.assertGreater(info_hi["mwp_evm_rms"], info_mid["mwp_evm_rms"])
        y_mid.mean().backward()
        self.assertIsNotNone(x_in.grad)
        self.assertGreater(float(x_in.grad.abs().sum().item()), 0.0)

        x_maps = torch.rand(2, 3, 64, 64, requires_grad=True)
        phys = DifferentiableMWPMAPSLayer(prf_hz=1000.0, num_channels=3)
        y_phys, _ = phys(x_maps, linewidth_hz=1000.0, maps_phase_err_rad=0.4, maps_amp_err=0.05)
        self.assertEqual(tuple(y_phys.shape), (2, 3, 64, 64))
        self.assertGreaterEqual(float(y_phys.min().item()), 0.0)
        self.assertLessEqual(float(y_phys.max().item()), 1.0)
        y_phys.mean().backward()
        self.assertGreater(float(x_maps.grad.abs().sum().item()), 0.0)

        # 2. RotSoftTBDCenterNet exact C4 equivariance across 2 causal steps (with active Soft-TBD weights)
        torch.manual_seed(124)
        model = RotSoftTBDCenterNet(base_ori_ch=8, use_gru=True, use_dual_pool=True).eval()
        with torch.no_grad():
            model.soft_tbd.out_proj.weight.normal_(0.0, 0.2)
            model.soft_tbd.out_proj.bias.fill_(0.05)
        s0 = torch.rand(1, 7, 64, 64)
        s1 = torch.rand(1, 7, 64, 64)
        with torch.inference_mode():
            _, st0, pr0 = model.forward_step(s0)
            p1, _, _ = model.forward_step(s1, prev_state=st0, prev_probs=pr0)
            for k in (1, 2, 3):
                _, st0_r, pr0_r = model.forward_step(torch.rot90(s0, k=k, dims=(-2, -1)))
                p1_r, _, _ = model.forward_step(
                    torch.rot90(s1, k=k, dims=(-2, -1)),
                    prev_state=st0_r,
                    prev_probs=pr0_r,
                )
                self.assertLess(
                    float((p1_r[:, 0] - torch.rot90(p1[:, 0], k=k, dims=(-2, -1))).abs().max().item()),
                    2e-3,
                )

        # 3. ExportableRotSoftTBDStep TorchScript trace & numerical parity
        wrapper = ExportableRotSoftTBDStep(model).eval()
        z_st = torch.zeros(1, 32, 32, 32)
        z_pr = torch.zeros(1, 2, 32, 32)
        eye_m = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32)
        with torch.inference_mode():
            traced = torch.jit.trace(wrapper, (s0, z_st, z_pr, eye_m), strict=False)
            tp0, tst0, tpr0 = traced(s0, z_st, z_pr, eye_m)
            tp1, _, _ = traced(s1, tst0, tpr0, eye_m)
            ep0, est0, epr0 = model.forward_step(s0)
            ep1, _, _ = model.forward_step(s1, prev_state=est0, prev_probs=epr0)
            self.assertLess(float((tp0 - ep0).abs().max().item()), 1e-4)
            self.assertLess(float((tp1 - ep1).abs().max().item()), 1e-4)

        # 4. Strict streaming causality through RotSoftTBDCausalDetector
        rng = np.random.default_rng(125)
        frames_a = rng.integers(50, 170, size=(10, 64, 64), dtype=np.uint8)
        frames_a[4, 24:32, 20:28] = 10
        frames_b = frames_a.copy()
        frames_b[7:] = 240
        with tempfile.TemporaryDirectory() as tmp:
            w_p = Path(tmp) / "soft_tbd.pt"
            m_p = Path(tmp) / "soft_tbd.json"
            save_soft_tbd_checkpoint(model.eval(), w_p, m_p, {"threshold": 0.15})
            for tbd_flag in (False, True):
                det = RotSoftTBDCausalDetector(checkpoint_path=m_p, tbd_enabled=tbd_flag, device="cpu")
                pa = det.predict_sequence(frames_a)
                pb = det.predict_sequence(frames_b)
                self.assertEqual(len(pa), 10)
                for da, db in zip(pa[:7], pb[:7]):
                    self.assertEqual(
                        [(d.x1, d.y1, d.x2, d.y2, d.score) for d in da],
                        [(d.x1, d.y1, d.x2, d.y2, d.score) for d in db],
                    )

    def test_p4_rot_hr_stride1_c4_equivariance_dense_loss_and_causality(self) -> None:
        import torch
        from videosar.detectors import list_detectors
        from videosar.rot_hr_center import (
            ExportableRotHRStep,
            RotHRCausalDetector,
            RotHRCenterNet,
            rot_hr_loss,
            save_rot_hr_checkpoint,
        )

        self.assertIn("rot_hr_causal", list_detectors())
        self.assertIn("rot_hr_tbd", list_detectors())

        # 1. Exact C4 equivariance at full stride=1 resolution (including C4LineContext & s1 fusion)
        torch.manual_seed(204)
        model = RotHRCenterNet(base_ori_ch=8, s1_ori_ch=6, use_gru=True, use_line_context=True).eval()
        with torch.no_grad():
            model.line_ctx.merge.weight.normal_(0.0, 0.1)  # exercise C4LineContext actively
        s0 = torch.rand(1, 7, 64, 64)
        s1 = torch.rand(1, 7, 64, 64)
        with torch.inference_mode():
            p0, st0 = model.forward_step(s0)
            self.assertEqual(tuple(p0.shape), (1, 6, 64, 64))
            p1, _ = model.forward_step(s1, prev_state=st0)
            for k in (1, 2, 3):
                _, st0_r = model.forward_step(torch.rot90(s0, k=k, dims=(-2, -1)))
                p1_r, _ = model.forward_step(torch.rot90(s1, k=k, dims=(-2, -1)), prev_state=st0_r)
                # Center heatmap is strictly C4-equivariant
                self.assertLess(
                    float((p1_r[:, 0] - torch.rot90(p1[:, 0], k=k, dims=(-2, -1))).abs().max().item()),
                    2e-3,
                )
                # Box width/height (ch 3, 4) strictly swap on odd 90-deg rotations (k=1, 3)
                exp_w = torch.rot90(p1[:, 4 if (k % 2 == 1) else 3], k=k, dims=(-2, -1))
                exp_h = torch.rot90(p1[:, 3 if (k % 2 == 1) else 4], k=k, dims=(-2, -1))
                self.assertLess(float((p1_r[:, 3] - exp_w).abs().max().item()), 2e-3)
                self.assertLess(float((p1_r[:, 4] - exp_h).abs().max().item()), 2e-3)

        # 2. Dense 3x3 stride=1 loss finiteness & gradient flow
        model.train()
        out, _ = model.forward_step(s0)
        loss = rot_hr_loss(model, out, [np.array([[22.0, 20.0, 30.0, 34.0]], dtype=np.float32)], 64, 64)
        self.assertTrue(math.isfinite(float(loss.detach().item())))
        loss.backward()
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.parameters()))

        # 3. ExportableRotHRStep TorchScript parity
        model.eval()
        wrapper = ExportableRotHRStep(model).eval()
        z_st = torch.zeros(1, 32, 32, 32)
        eye_m = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32)
        with torch.inference_mode():
            traced = torch.jit.trace(wrapper, (s0, z_st, eye_m), strict=False)
            tp0, tst0 = traced(s0, z_st, eye_m)
            tp1, _ = traced(s1, tst0, eye_m)
            ep0, est0 = model.forward_step(s0)
            ep1, _ = model.forward_step(s1, prev_state=est0)
            self.assertLess(float((tp0 - ep0).abs().max().item()), 1e-4)
            self.assertLess(float((tp1 - ep1).abs().max().item()), 1e-4)

        # 4. Strict streaming causality (both causal & TBD modes)
        rng = np.random.default_rng(205)
        frames_a = rng.integers(50, 170, size=(10, 64, 64), dtype=np.uint8)
        frames_a[4, 24:34, 20:28] = 10
        frames_b = frames_a.copy()
        frames_b[7:] = 240
        with tempfile.TemporaryDirectory() as tmp:
            w_p = Path(tmp) / "rot_hr.pt"
            m_p = Path(tmp) / "rot_hr.json"
            save_rot_hr_checkpoint(model.eval(), w_p, m_p, {"threshold": 0.15})
            for tbd_flag in (False, True):
                det = RotHRCausalDetector(checkpoint_path=m_p, tbd_enabled=tbd_flag, device="cpu")
                pa = det.predict_sequence(frames_a)
                pb = det.predict_sequence(frames_b)
                self.assertEqual(len(pa), 10)
                for da, db in zip(pa[:7], pb[:7]):
                    self.assertEqual(
                        [(d.x1, d.y1, d.x2, d.y2, d.score) for d in da],
                        [(d.x1, d.y1, d.x2, d.y2, d.score) for d in db],
                    )


if __name__ == "__main__":
    unittest.main()
