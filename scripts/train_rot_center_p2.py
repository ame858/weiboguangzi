"""P2 Multi-Source Supervised Fine-Tuning of SAR-MAE-Pretrained RotCausalCenterNet.

Combines three strictly leakage-free causal clip streams:
  1. 55% Real SNL ``1..520`` clips (65% sharp D4 + 35% bicubic SO(2) + Copy-Paste)
  2. 25% Disjoint-ICEYE weak-shadow physics injection clips (simulated on the 5
     disjoint ICEYE X-band scenes with SNL-matched target scale & weak contrast)
  3. 20% Disjoint-ICEYE & Lima hard real empty-clutter negative clips (GT=empty)

Validation, threshold selection, and TBD calibration run strictly on SNL
``val = 521..600``. Neither SNL ``601..899`` nor the 5 held-out external eval
scenes (``ICEYE_6MC5KR``, ``ICEYE_6QE022``, ``Noisy_Qatar``, ``Noisy_Australia``,
``Noisy_Rotterdam``) are ever read during training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_rot_center import (
    _build_copy_paste_clip_bank,
    _calibrate_tbd_on_val,
    _evaluate_val_streaming,
    _extract_stacks_and_steps,
    _sample_clip_batch,
)
from videosar.center_causal import ALIGNED_LAGS, CausalAffineStack
from videosar.config import MWPConfig, RadarConfig, SimulationConfig
from videosar.datasets.snl import SNLDataset
from videosar.gpu_ops import build_base_pixel_grid, resolve_torch_device
from videosar.metrics import BoxDetection
from videosar.rot_center_net import (
    RotCausalCenterNet,
    _scale_affine_matrix,
    rot_center_nwd_loss,
    save_rot_center_checkpoint,
)
from videosar.sar_mae import (
    discover_disjoint_external_sources,
    load_iceye_quadrant_clips,
    load_lima_native_u8,
    load_sar_mae_into_rot_center,
)
from videosar.simulation import VideoSARSimulator


def _extract_array_stacks_and_steps(
    frames_u8: np.ndarray,
    device: torch.device,
    use_affine: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    aligner = CausalAffineStack(lags=ALIGNED_LAGS, use_affine=use_affine, device=device)
    n, h, w = frames_u8.shape
    stacks_u8 = np.empty((n, 1 + len(ALIGNED_LAGS), h, w), dtype=np.uint8)
    steps = np.empty((n, 3, 3), dtype=np.float64)
    for t in range(n):
        st_t = aligner.push_tensor(frames_u8[t])
        stacks_u8[t] = torch.clamp(torch.round(st_t * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
        steps[t] = aligner.last_step_matrix
    return stacks_u8, steps


def _build_disjoint_iceye_streams(
    external_root: Path,
    device: torch.device,
    seed: int = 42,
    n_inj_per_scene: int = 3,
) -> Tuple[
    List[Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]],
    List[Tuple[np.ndarray, np.ndarray]],
]:
    """Build (1) disjoint-ICEYE weak-shadow injection clips and (2) empty real clutter clips."""
    iceye_paths, lima_path = discover_disjoint_external_sources(external_root)
    if not iceye_paths:
        raise FileNotFoundError(f"No disjoint ICEYE *_VID.mp4 scenes found under {external_root}")

    inj_seqs: List[Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]] = []
    empty_seqs: List[Tuple[np.ndarray, np.ndarray]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)
        sim_seed = seed + 700
        for s_idx, mp4_p in enumerate(iceye_paths):
            clips = load_iceye_quadrant_clips(mp4_p, crop_size=640, max_frames=25, num_crops=2)
            for c_idx, clip_u8 in enumerate(clips):
                # Hard real empty clutter negative sequence (no injected targets)
                st_e, step_e = _extract_array_stacks_and_steps(clip_u8, device, use_affine=True)
                empty_seqs.append((st_e, step_e))

                # Build weak-shadow physical injection sequences on median background of disjoint scene
                if c_idx == 0:
                    bg_med = np.median(clip_u8[:16], axis=0).astype(np.uint8)
                    bg_png = tmp_p / f"bg_{s_idx}.png"
                    cv2.imwrite(str(bg_png), bg_med)
                    for r_idx in range(n_inj_per_scene):
                        rot_rate = (0.0, 0.08, -0.11)[r_idx % 3]
                        sim_cfg = SimulationConfig(
                            height=384,
                            width=384,
                            num_frames=24,
                            min_targets=4,
                            max_targets=10,
                            num_static_distractors=5,
                            target_scale_preset="snl_small",
                            shadow_contrast_range=(0.70, 0.90),
                            rotation_deg_per_frame=rot_rate,
                            crop_real_background=True,
                            seed=sim_seed,
                            background_image_path=str(bg_png),
                        )
                        seq = VideoSARSimulator(sim_cfg, RadarConfig(), MWPConfig(enabled=False)).generate_sequence(
                            sequence_id=f"p2_iceye_inj_{s_idx}_{r_idx}",
                            seed=sim_seed,
                        )
                        sim_seed += 1
                        frames_u8 = np.clip(np.rint(seq.frames * 255.0), 0, 255).astype(np.uint8)
                        st_i, step_i = _extract_array_stacks_and_steps(frames_u8, device, use_affine=True)
                        gt_map: Dict[int, np.ndarray] = {}
                        by_f: Dict[int, List[List[float]]] = {}
                        for g in seq.ground_truths:
                            by_f.setdefault(int(g.frame_id), []).append([g.x1, g.y1, g.x2, g.y2])
                        for fid, blist in by_f.items():
                            gt_map[fid] = np.asarray(blist, dtype=np.float32)
                        inj_seqs.append((st_i, step_i, gt_map))

        if lima_path is not None:
            lima_u8 = load_lima_native_u8(lima_path)
            st_l, step_l = _extract_array_stacks_and_steps(lima_u8, device, use_affine=True)
            empty_seqs.append((st_l, step_l))

    return inj_seqs, empty_seqs


def _sample_simple_d4_clip(
    stacks_u8: np.ndarray,
    steps_mat: np.ndarray,
    boxes_by_fid: Optional[Dict[int, np.ndarray]],
    clip_len: int,
    tile: int,
    rng: np.random.Generator,
    min_end: int = 8,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Sample a single sharp D4 ``(L, 7, tile, tile)`` clip from an injection or empty clutter pool."""
    n_total, c_ch, h_img, w_img = stacks_u8.shape
    lo = min(max(min_end, clip_len), n_total)
    fid_end = int(rng.integers(lo, n_total + 1))

    if boxes_by_fid is not None:
        gt_end = boxes_by_fid.get(fid_end, np.empty((0, 4), dtype=np.float32))
    else:
        gt_end = np.empty((0, 4), dtype=np.float32)

    if len(gt_end) and rng.random() < 0.85:
        pick = gt_end[int(rng.integers(len(gt_end)))]
        cx = 0.5 * float(pick[0] + pick[2]) + float(rng.uniform(-0.28 * tile, 0.28 * tile))
        cy = 0.5 * float(pick[1] + pick[3]) + float(rng.uniform(-0.28 * tile, 0.28 * tile))
        left = int(np.clip(math.floor(cx - 0.5 * tile), 0, max(0, w_img - tile)))
        top = int(np.clip(math.floor(cy - 0.5 * tile), 0, max(0, h_img - tile)))
    else:
        left = int(rng.integers(0, max(1, w_img - tile + 1)))
        top = int(rng.integers(0, max(1, h_img - tile + 1)))

    k_rot = int(rng.integers(0, 4))
    flip_h = bool(rng.random() < 0.5)

    t0 = np.array([[1.0, 0.0, -float(left)], [0.0, 1.0, -float(top)], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_mat = np.eye(3, dtype=np.float64)
    for _ in range(k_rot):
        r90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, float(tile - 1)], [0.0, 0.0, 1.0]], dtype=np.float64)
        r_mat = r90 @ r_mat
    flp = np.array([[-1.0, 0.0, float(tile - 1)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64) if flip_h else np.eye(3, dtype=np.float64)
    aug_mat = flp @ r_mat @ t0
    aug_inv = np.linalg.inv(aug_mat)

    gain = float(rng.uniform(0.85, 1.18))
    bias = float(rng.uniform(-0.04, 0.04))

    clip_out = np.empty((clip_len, c_ch, tile, tile), dtype=np.float32)
    step_out = np.empty((clip_len, 2, 3), dtype=np.float32)
    boxes_out: List[np.ndarray] = []

    for k in range(clip_len):
        fid = fid_end - (clip_len - 1) + k
        patch = stacks_u8[fid - 1, :, top : top + tile, left : left + tile]
        if k_rot:
            patch = np.rot90(patch, k=k_rot, axes=(-2, -1))
        if flip_h:
            patch = patch[..., ::-1]
        st_f = np.ascontiguousarray(patch).astype(np.float32) * (1.0 / 255.0)
        clip_out[k] = np.clip(st_f * gain + bias, 0.0, 1.0)
        step_out[k] = _scale_affine_matrix(aug_mat @ steps_mat[fid - 1] @ aug_inv, 2)

        if boxes_by_fid is None:
            boxes_out.append(np.empty((0, 4), dtype=np.float32))
        else:
            gt_k = boxes_by_fid.get(fid, np.empty((0, 4), dtype=np.float32))
            if not len(gt_k):
                boxes_out.append(np.empty((0, 4), dtype=np.float32))
            else:
                tb: List[List[float]] = []
                for x0, y0, x1, y1 in gt_k:
                    pts = np.array([[x0, y0, 1.0], [x1, y1, 1.0], [x0, y1, 1.0], [x1, y0, 1.0]], dtype=np.float64)
                    tp = (aug_mat @ pts.T).T
                    nx0, ny0 = float(tp[:, 0].min()), float(tp[:, 1].min())
                    nx1, ny1 = float(tp[:, 0].max()), float(tp[:, 1].max())
                    cx_n, cy_n = 0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1)
                    if 2.0 <= cx_n < tile - 2.0 and 2.0 <= cy_n < tile - 2.0:
                        bx0, by0 = max(0.0, nx0), max(0.0, ny0)
                        bx1, by1 = min(float(tile), nx1), min(float(tile), ny1)
                        if bx1 - bx0 >= 2.0 and by1 - by0 >= 2.0:
                            tb.append([bx0, by0, bx1, by1])
                boxes_out.append(np.asarray(tb, dtype=np.float32) if tb else np.empty((0, 4), dtype=np.float32))

    return clip_out, step_out, boxes_out


def main() -> int:
    parser = argparse.ArgumentParser(description="P2 Multi-Source Fine-Tuning of SAR-MAE Pretrained RotCausalCenterNet")
    parser.add_argument("--data-root", type=Path, default=Path("data/snl_v2_aligned"))
    parser.add_argument("--external-root", type=Path, default=Path("runs/snl-causal-study/external-sar"))
    parser.add_argument("--mae-weights", type=Path, default=Path("runs/p2_sar_mae/weights/sar_mae_encoder.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/p2_rot_center"))
    parser.add_argument("--base-ori-ch", type=int, default=24)
    parser.add_argument("--train-start", type=int, default=31)
    parser.add_argument("--clip-len", type=int, default=4)
    parser.add_argument("--tile", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=9e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--nwd-scale", type=float, default=6.0)
    parser.add_argument("--eval-interval", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = resolve_torch_device(args.device)

    ds_train = SNLDataset(
        args.data_root,
        split="train",
        train_start_frame=1,
        train_end_frame=520,
        guard_gap_frames=0,
        test_end_frame=600,
        normalize_db=False,
    )
    ds_val = SNLDataset(
        args.data_root,
        split="test",
        train_start_frame=1,
        train_end_frame=520,
        guard_gap_frames=0,
        test_end_frame=600,
        normalize_db=False,
    )
    seq_tr = ds_train.sequences[0]
    seq_val = ds_val.sequences[0]
    assert len(seq_tr.frame_paths) == 520 and len(seq_val.frame_paths) == 80

    t0 = time.perf_counter()
    train_stacks_u8, train_steps = _extract_stacks_and_steps(seq_tr.frame_paths, ALIGNED_LAGS, True, dev)
    val_stacks_u8, val_steps = _extract_stacks_and_steps(seq_val.frame_paths, ALIGNED_LAGS, True, dev)
    inj_seqs, empty_seqs = _build_disjoint_iceye_streams(args.external_root, dev, seed=args.seed, n_inj_per_scene=3)
    print(
        f"[p2_train] prepared SNL<=520 + {len(inj_seqs)} disjoint-ICEYE injection seqs + "
        f"{len(empty_seqs)} real empty clutter seqs in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    boxes_by_fid: Dict[int, np.ndarray] = {}
    for fid, gts in seq_tr.annotations_by_frame.items():
        boxes_by_fid[int(fid)] = np.asarray([[g.x1, g.y1, g.x2, g.y2] for g in gts], dtype=np.float32).reshape(-1, 4)
    val_gts: List[BoxDetection] = [g for gts in seq_val.annotations_by_frame.values() for g in gts]
    cp_bank = _build_copy_paste_clip_bank(train_stacks_u8, boxes_by_fid, args.train_start, args.clip_len, seed=args.seed)

    model = RotCausalCenterNet(base_ori_ch=args.base_ori_ch, use_gru=True, use_dual_pool=True).to(dev)
    n_loaded = 0
    if args.mae_weights.is_file():
        n_loaded = load_sar_mae_into_rot_center(model, args.mae_weights)
        print(f"[p2_train] initialized {n_loaded} C4 encoder tensors from SAR-MAE ({args.mae_weights})", flush=True)
    else:
        print(f"[p2_train] WARNING: SAR-MAE weights not found at {args.mae_weights}; training from scratch", flush=True)

    # Lower LR on pretrained spatial encoder vs newly initialized GRU & detection heads
    enc_params, head_params = [], []
    for name, p in model.named_parameters():
        if any(name.startswith(pref) for pref in ("stem_", "down", "enc", "lat", "dec")):
            enc_params.append(p)
        else:
            head_params.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": enc_params, "lr": args.lr * 0.6}, {"params": head_params, "lr": args.lr}],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    s2_tile = args.tile // 2
    s2_grid = build_base_pixel_grid(s2_tile, s2_tile, dev, dtype=torch.float32)

    weights_dir = args.out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_val: Dict[str, object] = {"score_key": -1.0}
    best_state_dict = None
    history: List[Dict[str, object]] = []

    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(args.steps_per_epoch):
            # Tri-source batch composition (batch_size=4 -> 2 SNL + 1 ICEYE-inj + 1 ICEYE-empty/SNL)
            n_snl = max(1, int(round(args.batch_size * 0.50)))
            n_inj = max(1, int(round(args.batch_size * 0.25)))
            n_emp = max(0, args.batch_size - n_snl - n_inj)

            clip_snl, step_snl, boxes_snl = _sample_clip_batch(
                train_stacks_u8,
                train_steps,
                boxes_by_fid,
                args.train_start,
                n_snl,
                args.clip_len,
                args.tile,
                rng,
                so2_prob=0.35,
                cp_bank=cp_bank,
                cp_prob=0.65,
            )

            clips_all = [clip_snl]
            steps_all = [step_snl]
            boxes_seq: List[List[np.ndarray]] = [list(boxes_snl[k]) for k in range(args.clip_len)]

            for _ in range(n_inj):
                st_i, step_i, gt_i = inj_seqs[int(rng.integers(len(inj_seqs)))]
                c_i, s_i, b_i = _sample_simple_d4_clip(st_i, step_i, gt_i, args.clip_len, args.tile, rng, min_end=8)
                clips_all.append(c_i[None])
                steps_all.append(s_i[None])
                for k in range(args.clip_len):
                    boxes_seq[k].append(b_i[k])

            for _ in range(n_emp):
                st_e, step_e = empty_seqs[int(rng.integers(len(empty_seqs)))]
                c_e, s_e, b_e = _sample_simple_d4_clip(st_e, step_e, None, args.clip_len, args.tile, rng, min_end=8)
                clips_all.append(c_e[None])
                steps_all.append(s_e[None])
                for k in range(args.clip_len):
                    boxes_seq[k].append(b_e[k])

            clip_np = np.concatenate(clips_all, axis=0)
            step_np = np.concatenate(steps_all, axis=0)
            clip_t = torch.from_numpy(clip_np).to(dev)

            optimizer.zero_grad(set_to_none=True)
            state: Optional[torch.Tensor] = None
            loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
            sup_steps = 0
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                for k in range(args.clip_len):
                    if k == 0 and args.clip_len >= 4:
                        with torch.no_grad():
                            _, state = model.forward_step(
                                clip_t[:, k],
                                prev_state=None,
                                step_matrices_b23=None,
                                base_grid_hw3=s2_grid,
                            )
                        state = state.detach()
                        continue
                    pred_k, state = model.forward_step(
                        clip_t[:, k],
                        prev_state=state,
                        step_matrices_b23=step_np[:, k] if state is not None else None,
                        base_grid_hw3=s2_grid,
                    )
                    if k >= max(0, args.clip_len - 3):
                        loss_k = rot_center_nwd_loss(
                            model,
                            pred_k.float(),
                            boxes_seq[k],
                            args.tile,
                            args.tile,
                            nwd_scale=args.nwd_scale,
                            rank_peaks=True,
                        )
                        loss_acc = loss_acc + loss_k
                        sup_steps += 1
                loss = loss_acc / float(max(1, sup_steps))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.detach().item())

        scheduler.step()
        mean_loss = ep_loss / float(args.steps_per_epoch)

        if ep % args.eval_interval == 0 or ep == args.epochs:
            val_res = _evaluate_val_streaming(model, val_stacks_u8, val_steps, val_gts, dev)
            rec = {
                "epoch": ep,
                "train_loss": round(mean_loss, 4),
                "val_map50": round(float(val_res["map50"]), 4),
                "val_map30": round(float(val_res["map30"]), 4),
                "val_f1_50": round(float(val_res["f1_50"]), 4),
                "val_fa": round(float(val_res["fa_per_frame"]), 2),
                "val_r1fa": round(float(val_res["recall_1fa"]), 4),
                "val_th": float(val_res["threshold"]),
                "val_gain": float(val_res["contrast_gain"]),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }
            history.append(rec)
            print(
                f"[p2 ep {ep:02d}/{args.epochs}] loss={mean_loss:.4f} | "
                f"val mAP@0.5={val_res['map50']:.4f} mAP@0.3={val_res['map30']:.4f} "
                f"F1={val_res['f1_50']:.4f} FA={val_res['fa_per_frame']:.2f} "
                f"R@1FA={val_res['recall_1fa']:.4f} th={val_res['threshold']:.2f} gain={val_res['contrast_gain']:.2f}",
                flush=True,
            )
            if float(val_res["score_key"]) > float(best_val["score_key"]):
                best_val = {k: v for k, v in val_res.items() if k not in {"cands", "maps"}}
                best_val["best_epoch"] = ep
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_rot_center_checkpoint(
                    model,
                    weights_dir / "rot_center_p2_causal.pt",
                    weights_dir / "rot_center_p2_causal.json",
                    {
                        "threshold": float(val_res["threshold"]),
                        "contrast_gain": float(val_res.get("contrast_gain", 0.0)),
                        "nms_iou": 0.35,
                        "occupancy_power": 0.0,
                        "use_affine": True,
                        "lags": list(ALIGNED_LAGS),
                        "tbd_enabled": False,
                        "best_epoch": ep,
                        "sar_mae_pretrained_tensors": n_loaded,
                        "val_metrics": best_val,
                        "train_frames": [1, 520],
                        "val_frames": [521, 600],
                    },
                )
        else:
            print(f"[p2 ep {ep:02d}/{args.epochs}] loss={mean_loss:.4f} elapsed={time.perf_counter() - t_start:.1f}s", flush=True)

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        model.to(dev).eval()

    final_val = _evaluate_val_streaming(model, val_stacks_u8, val_steps, val_gts, dev)
    tbd_best = _calibrate_tbd_on_val(
        model,
        val_stacks_u8,
        val_steps,
        final_val["cands"],  # type: ignore[arg-type]
        final_val["maps"],   # type: ignore[arg-type]
        val_gts,
        dev,
    )
    print(
        f"[p2_tbd_val] out_th={tbd_best['out_thresh']:.2f} vel_lead={tbd_best['vel_lead']:.2f} "
        f"coast={tbd_best['coast_frames']} | val mAP@0.5={tbd_best['map50']:.4f} "
        f"mAP@0.3={tbd_best['map30']:.4f} F1={tbd_best['f1_50']:.4f} "
        f"FA={tbd_best['fa_per_frame']:.2f} R@1FA={tbd_best['recall_1fa']:.4f}",
        flush=True,
    )

    tbd_meta = {
        "weights": "rot_center_p2_causal.pt",
        "architecture": "rot_center_causal",
        "base_ori_ch": model.base_ori_ch,
        "use_gru": model.use_gru,
        "use_dual_pool": model.use_dual_pool,
        "out_stride": model.out_stride,
        "threshold": float(tbd_best["out_thresh"]),
        "contrast_gain": float(final_val.get("contrast_gain", 0.0)),
        "nms_iou": 0.35,
        "occupancy_power": 0.0,
        "use_affine": True,
        "lags": list(ALIGNED_LAGS),
        "tbd_enabled": True,
        "tbd_config": {
            "cand_min": 0.03,
            "center_decode_thresh": 0.03,
            "out_thresh": float(tbd_best["out_thresh"]),
            "init_gate_px": 15.0,
            "track_gate_px": 8.5,
            "max_age": 4,
            "min_disp_gnd": 2.5,
            "min_speed_gnd": 0.6,
            "box_smooth": 0.50,
            "vel_lead": float(tbd_best["vel_lead"]),
            "coast_frames": int(tbd_best["coast_frames"]),
            "tbd_probe": True,
            "unconf_mult": 0.60,
            "static_mult": 0.25,
            "boost_coeff": 0.05,
            "post_nms_iou": 0.40,
        },
        "best_epoch": int(best_val.get("best_epoch", args.epochs)),
        "sar_mae_pretrained_tensors": n_loaded,
        "val_metrics_raw": best_val,
        "val_metrics_tbd": tbd_best,
        "train_frames": [1, 520],
        "val_frames": [521, 600],
    }
    (weights_dir / "rot_center_p2_tbd.json").write_text(json.dumps(tbd_meta, indent=2), encoding="utf-8")
    (args.out_dir / "train_history.json").write_text(
        json.dumps({"history": history, "best_val_raw": best_val, "best_val_tbd": tbd_best}, indent=2),
        encoding="utf-8",
    )
    print(f"[p2_train] Done in {time.perf_counter() - t_start:.1f}s. Saved to {weights_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
