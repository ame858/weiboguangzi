"""P3 Training: End-to-End Differentiable Soft-TBD + Online GPU MWP/MAPS Physics Coupling.

Initializes ``RotSoftTBDCenterNet.base`` from P2's SAR-MAE + tri-source checkpoint
(``runs/p2_rot_center/weights/rot_center_p2_causal.pt``) and fine-tunes end-to-end
with:
  1. Strictly causal 3-frame differentiable Soft-TBD Cost Volume inside the network.
  2. Tri-source leakage-free clips:
     - 50% Real SNL ``1..520`` (65% sharp D4 + 35% bicubic SO(2) + Copy-Paste)
     - 25% Disjoint-ICEYE weak-shadow injection clips
     - 25% Disjoint-ICEYE & Lima hard real empty-clutter negative clips
  3. Online GPU ``DifferentiableMWPMAPSLayer`` domain randomization (MWP coherent
     laser phase noise + MZM + MAPS multi-aperture channel mismatch) on ~45% of
     training clips.

Validation and threshold calibration run strictly on SNL ``val = 521..600``.
Neither SNL ``601..899`` nor the 5 held-out external SAR scenes are ever read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_rot_center import (
    _build_copy_paste_clip_bank,
    _extract_stacks_and_steps,
    _sample_clip_batch,
)
from scripts.train_rot_center_p2 import (
    _build_disjoint_iceye_streams,
    _sample_simple_d4_clip,
)
from videosar.center_causal import ALIGNED_LAGS, fuse_center_maps, local_gain_view
from videosar.datasets.snl import SNLDataset
from videosar.diff_physics import DifferentiableMWPMAPSLayer
from videosar.gpu_ops import build_base_pixel_grid, resolve_torch_device
from videosar.metrics import BoxDetection, evaluate_detection_and_froc
from videosar.rot_center_net import (
    _scale_affine_matrix,
    decode_rot_center_map,
    rot_center_nwd_loss,
)
from videosar.soft_tbd import RotSoftTBDCenterNet, save_soft_tbd_checkpoint


def _apply_online_physics_aug(
    clip_t: torch.Tensor,
    phys_layer: DifferentiableMWPMAPSLayer,
    rng: np.random.Generator,
    physics_prob: float = 0.45,
) -> Tuple[torch.Tensor, int]:
    """Apply online GPU MWP and/or MAPS degradation to a random subset of clips.

    ``clip_t`` has shape ``(B, L, C, H, W)`` in ``[0, 1]``.
    MAPS inter-channel error is shared across all frames of a clip (static hardware
    mismatch), whereas MWP laser phase noise is sampled per SAR aperture frame.
    """
    b, l_len, c_ch, h, w = clip_t.shape
    out = clip_t.clone()
    n_degraded = 0
    for bi in range(b):
        if rng.random() >= physics_prob:
            continue
        n_degraded += 1
        mode = float(rng.random())
        lw_hz = 0.0
        maps_p = 0.0
        maps_a = 0.0
        if mode < 0.40:
            # Coherent MWP link impairment (log-uniform 100..8000 Hz)
            lw_hz = float(10.0 ** rng.uniform(math.log10(100.0), math.log10(8000.0)))
        elif mode < 0.75:
            # Residual MAPS inter-channel mismatch
            maps_p = float(rng.uniform(0.12, 0.55))
            maps_a = float(rng.uniform(0.02, 0.08))
        else:
            # Joint MWP + MAPS coupling
            lw_hz = float(10.0 ** rng.uniform(math.log10(100.0), math.log10(4000.0)))
            maps_p = float(rng.uniform(0.10, 0.35))
            maps_a = float(rng.uniform(0.015, 0.055))

        sample = out[bi]  # (L, C, H, W)
        if maps_p > 0.0 or maps_a > 0.0:
            # Shared static channel error across all L*C frames in this clip
            flat_maps = sample.reshape(1, l_len * c_ch, h, w)
            sample = phys_layer.maps(flat_maps, phase_err_std_rad=maps_p, amp_err_std=maps_a).reshape(l_len, c_ch, h, w)
        if lw_hz > 0.0:
            # Independent slow-time laser Wiener phase per aperture frame
            flat_mwp = sample.reshape(l_len * c_ch, 1, h, w)
            degraded, _ = phys_layer.mwp(flat_mwp, linewidth_hz=lw_hz, include_mzm=True, include_noise=True)
            sample = degraded.reshape(l_len, c_ch, h, w)
        out[bi] = sample
    return out, n_degraded


@torch.no_grad()
def _evaluate_soft_tbd_val_streaming(
    model: RotSoftTBDCenterNet,
    val_stacks_u8: np.ndarray,
    val_steps: np.ndarray,
    val_gts: Sequence[BoxDetection],
    device: torch.device,
    *,
    nms_iou: float = 0.35,
    contrast_gains: Sequence[float] = (0.0, 1.35),
) -> Dict[str, object]:
    """Strictly causal streaming evaluation of ``RotSoftTBDCenterNet`` on SNL val ``521..600``."""
    model.eval()
    n_val, _, h, w = val_stacks_u8.shape
    use_amp = device.type == "cuda"
    gh, gw = (h + 1) // model.out_stride, (w + 1) // model.out_stride
    s2_grid = build_base_pixel_grid(gh, gw, device, dtype=torch.float32)

    best: Dict[str, object] = {"score_key": -1.0}
    for cg in contrast_gains:
        has_gain = bool(cg > 0.0 and abs(cg - 1.0) > 1e-3)
        state: Optional[torch.Tensor] = None
        state_g: Optional[torch.Tensor] = None
        probs: Optional[torch.Tensor] = None
        probs_g: Optional[torch.Tensor] = None
        raw_decoded: List[Tuple[np.ndarray, np.ndarray]] = []

        for t in range(n_val):
            s_in = torch.from_numpy(val_stacks_u8[t]).to(device=device, dtype=torch.float32).unsqueeze(0) * (1.0 / 255.0)
            step_m = _scale_affine_matrix(val_steps[t], model.out_stride)[None]
            with torch.amp.autocast("cuda", enabled=use_amp):
                if has_gain:
                    b_in = torch.cat((s_in, local_gain_view(s_in, cg)), dim=0)
                    prev_s = torch.cat((state, state_g), dim=0) if (state is not None and state_g is not None) else None
                    prev_p = torch.cat((probs, probs_g), dim=0) if (probs is not None and probs_g is not None) else None
                    step_b = np.concatenate((step_m, step_m), axis=0) if prev_s is not None else None
                    pred_b, next_s, next_p = model.forward_step(
                        b_in,
                        prev_state=prev_s,
                        prev_probs=prev_p,
                        step_matrices_b23=step_b,
                        base_grid_hw3=s2_grid,
                    )
                    state, state_g = next_s[0:1], next_s[1:2]
                    probs, probs_g = next_p[0:1], next_p[1:2]
                    pred_f = fuse_center_maps([pred_b[0:1].float(), pred_b[1:2].float()])[0]
                else:
                    pred_map, state, probs = model.forward_step(
                        s_in,
                        prev_state=state,
                        prev_probs=probs,
                        step_matrices_b23=step_m if state is not None else None,
                        base_grid_hw3=s2_grid,
                    )
                    pred_f = pred_map.float()[0]
            boxes, scores = decode_rot_center_map(
                model.base,
                pred_f,
                h,
                w,
                score_thresh=0.06,
                nms_iou=nms_iou,
                occupancy_power=0.0,
            )
            raw_decoded.append((boxes, scores))

        for thr in np.linspace(0.08, 0.42, 18):
            dets: List[BoxDetection] = []
            for t, (boxes, scores) in enumerate(raw_decoded):
                keep = scores >= float(thr)
                for b, sc in zip(boxes[keep], scores[keep]):
                    dets.append(
                        BoxDetection(
                            frame_id=t + 1,
                            x1=float(b[0]),
                            y1=float(b[1]),
                            x2=float(b[2]),
                            y2=float(b[3]),
                            score=float(sc),
                            class_id=0,
                            track_id=-1,
                            cx=0.5 * float(b[0] + b[2]),
                            cy=0.5 * float(b[1] + b[3]),
                        )
                    )
            m50 = evaluate_detection_and_froc(dets, val_gts, num_frames=n_val, iou_threshold=0.50)
            m30 = evaluate_detection_and_froc(dets, val_gts, num_frames=n_val, iou_threshold=0.30)
            tp50, fp50, fn50 = int(m50["tp"]), int(m50["fp"]), int(m50["fn"])
            tp30, fp30, fn30 = int(m30["tp"]), int(m30["fp"]), int(m30["fn"])
            f1_50 = (2.0 * tp50) / max(1, 2 * tp50 + fp50 + fn50)
            f1_30 = (2.0 * tp30) / max(1, 2 * tp30 + fp30 + fn30)
            ap50 = float(m50["ap"])
            ap30 = float(m30["ap"])
            fa30 = float(m30["fa_per_frame"])
            r1_30 = float(m30.get("froc", {}).get("1.0", 0.0))
            fa_pen = max(0.0, fa30 - 12.0) * 0.002
            score_key = ap30 + 0.45 * ap50 + 0.25 * f1_50 + 0.15 * r1_30 - fa_pen
            if score_key > float(best["score_key"]):
                best = {
                    "score_key": score_key,
                    "threshold": round(float(thr), 4),
                    "contrast_gain": float(cg),
                    "nms_iou": float(nms_iou),
                    "map_50": ap50,
                    "f1_50": float(f1_50),
                    "map_30": ap30,
                    "f1_30": float(f1_30),
                    "recall_at_1fa_30": r1_30,
                    "fa_per_frame_30": fa30,
                }
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description="P3 End-to-End Soft-TBD + Online MWP/MAPS Training")
    parser.add_argument("--data-root", type=Path, default=Path("data/snl_v2_aligned"))
    parser.add_argument("--external-root", type=Path, default=Path("runs/snl-causal-study/external-sar"))
    parser.add_argument("--init-weights", type=Path, default=Path("runs/p2_rot_center/weights/rot_center_p2_causal.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/p3_soft_tbd"))
    parser.add_argument("--base-ori-ch", type=int, default=24)
    parser.add_argument("--train-start", type=int, default=31)
    parser.add_argument("--clip-len", type=int, default=4)
    parser.add_argument("--tile", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--steps-per-epoch", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--nwd-scale", type=float, default=6.0)
    parser.add_argument("--physics-prob", type=float, default=0.45)
    parser.add_argument("--aux-raw-weight", type=float, default=0.25)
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
        f"[p3_train] prepared SNL<=520 + {len(inj_seqs)} disjoint-ICEYE injection seqs + "
        f"{len(empty_seqs)} real empty clutter seqs in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    boxes_by_fid: Dict[int, np.ndarray] = {}
    for fid, gts in seq_tr.annotations_by_frame.items():
        boxes_by_fid[int(fid)] = np.asarray([[g.x1, g.y1, g.x2, g.y2] for g in gts], dtype=np.float32).reshape(-1, 4)
    val_gts: List[BoxDetection] = [g for gts in seq_val.annotations_by_frame.values() for g in gts]
    cp_bank = _build_copy_paste_clip_bank(train_stacks_u8, boxes_by_fid, args.train_start, args.clip_len, seed=args.seed)

    model = RotSoftTBDCenterNet(base_ori_ch=args.base_ori_ch, use_gru=True, use_dual_pool=True).to(dev)
    loaded_init = False
    if args.init_weights.is_file():
        st = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        model.base.load_state_dict(st, strict=True)
        loaded_init = True
        print(f"[p3_train] loaded P2 base weights from {args.init_weights}", flush=True)
    else:
        print(f"[p3_train] WARNING: init weights not found at {args.init_weights}; training from scratch", flush=True)

    phys_layer = DifferentiableMWPMAPSLayer(prf_hz=1000.0, num_channels=3).to(dev)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.base.parameters()), "lr": args.lr * 0.25},
            {"params": list(model.soft_tbd.parameters()), "lr": args.lr * 1.5},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    s2_tile = args.tile // 2
    s2_grid = build_base_pixel_grid(s2_tile, s2_tile, dev, dtype=torch.float32)

    weights_dir = args.out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    # Record epoch-0 baseline validation before fine-tuning
    init_val = _evaluate_soft_tbd_val_streaming(model, val_stacks_u8, val_steps, val_gts, dev)
    print(
        f"[p3_train] epoch=00 (init) val mAP@0.5={init_val['map_50']:.4f} "
        f"mAP@0.3={init_val['map_30']:.4f} R@1FA={init_val['recall_at_1fa_30']:.4f} "
        f"FA={init_val['fa_per_frame_30']:.2f}",
        flush=True,
    )
    best_val: Dict[str, object] = dict(init_val)
    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: List[Dict[str, object]] = [{"epoch": 0, "loss": 0.0, "val": init_val}]

    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_phys_clips = 0
        for _ in range(args.steps_per_epoch):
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

            # Online GPU differentiable MWP + MAPS domain randomization
            if args.physics_prob > 0.0:
                with torch.no_grad():
                    clip_t, n_deg = _apply_online_physics_aug(clip_t, phys_layer, rng, physics_prob=args.physics_prob)
                ep_phys_clips += n_deg

            optimizer.zero_grad(set_to_none=True)
            state: Optional[torch.Tensor] = None
            probs: Optional[torch.Tensor] = None
            loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
            weight_acc = 0.0
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                for k in range(args.clip_len):
                    if k == 0 and args.clip_len >= 4:
                        with torch.no_grad():
                            _, state, probs = model.forward_step(
                                clip_t[:, k],
                                prev_state=None,
                                prev_probs=None,
                                step_matrices_b23=None,
                                base_grid_hw3=s2_grid,
                            )
                        state = state.detach()
                        probs = probs.detach()
                        model._last_raw_pred = None
                        continue

                    pred_k, state, probs = model.forward_step(
                        clip_t[:, k],
                        prev_state=state,
                        prev_probs=probs,
                        step_matrices_b23=step_np[:, k] if state is not None else None,
                        base_grid_hw3=s2_grid,
                    )
                    raw_k = model._last_raw_pred
                    model._last_raw_pred = None

                    step_w = 1.0 if k >= 2 else 0.5
                    loss_ref = rot_center_nwd_loss(
                        model.base,
                        pred_k.float(),
                        boxes_seq[k],
                        args.tile,
                        args.tile,
                        nwd_scale=args.nwd_scale,
                        rank_peaks=True,
                    )
                    loss_step = loss_ref
                    if raw_k is not None and args.aux_raw_weight > 0.0:
                        loss_raw = rot_center_nwd_loss(
                            model.base,
                            raw_k.float(),
                            boxes_seq[k],
                            args.tile,
                            args.tile,
                            nwd_scale=args.nwd_scale,
                            rank_peaks=False,
                        )
                        loss_step = loss_step + float(args.aux_raw_weight) * loss_raw
                    loss_acc = loss_acc + step_w * loss_step
                    weight_acc += step_w

                loss = loss_acc / float(max(weight_acc, 1e-6))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.detach().item())

        scheduler.step()
        mean_loss = ep_loss / float(args.steps_per_epoch)

        if ep % args.eval_interval == 0 or ep == args.epochs:
            val_res = _evaluate_soft_tbd_val_streaming(model, val_stacks_u8, val_steps, val_gts, dev)
            elapsed = time.perf_counter() - t_start
            print(
                f"[p3_train] epoch={ep:02d}/{args.epochs} loss={mean_loss:.4f} "
                f"phys_clips={ep_phys_clips}/{args.steps_per_epoch * args.batch_size} "
                f"val mAP@0.5={val_res['map_50']:.4f} mAP@0.3={val_res['map_30']:.4f} "
                f"R@1FA={val_res['recall_at_1fa_30']:.4f} FA={val_res['fa_per_frame_30']:.2f} "
                f"thr={val_res['threshold']} cg={val_res['contrast_gain']} elapsed={elapsed:.1f}s",
                flush=True,
            )
            history.append({"epoch": ep, "loss": round(mean_loss, 5), "val": val_res})
            if float(val_res["score_key"]) > float(best_val["score_key"]):
                best_val = dict(val_res)
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(
                f"[p3_train] epoch={ep:02d}/{args.epochs} loss={mean_loss:.4f} "
                f"phys_clips={ep_phys_clips}/{args.steps_per_epoch * args.batch_size}",
                flush=True,
            )

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    model.to(dev).eval()

    total_params = sum(p.numel() for p in model.parameters())
    soft_tbd_params = sum(p.numel() for p in model.soft_tbd.parameters())

    meta = {
        "architecture": "rot_soft_tbd",
        "init_weights": str(args.init_weights) if loaded_init else "scratch",
        "params": int(total_params),
        "soft_tbd_params": int(soft_tbd_params),
        "train_frames": [1, 520],
        "val_frames": [521, 600],
        "physics_prob": float(args.physics_prob),
        "aux_raw_weight": float(args.aux_raw_weight),
        "threshold": float(best_val["threshold"]),
        "contrast_gain": float(best_val["contrast_gain"]),
        "nms_iou": float(best_val["nms_iou"]),
        "occupancy_power": 0.0,
        "use_affine": True,
        "lags": list(ALIGNED_LAGS),
        "val_metrics": best_val,
    }
    save_soft_tbd_checkpoint(
        model,
        weights_dir / "rot_soft_tbd.pt",
        weights_dir / "rot_soft_tbd.json",
        meta,
    )

    summary = {
        "params": int(total_params),
        "soft_tbd_params": int(soft_tbd_params),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "best_val": best_val,
        "history": history,
    }
    (args.out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[p3_train] DONE params={total_params:,} (soft_tbd={soft_tbd_params:,}) "
        f"best_val mAP@0.5={best_val['map_50']:.4f} mAP@0.3={best_val['map_30']:.4f} "
        f"R@1FA={best_val['recall_at_1fa_30']:.4f} FA={best_val['fa_per_frame_30']:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
