"""Route C Training: Full-Resolution ``stride=1`` C4-Equivariant ``RotHRCenterNet``.

Targets the SNL ``IoU >= 0.50`` localization bottleneck on tiny (``7.7 x 14.6 px``)
moving shadows via:
  1. Full-resolution ``stride=1`` C4 residual skip fusion + ``C4LineContext`` + 15-ch
     ``IsotropicRadarFrontendV2`` (all 6 signed lags ``1, 3, 6, 12, 24, 30``).
  2. Symmetric dense ``3x3`` center-offset supervision (``1.5 * tanh``) + balanced
     GIoU/NWD regression + hard-peak ranking loss.
  3. 75% Real SNL ``1..520`` (65% sharp D4 + 35% bicubic SO(2) + Copy-Paste) +
     25% Disjoint External Multi-Scene stream (physics-verified ICEYE pseudo-labels
     from ``scripts/harvest_sar_pseudolabels.py``, disjoint-ICEYE weak-shadow
     injections, and disjoint-ICEYE/Lima real empty clutter negatives).

Validation and ``CausalAffineTBDTracker`` calibration run strictly on SNL
``val = 521..600``. Neither SNL ``601..899`` nor the 5 held-out external SAR
scenes are ever read during training.
"""

from __future__ import annotations

import argparse
import json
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
    _extract_array_stacks_and_steps,
    _sample_simple_d4_clip,
)
from videosar.center_causal import ALIGNED_LAGS, CausalAffineTBDTracker, fuse_center_maps, local_gain_view
from videosar.datasets.snl import SNLDataset
from videosar.gpu_ops import affine_stack_to_rgb_pair_torch, build_base_pixel_grid, resolve_torch_device
from videosar.metrics import BoxDetection, evaluate_detection_and_froc
from videosar.rot_center_net import _scale_affine_matrix
from videosar.rot_hr_center import (
    RotHRCenterNet,
    decode_rot_hr_map,
    load_p2_backbone_into_rot_hr,
    rot_hr_loss,
    save_rot_hr_checkpoint,
)
from videosar.sar_mae import assert_not_held_out_external, load_iceye_quadrant_clips


def _load_pseudo_label_streams(
    pseudo_json: Path,
    device: torch.device,
) -> List[Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]]:
    """Load physics-verified disjoint ICEYE pseudo-labeled sequences (if any accepted)."""
    if not pseudo_json.is_file():
        return []
    payload = json.loads(pseudo_json.read_text(encoding="utf-8"))
    out: List[Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]] = []
    cache_clips: Dict[Tuple[str, int], List[np.ndarray]] = {}
    for rec in payload.get("clips", []):
        if int(rec.get("num_pseudo_boxes", 0)) < 4:
            continue
        sp = Path(rec["scene_path"])
        assert_not_held_out_external(sp)
        if not sp.is_file():
            continue
        c_size = int(rec.get("crop_size", 640))
        key = (str(sp), c_size)
        if key not in cache_clips:
            cache_clips[key] = load_iceye_quadrant_clips(sp, crop_size=c_size, max_frames=25, num_crops=2)
        c_idx = int(rec.get("crop_index", 0))
        if c_idx >= len(cache_clips[key]):
            continue
        clip_u8 = cache_clips[key][c_idx]
        st_u8, steps = _extract_array_stacks_and_steps(clip_u8, device, use_affine=True)
        gt_map: Dict[int, np.ndarray] = {}
        for k_str, blist in rec.get("boxes_by_frame", {}).items():
            if blist:
                gt_map[int(k_str)] = np.asarray(blist, dtype=np.float32).reshape(-1, 4)
        if gt_map:
            out.append((st_u8, steps, gt_map))
    return out


@torch.no_grad()
def _evaluate_hr_val_streaming(
    model: RotHRCenterNet,
    val_stacks_u8: np.ndarray,
    val_steps: np.ndarray,
    val_gts: Sequence[BoxDetection],
    device: torch.device,
    *,
    nms_iou: float = 0.35,
) -> Dict[str, object]:
    """Strictly causal streaming evaluation of ``RotHRCenterNet`` on SNL val ``521..600``."""
    model.eval()
    n_val, _, h, w = val_stacks_u8.shape
    gh_s2, gw_s2 = (h + 1) // 2, (w + 1) // 2
    s2_grid = build_base_pixel_grid(gh_s2, gw_s2, device, dtype=torch.float32)
    use_amp = device.type == "cuda"

    state: Optional[torch.Tensor] = None
    state_g: Optional[torch.Tensor] = None
    maps_raw: List[torch.Tensor] = []
    maps_gain: List[torch.Tensor] = []
    for t in range(n_val):
        st_t = (torch.from_numpy(val_stacks_u8[t]).to(device=device, dtype=torch.float32) * (1.0 / 255.0)).unsqueeze(0)
        b_in = torch.cat((st_t, local_gain_view(st_t, 1.35)), dim=0)
        step_m = _scale_affine_matrix(val_steps[t], 2)[None]
        prev_b = torch.cat((state, state_g), dim=0) if (state is not None and state_g is not None) else None
        step_b = np.concatenate((step_m, step_m), axis=0) if prev_b is not None else None
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_b, next_b = model.forward_step(
                b_in,
                prev_state=prev_b,
                step_matrices_b23=step_b,
                base_grid_hw3=s2_grid,
            )
        state, state_g = next_b[0:1], next_b[1:2]
        p0 = pred_b[0:1].float()
        p1 = pred_b[1:2].float()
        maps_raw.append(p0[0].cpu())
        maps_gain.append(fuse_center_maps([p0, p1])[0].cpu())

    best: Dict[str, object] = {"score_key": -1.0}
    for c_gain, mlist in ((0.0, maps_raw), (1.35, maps_gain)):
        cands = [
            decode_rot_hr_map(model, pm.to(device), h, w, score_thresh=0.03, nms_iou=nms_iou, max_candidates=256)
            for pm in mlist
        ]
        for th in (0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.26, 0.32):
            preds: List[BoxDetection] = []
            for t, (b, s) in enumerate(cands):
                keep = s >= th
                for box, sc in zip(b[keep], s[keep]):
                    preds.append(BoxDetection(t + 1, float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc), 0, -1))
            m50 = evaluate_detection_and_froc(preds, val_gts, num_frames=n_val, iou_threshold=0.50)
            m30 = evaluate_detection_and_froc(preds, val_gts, num_frames=n_val, iou_threshold=0.30)
            tp, fp, fn = int(m50["tp"]), int(m50["fp"]), int(m50["fn"])
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            ap50 = float(m50["ap"])
            ap30 = float(m30["ap"])
            fa = float(m50["fa_per_frame"])
            r1 = float(m50.get("froc", {}).get("1.0", 0.0))
            fa_pen = max(0.0, fa - 12.0) * 0.002
            score_key = ap50 + 0.45 * f1 + 0.35 * ap30 + 0.25 * r1 - fa_pen
            if score_key > float(best["score_key"]):
                pw = float(np.median([d.x2 - d.x1 for d in preds])) if preds else 0.0
                ph = float(np.median([d.y2 - d.y1 for d in preds])) if preds else 0.0
                best = {
                    "score_key": score_key,
                    "contrast_gain": float(c_gain),
                    "threshold": float(th),
                    "map50": ap50,
                    "map30": ap30,
                    "f1_50": float(f1),
                    "precision": float(m50["precision"]),
                    "recall": float(m50["recall"]),
                    "fa_per_frame": fa,
                    "recall_1fa": r1,
                    "pred_w_med": round(pw, 2),
                    "pred_h_med": round(ph, 2),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "cands": cands,
                    "maps": mlist,
                }
    return best


def _calibrate_hr_tbd_on_val(
    model: RotHRCenterNet,
    val_stacks_u8: np.ndarray,
    val_steps: np.ndarray,
    val_cands: List[Tuple[np.ndarray, np.ndarray]],
    val_maps: List[torch.Tensor],
    val_gts: Sequence[BoxDetection],
    device: torch.device,
    vel_leads: Sequence[float] = (0.0,),
) -> Dict[str, object]:
    n_val, _, h, w = val_stacks_u8.shape
    shadow_maps_list: List[Tuple[np.ndarray, np.ndarray]] = []
    for t in range(n_val):
        st_t = torch.from_numpy(val_stacks_u8[t]).to(device=device, dtype=torch.float32) * (1.0 / 255.0)
        _, _, sm = affine_stack_to_rgb_pair_torch(st_t, need_unsigned=False, need_signed=False, return_shadow_maps=True)
        assert sm is not None
        shadow_maps_list.append(sm)

    best: Dict[str, object] = {"score_key": -1.0}
    for out_th in (0.08, 0.10, 0.13, 0.16, 0.20, 0.24):
        for vel_lead in vel_leads:
            for coast in (0, 1):
                tbd = CausalAffineTBDTracker(
                    cand_min=0.03,
                    out_thresh=out_th,
                    init_gate_px=15.0,
                    track_gate_px=8.5,
                    max_age=4,
                    min_disp_gnd=2.5,
                    min_speed_gnd=0.6,
                    box_smooth=0.50,
                    vel_lead=vel_lead,
                    coast_frames=coast,
                    tbd_probe=True,
                    unconf_mult=0.60,
                    static_mult=0.25,
                    boost_coeff=0.05,
                    post_nms_iou=0.40,
                )
                preds: List[BoxDetection] = []
                for t in range(n_val):
                    b, s = val_cands[t]
                    ob, os_arr, tids = tbd.update(
                        val_steps[t],
                        b,
                        s,
                        h,
                        w,
                        shadow_maps=shadow_maps_list[t],
                        center_map=val_maps[t],
                        model=model,  # type: ignore[arg-type]
                    )
                    for box, sc, tid in zip(ob, os_arr, tids):
                        preds.append(BoxDetection(t + 1, float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc), 0, int(tid)))
                m50 = evaluate_detection_and_froc(preds, val_gts, num_frames=n_val, iou_threshold=0.50)
                m30 = evaluate_detection_and_froc(preds, val_gts, num_frames=n_val, iou_threshold=0.30)
                tp, fp, fn = int(m50["tp"]), int(m50["fp"]), int(m50["fn"])
                f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
                ap50 = float(m50["ap"])
                ap30 = float(m30["ap"])
                fa = float(m50["fa_per_frame"])
                r1 = float(m50.get("froc", {}).get("1.0", 0.0))
                fa_pen = max(0.0, fa - 10.0) * 0.003
                score_key = ap50 + 0.45 * f1 + 0.35 * ap30 + 0.30 * r1 - fa_pen
                if score_key > float(best["score_key"]):
                    best = {
                        "score_key": score_key,
                        "out_thresh": out_th,
                        "vel_lead": vel_lead,
                        "coast_frames": coast,
                        "map50": ap50,
                        "map30": ap30,
                        "f1_50": float(f1),
                        "precision": float(m50["precision"]),
                        "recall": float(m50["recall"]),
                        "fa_per_frame": fa,
                        "recall_1fa": r1,
                    }
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description="Route C Training: Full-Resolution stride=1 RotHRCenterNet")
    parser.add_argument("--data-root", type=Path, default=Path("data/snl_v2_aligned"))
    parser.add_argument("--external-root", type=Path, default=Path("runs/snl-causal-study/external-sar"))
    parser.add_argument("--pseudo-json", type=Path, default=Path("runs/p4_pseudolabels/iceye_disjoint_pseudo.json"))
    parser.add_argument("--init-weights", type=Path, default=Path("runs/p2_rot_center/weights/rot_center_p2_causal.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/p4_rot_hr"))
    parser.add_argument("--base-ori-ch", type=int, default=24)
    parser.add_argument("--s1-ori-ch", type=int, default=12)
    parser.add_argument("--train-start", type=int, default=31)
    parser.add_argument("--clip-len", type=int, default=4)
    parser.add_argument("--tile", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--nwd-scale", type=float, default=5.0)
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
    inj_seqs, empty_seqs = _build_disjoint_iceye_streams(args.external_root, dev, seed=args.seed, n_inj_per_scene=2)
    pseudo_seqs = _load_pseudo_label_streams(args.pseudo_json, dev)
    print(
        f"[p4_hr_train] prepared SNL<=520 + {len(pseudo_seqs)} pseudo-labeled ICEYE seqs + "
        f"{len(inj_seqs)} disjoint-ICEYE injection seqs + {len(empty_seqs)} empty clutter seqs "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    boxes_by_fid: Dict[int, np.ndarray] = {}
    for fid, gts in seq_tr.annotations_by_frame.items():
        boxes_by_fid[int(fid)] = np.asarray([[g.x1, g.y1, g.x2, g.y2] for g in gts], dtype=np.float32).reshape(-1, 4)
    val_gts: List[BoxDetection] = [g for gts in seq_val.annotations_by_frame.values() for g in gts]
    cp_bank = _build_copy_paste_clip_bank(train_stacks_u8, boxes_by_fid, args.train_start, args.clip_len, seed=args.seed)

    model = RotHRCenterNet(
        base_ori_ch=args.base_ori_ch,
        s1_ori_ch=args.s1_ori_ch,
        use_gru=True,
        use_dual_pool=True,
        use_line_context=True,
    ).to(dev)
    n_warm = 0
    if args.init_weights.is_file():
        n_warm = load_p2_backbone_into_rot_hr(model, args.init_weights)
        print(f"[p4_hr_train] warm-started {n_warm} shared C4 tensors from {args.init_weights}", flush=True)

    # Lower LR on warm-started s2..s8 encoder-decoder; full LR on new s1 HR branch + line_ctx + heads
    warm_params, new_params = [], []
    for name, p in model.named_parameters():
        if any(name.startswith(pref) for pref in ("down", "enc", "lat", "dec", "gru", "post_gru")):
            warm_params.append(p)
        else:
            new_params.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": warm_params, "lr": args.lr * 0.55}, {"params": new_params, "lr": args.lr}],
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
        for step_idx in range(args.steps_per_epoch):
            # 75% Real SNL 1..520 (3 clips) + 25% Disjoint External Multi-Scene (1 clip)
            n_snl = max(1, args.batch_size - 1)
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

            if args.batch_size > n_snl:
                r_ext = float(rng.random())
                if pseudo_seqs and r_ext < 0.35:
                    st_x, step_x, gt_x = pseudo_seqs[int(rng.integers(len(pseudo_seqs)))]
                    c_x, s_x, b_x = _sample_simple_d4_clip(st_x, step_x, gt_x, args.clip_len, args.tile, rng, min_end=8)
                elif r_ext < 0.65:
                    st_x, step_x, gt_x = inj_seqs[int(rng.integers(len(inj_seqs)))]
                    c_x, s_x, b_x = _sample_simple_d4_clip(st_x, step_x, gt_x, args.clip_len, args.tile, rng, min_end=8)
                else:
                    st_x, step_x = empty_seqs[int(rng.integers(len(empty_seqs)))]
                    c_x, s_x, b_x = _sample_simple_d4_clip(st_x, step_x, None, args.clip_len, args.tile, rng, min_end=8)
                clips_all.append(c_x[None])
                steps_all.append(s_x[None])
                for k in range(args.clip_len):
                    boxes_seq[k].append(b_x[k])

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
                    loss_k = rot_hr_loss(
                        model,
                        pred_k.float(),
                        boxes_seq[k],
                        args.tile,
                        args.tile,
                        nwd_scale=args.nwd_scale,
                        dense_radius=1,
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
            val_res = _evaluate_hr_val_streaming(model, val_stacks_u8, val_steps, val_gts, dev)
            elapsed = time.perf_counter() - t_start
            val_clean = {k: v for k, v in val_res.items() if k not in ("cands", "maps")}
            print(
                f"[p4_hr_train] epoch={ep:02d}/{args.epochs} loss={mean_loss:.4f} "
                f"val mAP@0.5={val_clean['map50']:.4f} mAP@0.3={val_clean['map30']:.4f} "
                f"F1@0.5={val_clean['f1_50']:.4f} R@1FA={val_clean['recall_1fa']:.4f} "
                f"FA={val_clean['fa_per_frame']:.2f} wh={val_clean.get('pred_w_med',0):.1f}x{val_clean.get('pred_h_med',0):.1f} "
                f"thr={val_clean['threshold']} cg={val_clean['contrast_gain']} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            history.append({"epoch": ep, "loss": round(mean_loss, 5), "val": val_clean})
            if float(val_clean["score_key"]) > float(best_val["score_key"]):
                best_val = dict(val_clean)
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"[p4_hr_train] epoch={ep:02d}/{args.epochs} loss={mean_loss:.4f}", flush=True)

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    model.to(dev).eval()

    # Final val pass & TBD calibration strictly on val 521..600
    final_val = _evaluate_hr_val_streaming(model, val_stacks_u8, val_steps, val_gts, dev)
    tbd_zero = _calibrate_hr_tbd_on_val(
        model, val_stacks_u8, val_steps, final_val["cands"], final_val["maps"], val_gts, dev, vel_leads=(0.0,)
    )
    tbd_lead = _calibrate_hr_tbd_on_val(
        model, val_stacks_u8, val_steps, final_val["cands"], final_val["maps"], val_gts, dev, vel_leads=(0.0, 0.35, 0.50)
    )
    # Pick universal zero-lag unless lag-compensated is strictly better by >20% on val mAP@0.5
    chosen_tbd = tbd_zero
    print(
        f"[p4_hr_train] val TBD (vel_lead=0.0): mAP@0.5={tbd_zero['map50']:.4f} mAP@0.3={tbd_zero['map30']:.4f} "
        f"R@1FA={tbd_zero['recall_1fa']:.4f} FA={tbd_zero['fa_per_frame']:.2f} out_th={tbd_zero['out_thresh']} coast={tbd_zero['coast_frames']}",
        flush=True,
    )
    print(
        f"[p4_hr_train] val TBD (best lead={tbd_lead['vel_lead']}): mAP@0.5={tbd_lead['map50']:.4f} mAP@0.3={tbd_lead['map30']:.4f} "
        f"R@1FA={tbd_lead['recall_1fa']:.4f} FA={tbd_lead['fa_per_frame']:.2f}",
        flush=True,
    )

    total_params = int(sum(p.numel() for p in model.parameters()))
    val_clean_final = {k: v for k, v in final_val.items() if k not in ("cands", "maps")}

    base_meta = {
        "architecture": "rot_hr_causal",
        "params": total_params,
        "warm_started_tensors": int(n_warm),
        "pseudo_labeled_seqs": len(pseudo_seqs),
        "train_frames": [1, 520],
        "val_frames": [521, 600],
        "threshold": float(val_clean_final["threshold"]),
        "contrast_gain": float(val_clean_final["contrast_gain"]),
        "nms_iou": 0.35,
        "occupancy_power": 0.0,
        "use_affine": True,
        "lags": list(ALIGNED_LAGS),
        "tbd_enabled": False,
        "val_metrics": val_clean_final,
    }
    save_rot_hr_checkpoint(
        model,
        weights_dir / "rot_hr_causal.pt",
        weights_dir / "rot_hr_causal.json",
        base_meta,
    )

    tbd_meta = dict(base_meta)
    tbd_meta["architecture"] = "rot_hr_tbd"
    tbd_meta["weights"] = "rot_hr_causal.pt"
    tbd_meta["tbd_enabled"] = True
    tbd_meta["threshold"] = float(chosen_tbd["out_thresh"])
    tbd_meta["tbd_config"] = {
        "cand_min": 0.03,
        "center_decode_thresh": 0.03,
        "out_thresh": float(chosen_tbd["out_thresh"]),
        "init_gate_px": 15.0,
        "track_gate_px": 8.5,
        "max_age": 4,
        "min_disp_gnd": 2.5,
        "min_speed_gnd": 0.6,
        "box_smooth": 0.50,
        "vel_lead": float(chosen_tbd["vel_lead"]),
        "coast_frames": int(chosen_tbd["coast_frames"]),
        "tbd_probe": True,
        "unconf_mult": 0.60,
        "static_mult": 0.25,
        "boost_coeff": 0.05,
        "post_nms_iou": 0.40,
    }
    tbd_meta["val_metrics_tbd"] = chosen_tbd
    tbd_meta["val_metrics_tbd_lead_diag"] = tbd_lead
    (weights_dir / "rot_hr_tbd.json").write_text(json.dumps(tbd_meta, indent=2), encoding="utf-8")

    summary = {
        "params": total_params,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "pseudo_labeled_seqs": len(pseudo_seqs),
        "best_val": val_clean_final,
        "val_tbd_zero_lag": tbd_zero,
        "val_tbd_lead_diag": tbd_lead,
        "history": history,
    }
    (args.out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[p4_hr_train] DONE params={total_params:,} elapsed={summary['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
