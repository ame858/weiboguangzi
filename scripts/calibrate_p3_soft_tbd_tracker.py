"""Calibrate long-horizon CausalAffineTBDTracker on top of frozen ``rot_soft_tbd``.

Runs strictly on SNL ``val = 521..600`` (zero retraining, zero access to SNL
``601..899`` or held-out external SAR scenes) and writes
``runs/p3_soft_tbd/weights/rot_soft_tbd_tracked.json`` pointing to the frozen
``rot_soft_tbd.pt`` weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_rot_center import _calibrate_tbd_on_val, _extract_stacks_and_steps
from videosar.center_causal import ALIGNED_LAGS, CausalAffineTBDTracker, fuse_center_maps, local_gain_view
from videosar.datasets.snl import SNLDataset
from videosar.gpu_ops import affine_stack_to_rgb_pair_torch, build_base_pixel_grid, resolve_torch_device
from videosar.metrics import BoxDetection, evaluate_detection_and_froc
from videosar.rot_center_net import _scale_affine_matrix, decode_rot_center_map
from videosar.soft_tbd import load_soft_tbd_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate CausalAffineTBDTracker for rot_soft_tbd on SNL val 521..600")
    parser.add_argument("--data-root", type=Path, default=Path("data/snl_v2_aligned"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/p3_soft_tbd/weights/rot_soft_tbd.json"))
    parser.add_argument("--out-meta", type=Path, default=Path("runs/p3_soft_tbd/weights/rot_soft_tbd_tracked.json"))
    parser.add_argument("--vel-leads", type=str, default="0.0", help="Comma-separated vel_lead candidates (use 0.0 for universal zero-lag consistency)")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = resolve_torch_device(args.device)
    model, meta = load_soft_tbd_checkpoint(args.checkpoint, device=dev)
    model.eval()

    ds_val = SNLDataset(
        args.data_root,
        split="test",
        train_start_frame=1,
        train_end_frame=520,
        guard_gap_frames=0,
        test_end_frame=600,
        normalize_db=False,
    )
    seq_val = ds_val.sequences[0]
    assert len(seq_val.frame_paths) == 80
    val_gts: List[BoxDetection] = [g for gts in seq_val.annotations_by_frame.values() for g in gts]

    lags = tuple(int(k) for k in meta.get("lags", ALIGNED_LAGS))
    use_affine = bool(meta.get("use_affine", True))
    contrast_gain = float(meta.get("contrast_gain", 1.35))
    nms_iou = float(meta.get("nms_iou", 0.35))

    val_stacks_u8, val_steps = _extract_stacks_and_steps(seq_val.frame_paths, lags, use_affine, dev)
    n_val, _, h, w = val_stacks_u8.shape
    gh, gw = (h + 1) // model.out_stride, (w + 1) // model.out_stride
    s2_grid = build_base_pixel_grid(gh, gw, dev, dtype=torch.float32)
    use_amp = dev.type == "cuda"
    has_gain = bool(contrast_gain > 0.0 and abs(contrast_gain - 1.0) > 1e-3)

    state: Optional[torch.Tensor] = None
    state_g: Optional[torch.Tensor] = None
    probs: Optional[torch.Tensor] = None
    probs_g: Optional[torch.Tensor] = None
    val_maps: List[torch.Tensor] = []
    val_cands: List[Tuple[np.ndarray, np.ndarray]] = []

    with torch.inference_mode():
        for t in range(n_val):
            s_in = (torch.from_numpy(val_stacks_u8[t]).to(device=dev, dtype=torch.float32) * (1.0 / 255.0)).unsqueeze(0)
            step_m = _scale_affine_matrix(val_steps[t], model.out_stride)[None]
            with torch.amp.autocast("cuda", enabled=use_amp):
                if has_gain:
                    b_in = torch.cat((s_in, local_gain_view(s_in, contrast_gain)), dim=0)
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

            val_maps.append(pred_f.detach().cpu())
            boxes, scores = decode_rot_center_map(
                model.base,
                pred_f,
                h,
                w,
                score_thresh=0.03,
                nms_iou=nms_iou,
                occupancy_power=0.0,
                max_candidates=256,
            )
            val_cands.append((boxes, scores))

    vel_lead_list = tuple(float(v.strip()) for v in args.vel_leads.split(",") if v.strip())
    shadow_maps_list: List[Tuple[np.ndarray, np.ndarray]] = []
    for t in range(n_val):
        st_t = torch.from_numpy(val_stacks_u8[t]).to(device=dev, dtype=torch.float32) * (1.0 / 255.0)
        _, _, sm = affine_stack_to_rgb_pair_torch(st_t, need_unsigned=False, need_signed=False, return_shadow_maps=True)
        assert sm is not None
        shadow_maps_list.append(sm)

    best: Dict[str, object] = {"score_key": -1.0}
    for out_th in (0.08, 0.10, 0.13, 0.16, 0.20, 0.24):
        for vel_lead in vel_lead_list:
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
                        model=model.base,  # type: ignore[arg-type]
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

    out_payload: Dict[str, object] = dict(meta)
    out_payload["architecture"] = "rot_soft_tbd_tracked"
    out_payload["tbd_enabled"] = True
    out_payload["threshold"] = float(best["out_thresh"])
    out_payload["tbd_config"] = {
        "cand_min": 0.03,
        "center_decode_thresh": 0.03,
        "out_thresh": float(best["out_thresh"]),
        "init_gate_px": 15.0,
        "track_gate_px": 8.5,
        "max_age": 4,
        "min_disp_gnd": 2.5,
        "min_speed_gnd": 0.6,
        "box_smooth": 0.50,
        "vel_lead": float(best["vel_lead"]),
        "coast_frames": int(best["coast_frames"]),
        "tbd_probe": True,
        "unconf_mult": 0.60,
        "static_mult": 0.25,
        "boost_coeff": 0.05,
        "post_nms_iou": 0.40,
    }
    out_payload["val_metrics_tbd"] = best

    args.out_meta.parent.mkdir(parents=True, exist_ok=True)
    args.out_meta.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"[p3_tbd_cal] saved {args.out_meta} in {time.perf_counter() - t0:.1f}s | "
        f"val mAP@0.5={best['map50']:.4f} mAP@0.3={best['map30']:.4f} "
        f"R@1FA={best['recall_1fa']:.4f} FA={best['fa_per_frame']:.2f} "
        f"out_th={best['out_thresh']} vel_lead={best['vel_lead']} coast={best['coast_frames']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
