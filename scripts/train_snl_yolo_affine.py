"""Train YOLO11s-P2 on LK-RANSAC affine-aligned causal RGB features (SNL 150..520 -> val 521..600)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ensure Ultralytics writes config inside workspace rather than restricted AppData
_YOLO_CFG = REPO_ROOT / "runs/snl_yolo_v2/_ultralytics_cfg"
_YOLO_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CFG))

from videosar.center_causal import ALIGNED_LAGS, extract_causal_affine_stack
from videosar.datasets.snl import SNLDataset
from videosar.metrics import BoxDetection, evaluate_detection_and_froc
from videosar.tracker import SOTrackTracker


def affine_stack_to_rgb(stack_f32: np.ndarray, signed: bool = False) -> np.ndarray:
    """Convert ``(7, H, W)`` aligned causal stack [I_t, A_1, A_3, A_6, A_12, A_24, A_30] -> uint8 RGB.

    When ``signed=False`` (v1): G/B are positive-rectified long/fast darkening.
    When ``signed=True``  (v2): G/B encode centered signed motion dipoles around 0.5
    (darkening > 0.5, trailing brightening < 0.5) using median(A_{1,3,6}) to avoid speckle spikes.
    """
    cur = stack_f32[0]
    mu = cv2.boxFilter(cur, -1, (25, 25), borderType=cv2.BORDER_REPLICATE)
    sq = cv2.boxFilter(cur * cur, -1, (25, 25), borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sq - mu * mu, 0.012 ** 2))
    r_ch = np.clip(0.5 + 0.18 * (cur - mu) / std, 0.0, 1.0)

    q75_bg = np.quantile(stack_f32[3:], 0.75, axis=0)
    if signed:
        g_ch = np.clip(0.5 + 3.0 * (q75_bg - cur), 0.0, 1.0)
        fast_med = np.median(stack_f32[1:4], axis=0)
        b_ch = np.clip(0.5 + 3.0 * (fast_med - cur), 0.0, 1.0)
    else:
        g_ch = np.clip(5.0 * np.maximum(0.0, q75_bg - cur), 0.0, 1.0)
        fast_bg = np.max(stack_f32[1:4], axis=0)
        b_ch = np.clip(5.0 * np.maximum(0.0, fast_bg - cur), 0.0, 1.0)

    rgb = np.stack((r_ch, g_ch, b_ch), axis=-1)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def _write_yolo_sample(img_dir: Path, lbl_dir: Path, stem: str, rgb: np.ndarray, boxes: np.ndarray) -> None:
    h, w = rgb.shape[:2]
    cv2.imwrite(str(img_dir / f"{stem}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    lines = []
    for x0, y0, x1, y1 in boxes:
        bw = max(1.0, float(x1 - x0)) / float(w)
        bh = max(1.0, float(y1 - y0)) / float(h)
        cx = 0.5 * float(x0 + x1) / float(w)
        cy = 0.5 * float(y0 + y1) / float(h)
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/snl_v2_aligned"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/snl_yolo_v2"))
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--train-start", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--signed", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from ultralytics import YOLO

    ds_train = SNLDataset(
        args.data_root, split="train", train_start_frame=1, train_end_frame=520,
        guard_gap_frames=0, test_end_frame=600, normalize_db=False,
    )
    ds_val = SNLDataset(
        args.data_root, split="test", train_start_frame=1, train_end_frame=520,
        guard_gap_frames=0, test_end_frame=600, normalize_db=False,
    )
    seq_tr = ds_train.sequences[0]
    seq_val = ds_val.sequences[0]

    if args.cache_path is not None and args.cache_path.is_file():
        train_stack = np.load(args.cache_path, mmap_mode="r", allow_pickle=False)
        train_is_u8 = train_stack.dtype == np.uint8
    else:
        tr_frames = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in seq_tr.frame_paths], axis=0)
        train_stack = extract_causal_affine_stack(tr_frames, lags=ALIGNED_LAGS, use_affine=True)
        train_is_u8 = False
    val_frames = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in seq_val.frame_paths], axis=0)
    val_stack = extract_causal_affine_stack(val_frames, lags=ALIGNED_LAGS, use_affine=True)

    ds_dir = args.out_dir / "dataset"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    for sp in ("train", "val"):
        (ds_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for fid in range(args.train_start, len(train_stack) + 1):
        st_f = train_stack[fid - 1].astype(np.float32) * (1.0 / 255.0) if train_is_u8 else train_stack[fid - 1]
        rgb = affine_stack_to_rgb(st_f, signed=args.signed)
        gts = seq_tr.annotations_by_frame.get(fid, [])
        boxes = np.asarray([[g.x1, g.y1, g.x2, g.y2] for g in gts], dtype=np.float32).reshape(-1, 4)
        _write_yolo_sample(ds_dir / "images/train", ds_dir / "labels/train", f"tr_{fid:04d}", rgb, boxes)

    val_rgbs: List[np.ndarray] = []
    val_gts: List[BoxDetection] = []
    for t in range(len(val_frames)):
        fid = t + 1
        rgb = affine_stack_to_rgb(val_stack[t], signed=args.signed)
        val_rgbs.append(rgb)
        gts = seq_val.annotations_by_frame.get(fid, [])
        for g in gts:
            val_gts.append(g)
        boxes = np.asarray([[g.x1, g.y1, g.x2, g.y2] for g in gts], dtype=np.float32).reshape(-1, 4)
        _write_yolo_sample(ds_dir / "images/val", ds_dir / "labels/val", f"va_{fid:04d}", rgb, boxes)

    yaml_path = ds_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {ds_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: moving_shadow\n",
        encoding="utf-8",
    )
    print(f"[yolo] prepared {520 - args.train_start + 1} train + {len(val_frames)} val affine RGB images (signed={args.signed}) in {time.perf_counter() - t0:.1f}s", flush=True)

    model = YOLO(str(REPO_ROOT / "configs/yolo11s_p2.yaml")).load(str(REPO_ROOT / "yolo11s.pt"))
    run_name = "yolo11s_p2_signed" if args.signed else "yolo11s_p2_affine"
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="0",
        seed=args.seed,
        deterministic=True,
        cos_lr=True,
        lr0=0.005,
        translate=0.1,
        scale=0.25,
        fliplr=0.5,
        mosaic=0.40,
        mixup=0.0,
        copy_paste=0.30,
        close_mosaic=10,
        erasing=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        project=str((args.out_dir / "runs").resolve()),
        name=run_name,
        exist_ok=True,
        verbose=False,
        workers=0,
    )

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights/best.pt"
    last_pt = save_dir / "weights/last.pt"
    for ckpt_name, ckpt_path in [("best", best_pt), ("last", last_pt)]:
        if not ckpt_path.is_file():
            continue
        det_m = YOLO(str(ckpt_path))
        raw_per_t = []
        for t, rgb in enumerate(val_rgbs):
            res = det_m.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), imgsz=args.imgsz, conf=0.03, iou=0.45, verbose=False, device="0")[0]
            b = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4), dtype=np.float32)
            s = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty(0, dtype=np.float32)
            raw_per_t.append((b, s))
        for conf in (0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35):
            preds = []
            for t, (b, s) in enumerate(raw_per_t):
                for box, sc in zip(b, s):
                    if sc >= conf:
                        preds.append(BoxDetection(t + 1, float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc)))
            m50 = evaluate_detection_and_froc(preds, val_gts, num_frames=len(val_frames), iou_threshold=0.50)
            m30 = evaluate_detection_and_froc(preds, val_gts, num_frames=len(val_frames), iou_threshold=0.30)
            tp50, fp50, fn50 = int(m50["tp"]), int(m50["fp"]), int(m50["fn"])
            f1 = 2 * tp50 / max(1, 2 * tp50 + fp50 + fn50)
            print(
                f"[{ckpt_name}] conf={conf:.2f}: AP50={m50['ap']:.4f} F1={f1:.4f} P={m50['precision']:.3f} R={m50['recall']:.3f} "
                f"TP={tp50} FP={fp50} FA={m50['fa_per_frame']:.2f} | AP30={m30['ap']:.4f} TP30={m30['tp']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
