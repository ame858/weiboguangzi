"""Self-supervised multi-source SAR-MAE pretraining for P2 (zero held-out leakage).

Pretrains ``RotCausalCenterNet``'s C4-equivariant spatial encoder-decoder on:
  1. SNL Eubank Gate train frames ``1..520`` ONLY (airborne Ka-band circular SAR)
  2. 5 strictly disjoint ICEYE X-band satellite Video-SAR scenes (multi-quadrant)
  3. Native 16-bit Lima ``vid-cog`` sub-aperture tile (``native-tile.npy``)

Held-out benchmark assets (``ICEYE_6MC5KR``, ``ICEYE_6QE022``, ``VSDFormer``,
and ``SNL 521..899``) are hard-blocked via ``assert_not_held_out_external``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.center_causal import ALIGNED_LAGS, CausalAffineStack
from videosar.datasets.snl import SNLDataset
from videosar.gpu_ops import resolve_torch_device
from videosar.sar_mae import (
    SARMAEModel,
    apply_causal_sar_mask,
    discover_disjoint_external_sources,
    load_iceye_quadrant_clips,
    load_lima_native_u8,
    sar_mae_loss,
    save_sar_mae_encoder,
)


def _frames_to_causal_stack_u8(
    frames_u8: np.ndarray,
    device: torch.device,
    use_affine: bool = True,
) -> np.ndarray:
    """Convert ``(T, H, W)`` uint8 sequence to ``(T, 7, H, W)`` uint8 causal aligned stacks."""
    aligner = CausalAffineStack(lags=ALIGNED_LAGS, use_affine=use_affine, device=device)
    t_len, h, w = frames_u8.shape
    out = np.empty((t_len, 1 + len(ALIGNED_LAGS), h, w), dtype=np.uint8)
    for t in range(t_len):
        st_t = aligner.push_tensor(frames_u8[t])
        out[t] = torch.clamp(torch.round(st_t * 255.0), 0.0, 255.0).to(torch.uint8).cpu().numpy()
    return out


def _sample_mae_batch(
    pools: List[Tuple[str, np.ndarray, int]],
    batch_size: int,
    tile: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample balanced multi-sensor ``(B, 7, tile, tile)`` float32 patches with sharp D4 aug."""
    out = np.empty((batch_size, 1 + len(ALIGNED_LAGS), tile, tile), dtype=np.float32)
    # 45% SNL airborne Ka-band, 55% external ICEYE / Lima X-band multi-scene
    snl_indices = [i for i, (tag, _, _) in enumerate(pools) if tag == "snl"]
    ext_indices = [i for i, (tag, _, _) in enumerate(pools) if tag != "snl"]

    for bi in range(batch_size):
        if ext_indices and (not snl_indices or rng.random() < 0.55):
            pool_idx = ext_indices[int(rng.integers(len(ext_indices)))]
        else:
            pool_idx = snl_indices[int(rng.integers(len(snl_indices)))]
        _, stacks_u8, min_t = pools[pool_idx]
        t_len, _, h, w = stacks_u8.shape
        t = int(rng.integers(min(min_t, t_len - 1), t_len))
        top = int(rng.integers(0, max(1, h - tile + 1)))
        left = int(rng.integers(0, max(1, w - tile + 1)))
        patch = stacks_u8[t, :, top : top + tile, left : left + tile]
        k_rot = int(rng.integers(0, 4))
        if k_rot:
            patch = np.rot90(patch, k=k_rot, axes=(-2, -1))
        if rng.random() < 0.5:
            patch = patch[..., ::-1]
        out[bi] = np.ascontiguousarray(patch).astype(np.float32) * (1.0 / 255.0)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Pretrain P2 SAR-MAE C4 spatial backbone on multi-source real SAR")
    parser.add_argument("--snl-root", type=Path, default=Path("data/snl_v2_aligned"))
    parser.add_argument("--external-root", type=Path, default=Path("runs/snl-causal-study/external-sar"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/p2_sar_mae"))
    parser.add_argument("--base-ori-ch", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps-per-epoch", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tile", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--mask-ratio", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = resolve_torch_device(args.device)

    t0 = time.perf_counter()
    pools: List[Tuple[str, np.ndarray, int]] = []
    source_manifest: List[str] = []

    # 1. SNL train frames 1..520 ONLY (zero leakage of 521..899)
    ds_tr = SNLDataset(
        args.snl_root,
        split="train",
        train_start_frame=1,
        train_end_frame=520,
        guard_gap_frames=0,
        test_end_frame=600,
        normalize_db=False,
    )
    snl_frames = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in ds_tr.sequences[0].frame_paths], axis=0)
    pools.append(("snl", _frames_to_causal_stack_u8(snl_frames, dev, use_affine=True), 30))
    source_manifest.append(f"snl_train_1_520:{snl_frames.shape}")

    # 2. Strictly disjoint ICEYE X-band scenes + 16-bit Lima vid-cog tile
    iceye_paths, lima_path = discover_disjoint_external_sources(args.external_root)
    for mp4_p in iceye_paths:
        clips = load_iceye_quadrant_clips(mp4_p, crop_size=640, max_frames=25, num_crops=3)
        for ci, clip in enumerate(clips):
            pools.append((f"iceye_{mp4_p.stem[:12]}_{ci}", _frames_to_causal_stack_u8(clip, dev, use_affine=True), 6))
            source_manifest.append(f"{mp4_p.name}#crop{ci}:{clip.shape}")

    if lima_path is not None:
        lima_u8 = load_lima_native_u8(lima_path)
        pools.append(("lima_native16", _frames_to_causal_stack_u8(lima_u8, dev, use_affine=True), 6))
        source_manifest.append(f"lima_native_u16:{lima_u8.shape}")

    print(
        f"[sar_mae] loaded {len(pools)} causal real-SAR pools from {len(iceye_paths)} disjoint ICEYE + SNL<=520 "
        f"+ Lima16 in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    model = SARMAEModel(base_ori_ch=args.base_ori_ch, use_dual_pool=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    t_train = time.perf_counter()
    losses: List[float] = []
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(args.steps_per_epoch):
            batch_np = _sample_mae_batch(pools, args.batch_size, args.tile, rng)
            clean_t = torch.from_numpy(batch_np).to(dev)
            masked_t, mask_t = apply_causal_sar_mask(clean_t, mask_ratio=args.mask_ratio, past_mask_ratio=0.15, block_size=8)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                pred = model(masked_t)
                loss = sar_mae_loss(pred.float(), clean_t, mask_t)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.detach().item())
        sched.step()
        mean_l = ep_loss / float(args.steps_per_epoch)
        losses.append(round(mean_l, 5))
        print(f"[sar_mae ep {ep:02d}/{args.epochs}] loss={mean_l:.5f} elapsed={time.perf_counter() - t_train:.1f}s", flush=True)

    out_pt = args.out_dir / "weights" / "sar_mae_encoder.pt"
    save_sar_mae_encoder(
        model,
        out_pt,
        metadata={
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            "batch_size": args.batch_size,
            "tile": args.tile,
            "mask_ratio": args.mask_ratio,
            "loss_history": losses,
            "final_loss": losses[-1],
            "sources": source_manifest,
            "seed": args.seed,
        },
    )
    print(f"[sar_mae] Saved pretrained C4 encoder to {out_pt} (final_loss={losses[-1]:.5f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
