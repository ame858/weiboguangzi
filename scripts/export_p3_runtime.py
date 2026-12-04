"""Standardized runtime export & numerical parity verifier for P3 ``rot_soft_tbd``.

Exports ``ExportableRotSoftTBDStep`` (pure-tensor single streaming step with zero
NumPy calls) to:
  1. TorchScript (``rot_soft_tbd_step.ts``) via ``torch.jit.trace`` (guaranteed
     zero extra dependencies, reload-verified).
  2. Optional ONNX (``rot_soft_tbd_step.onnx``) when the ``onnx`` package is
     installed in the Python environment.

Verifies multi-step numerical parity against eager ``RotSoftTBDCenterNet.forward_step``
with non-trivial affine ego-motion matrices and benchmarks streaming FP16/AMP latency
and throughput on ``384x384`` and ``720x660`` frames.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from videosar.gpu_ops import build_base_pixel_grid, resolve_torch_device
from videosar.soft_tbd import ExportableRotSoftTBDStep, load_soft_tbd_checkpoint


def _invert_affine_batch(forward_b23: np.ndarray) -> np.ndarray:
    b = forward_b23.shape[0]
    inv = np.empty((b, 2, 3), dtype=np.float32)
    for i in range(b):
        m3 = np.eye(3, dtype=np.float64)
        m3[:2, :] = forward_b23[i]
        inv[i] = np.linalg.inv(m3)[:2, :].astype(np.float32)
    return inv


def _benchmark_step(
    fn,
    inputs,
    device: torch.device,
    *,
    use_amp: bool,
    warmup: int = 10,
    iters: int = 40,
) -> Dict[str, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = fn(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = fn(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
    ms = 1000.0 * elapsed / float(iters)
    return {"ms_per_frame": round(ms, 3), "fps": round(1000.0 / max(ms, 1e-6), 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export P3 rot_soft_tbd streaming step to TorchScript / ONNX")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/p3_soft_tbd/weights/rot_soft_tbd.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/p3_soft_tbd/export"))
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=660)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    # Disable legacy TorchScript GPU fuser overhead on multi-branch pad/cat cost-volume graphs
    torch._C._jit_override_can_fuse_on_gpu(False)
    torch._C._jit_override_can_fuse_on_cpu(False)

    dev = resolve_torch_device(args.device)
    model, meta = load_soft_tbd_checkpoint(args.checkpoint, device=dev)
    model.eval()
    wrapper = ExportableRotSoftTBDStep(model).to(dev).eval()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gh, gw = args.height // 2, args.width // 2
    c_state = 4 * model.base_ori_ch
    torch.manual_seed(0)
    ex_stack = torch.rand(1, 7, args.height, args.width, device=dev, dtype=torch.float32)
    ex_state = torch.zeros(1, c_state, gh, gw, device=dev, dtype=torch.float32)
    ex_probs = torch.zeros(1, 2, gh, gw, device=dev, dtype=torch.float32)
    ex_inv_m = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], device=dev, dtype=torch.float32)

    # 1. TorchScript trace & save
    ts_path = out_dir / "rot_soft_tbd_step.ts"
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, (ex_stack, ex_state, ex_probs, ex_inv_m), strict=False)
        traced.save(str(ts_path))
    reloaded = torch.jit.load(str(ts_path), map_location=dev)
    reloaded.eval()

    # 2. Multi-step numerical parity (5 causal steps with rotation+shift ego-motion)
    s2_grid = build_base_pixel_grid(gh, gw, dev, dtype=torch.float32)
    eager_state = None
    eager_probs = None
    ts_state = torch.zeros(1, c_state, gh, gw, device=dev, dtype=torch.float32)
    ts_probs = torch.zeros(1, 2, gh, gw, device=dev, dtype=torch.float32)

    max_diff_pred = 0.0
    max_diff_prob = 0.0
    max_diff_state = 0.0
    max_diff_probs = 0.0
    with torch.inference_mode():
        for step in range(5):
            st_in = torch.rand(1, 7, args.height, args.width, device=dev, dtype=torch.float32)
            if step == 0:
                fwd_m = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float32)
            else:
                ang = np.deg2rad(0.15 * step)
                ca, sa = float(np.cos(ang)), float(np.sin(ang))
                fwd_m = np.array([[[ca, -sa, 0.4 * step], [sa, ca, -0.25 * step]]], dtype=np.float32)
            inv_m_t = torch.from_numpy(_invert_affine_batch(fwd_m)).to(device=dev, dtype=torch.float32)

            p_eager, eager_state, eager_probs = model.forward_step(
                st_in,
                prev_state=eager_state,
                prev_probs=eager_probs,
                step_matrices_b23=fwd_m if step > 0 else None,
                base_grid_hw3=s2_grid,
            )
            p_ts, ts_state, ts_probs = reloaded(st_in, ts_state, ts_probs, inv_m_t)

            max_diff_pred = max(max_diff_pred, float((p_eager - p_ts).abs().max().item()))
            max_diff_prob = max(
                max_diff_prob,
                float((p_eager[:, 0].sigmoid() - p_ts[:, 0].sigmoid()).abs().max().item()),
            )
            max_diff_state = max(max_diff_state, float((eager_state - ts_state).abs().max().item()))
            max_diff_probs = max(max_diff_probs, float((eager_probs - ts_probs).abs().max().item()))

    assert max_diff_pred < 5e-3, f"TorchScript parity failed: pred diff={max_diff_pred}"
    assert max_diff_prob < 1e-3, f"TorchScript parity failed: prob diff={max_diff_prob}"
    assert max_diff_state < 1e-3, f"TorchScript parity failed: state diff={max_diff_state}"
    assert max_diff_probs < 1e-3, f"TorchScript parity failed: probs diff={max_diff_probs}"

    # 3. Optional ONNX export (only if onnx package is installed)
    onnx_exported = False
    onnx_path = out_dir / "rot_soft_tbd_step.onnx"
    onnx_note = ""
    try:
        import onnx  # noqa: F401

        torch.onnx.export(
            wrapper,
            (ex_stack, ex_state, ex_probs, ex_inv_m),
            str(onnx_path),
            input_names=["stack", "prev_state", "prev_probs", "inv_affine"],
            output_names=["pred_map", "next_state", "next_probs"],
            opset_version=17,
            dynamic_axes={
                "stack": {0: "batch", 2: "height", 3: "width"},
                "prev_state": {0: "batch", 2: "gh", 3: "gw"},
                "prev_probs": {0: "batch", 2: "gh", 3: "gw"},
                "inv_affine": {0: "batch"},
            },
        )
        onnx_exported = True
        onnx_note = f"Exported to {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB)"
    except Exception as exc:
        onnx_exported = False
        onnx_note = f"Skipped ONNX export: {type(exc).__name__}: {exc}"

    # 4. Latency benchmarks at 384x384 and 720x660 (trace matched to each resolution)
    use_amp = dev.type == "cuda"
    bench: Dict[str, object] = {}
    for bh, bw in ((384, 384), (720, 660)):
        bgh, bgw = bh // 2, bw // 2
        b_stack = torch.rand(1, 7, bh, bw, device=dev, dtype=torch.float32)
        b_state = torch.zeros(1, c_state, bgh, bgw, device=dev, dtype=torch.float32)
        b_probs = torch.zeros(1, 2, bgh, bgw, device=dev, dtype=torch.float32)
        b_inv = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], device=dev, dtype=torch.float32)
        with torch.inference_mode():
            ts_mod = reloaded if (bh == args.height and bw == args.width) else torch.jit.trace(
                wrapper, (b_stack, b_state, b_probs, b_inv), strict=False
            )
        eager_b = _benchmark_step(wrapper, (b_stack, b_state, b_probs, b_inv), dev, use_amp=use_amp)
        ts_b = _benchmark_step(ts_mod, (b_stack, b_state, b_probs, b_inv), dev, use_amp=use_amp)
        bench[f"{bh}x{bw}"] = {"eager": eager_b, "torchscript": ts_b}

    report = {
        "checkpoint": str(args.checkpoint),
        "device": str(dev),
        "torchscript_path": str(ts_path),
        "torchscript_size_mb": round(ts_path.stat().st_size / 1e6, 3),
        "parity_5step": {
            "max_abs_diff_pred": round(max_diff_pred, 8),
            "max_abs_diff_prob": round(max_diff_prob, 8),
            "max_abs_diff_state": round(max_diff_state, 8),
            "max_abs_diff_probs": round(max_diff_probs, 8),
            "passed": True,
        },
        "onnx_exported": onnx_exported,
        "onnx_note": onnx_note,
        "benchmarks_amp": bench,
        "params": int(sum(p.numel() for p in model.parameters())),
        "meta_threshold": meta.get("threshold"),
    }
    report_path = out_dir / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
