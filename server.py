"""FastAPI workbench for the Video-SAR v2.0 benchmark & causal shadow detection project.

Serves only v2.0 endpoints:
- Benchmark runs under ``outputs/`` (``/api/v2/runs``, ``/api/v2/run``)
- Registered causal detectors (``videosar.detectors.list_detectors()``)
- MOT / PNG sequence inspection under ``data/`` and ``outputs/``

Legacy v1.0 CLI (``python -m videosar``) and ``runs/`` / ``deliverables/proposal``
content remain archived on disk and are no longer exposed on the website.

Run from repository root:
    .\\.venv\\Scripts\\python.exe server.py
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from scripts.detect_v2_sequence import load_v2_sequence_bundle
from videosar.detectors import list_detectors
from videosar_ui import commands as cmd
from videosar_ui import imaging as viz
from videosar_ui import scanning as scan
from videosar_ui import v2_contract as v2

WEB_DIR = Path(__file__).resolve().parent / "web"
V2_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
DETECTOR_LABELS = {
    "baseline": "因果中值差分基线",
    "multi_interval_baseline": "多步长帧差融合基线",
    "yolo11_p2_registered": "YOLO11s-P2 因果配准",
    "yolo11_p2_tracked": "YOLO11s-P2 + 运动确认",
    "yolo11_p2_tbd": "YOLO11s-P2 + 仿射 TBD",
    "unet_temporal_causal": "因果时序 U-Net (5通道)",
    "spd_unet_causal": "SPD-UNet 分割 (8通道配准)",
    "spd_unet_tbd": "SPD-UNet + 仿射 TBD",
    "radar_center_causal": "雷达中心热图因果融合",
    "radar_center_tbd": "雷达中心热图 + 仿射 TBD",
    "rot_center_causal": "C4 旋转等变时空网络 (单阶段)",
    "rot_center_tbd": "C4 旋转等变 + 仿射 TBD",
    "rot_center_p2_causal": "SAR-MAE 多源微调 C4 网络",
    "rot_center_p2_tbd": "SAR-MAE 多源微调 + 仿射 TBD",
    "rot_soft_tbd": "端到端 Soft-TBD + 在线物理耦合",
    "rot_soft_tbd_tracked": "端到端 Soft-TBD + 长程仿射 TBD",
    "rot_hr_causal": "全分辨率 stride=1 C4 等变网络",
    "rot_hr_tbd": "全分辨率 stride=1 C4 + 仿射 TBD",
}


def _v2_outputs_root() -> Path:
    """Outputs root for v2 runs; env override keeps tests / deployments isolated."""
    override = os.environ.get("VIDEOSAR_OUTPUTS_ROOT")
    return _opt_path(override) if override else (scan.REPO_ROOT / "outputs")


app = FastAPI(title="Ka Video SAR Workbench", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# ---------------------------------------------------------------------------
# Lightweight mtime-aware LRU caches
# ---------------------------------------------------------------------------
class _MtimeLRU:
    def __init__(self, maxsize: int = 12):
        self._maxsize = maxsize
        self._store: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any, loader):
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                return self._store[key]
        value = loader()
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)
        return value


_SEQ_CACHE = _MtimeLRU(maxsize=8)
_PRED_CACHE = _MtimeLRU(maxsize=16)
_TRACK_CACHE = _MtimeLRU(maxsize=16)
_STRIP_CACHE = _MtimeLRU(maxsize=8)


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return -1.0


def _opt_path(text: str | None) -> Path | None:
    if not text or not str(text).strip():
        return None
    return Path(str(text).strip()).expanduser()


def _load_any_sequence(seq_dir: Path) -> dict[str, Any] | None:
    """Load either a v2.0 MOT PNG sequence or a frames.npy sequence."""
    if (seq_dir / "frames.npy").is_file():
        return scan.load_sequence(seq_dir)
    if (seq_dir / "img1").is_dir() or (seq_dir / "frames").is_dir():
        try:
            frames, masks, _gts = load_v2_sequence_bundle(seq_dir, max_frames=120)
        except (OSError, ValueError, FileNotFoundError):
            return None
        meta = scan.read_json_safe(seq_dir / "meta.json") or scan.read_json_safe(seq_dir / "metadata.json") or {}
        return {"root": seq_dir, "frames": frames, "masks": masks, "metadata": meta}
    return None


def _cached_sequence(seq_dir: Path):
    img_dir = seq_dir / "img1" if (seq_dir / "img1").is_dir() else (seq_dir / "frames")
    key = (
        str(seq_dir.resolve()),
        _mtime(seq_dir / "frames.npy"),
        _mtime(seq_dir / "masks.npy"),
        _mtime(img_dir) if img_dir.is_dir() else -1.0,
    )
    return _SEQ_CACHE.get(key, lambda: _load_any_sequence(seq_dir))


def _cached_predictions(pred_dir: Path | None, shape: tuple[int, ...]):
    if pred_dir is None:
        return None
    key = (str(pred_dir.resolve()), _mtime(pred_dir / "predictions.npy"), tuple(shape))
    return _PRED_CACHE.get(key, lambda: scan.load_predictions(pred_dir, shape))


def _cached_tracks(track_dir: Path | None):
    if track_dir is None:
        return scan.load_tracks(None)
    key = (str(track_dir.resolve()), _mtime(track_dir / "tracks.csv"), _mtime(track_dir / "tracks.json"))
    return _TRACK_CACHE.get(key, lambda: scan.load_tracks(track_dir))


def _clean(obj: Any) -> Any:
    """Make numpy / Path / non-finite floats JSON-safe."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def _encode_png(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _media_url(path: Any, download: bool = False, name: str | None = None) -> str:
    url = "/api/media?path=" + quote(str(path), safe="")
    if download:
        url += "&download=1&name=" + quote(str(name or Path(str(path)).name), safe="")
    return url


def _pred_shape_ok(folder: Path, shape: tuple[int, ...]) -> bool:
    try:
        stack = np.load(Path(folder) / "predictions.npy", mmap_mode="r")
    except (OSError, ValueError):
        return False
    return tuple(stack.shape) == tuple(shape)


def _same_path(left_text: str, right_path: Path) -> bool:
    if not left_text:
        return False
    try:
        return os.path.normcase(os.path.abspath(str(left_text))) == os.path.normcase(os.path.abspath(str(right_path)))
    except (OSError, ValueError):
        return False


def _v2_sequence_rank(path: Path) -> tuple[int, str]:
    rel = str(path).replace("\\", "/").lower()
    if "simulated_mot" in rel:
        return (0, rel)
    if rel.endswith("/snl_v2_aligned") or "/snl_v2_aligned/" in rel:
        return (1, rel)
    is_240 = "proposal_v2_snl240" in rel
    base = 5 if is_240 else 0
    if "/id_test_" in rel:
        return (2 + base, rel)
    if "/ood_" in rel:
        return (3 + base, rel)
    if "/id_val_" in rel:
        return (4 + base, rel)
    if "/id_train_" in rel:
        return (5 + base, rel)
    return (11, rel)


def _format_sequence_meta(path: Path) -> tuple[str, str]:
    """Build a concise human-readable title + subtitle for one sequence directory."""
    try:
        rel = path.relative_to(scan.REPO_ROOT).as_posix()
    except ValueError:
        rel = str(path).replace("\\", "/")

    frame_count = 0
    for sub in ("img1", "frames"):
        d = path / sub
        if d.is_dir():
            frame_count = sum(1 for _ in d.glob("*.png"))
            if frame_count:
                break
    if not frame_count and (path / "frames.npy").is_file():
        try:
            frame_count = int(np.load(path / "frames.npy", mmap_mode="r").shape[0])
        except (OSError, ValueError):
            frame_count = 0

    has_gt = (path / "gt" / "gt.txt").is_file() or (path / "gt.txt").is_file()
    has_mask = (path / "masks").is_dir() or (path / "masks.npy").is_file()
    tags = []
    if frame_count:
        tags.append(f"{frame_count}帧")
    if has_gt:
        tags.append("含GT框")
    if has_mask:
        tags.append("含掩膜")
    tail = " · ".join(tags)

    name = path.name
    low = rel.lower()
    if name == "snl_v2_aligned":
        title = f"SNL 实测全集 ({frame_count or 899}帧)"
    elif "proposal_v2_snl520" in low or "proposal_v2_snl240" in low:
        ds = "SNL520" if "proposal_v2_snl520" in low else "SNL240"
        if name.startswith("id_test_"):
            kind = "仿真测试"
        elif name.startswith("id_val_"):
            kind = "仿真验证"
        elif name.startswith("id_train_"):
            kind = "仿真训练"
        elif name.startswith("ood_mwp_"):
            kind = "分布外·MWP"
        elif name.startswith("ood_speed_"):
            kind = "分布外·速度"
        elif name.startswith("ood_background_"):
            kind = "分布外·背景"
        else:
            kind = "仿真序列"
        title = f"{ds} {kind} · {name}" + (f" ({frame_count}帧)" if frame_count else "")
    elif "simulated_mot" in low:
        title = f"仿真 MOT 序列 · {path.parent.name}" + (f" ({frame_count}帧)" if frame_count else "")
    else:
        title = f"{name}" + (f" ({frame_count}帧)" if frame_count else "")

    sub_text = f"{rel}" + (f" · {tail}" if tail else "")
    return title, sub_text


def _discover_v2_sequences(outputs_root: Path, data_root: Path | None = None, limit: int = 200) -> list[dict[str, str]]:
    """Discover sequences under ``outputs/`` and ``data/`` (never ``runs/``)."""
    roots = [outputs_root]
    droot = data_root if data_root is not None else (scan.REPO_ROOT / "data")
    if droot.is_dir():
        roots.append(droot)

    found: list[Path] = []
    seen: set[str] = set()
    for base in roots:
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in {"__pycache__", "masks", "gt", "weights"}]
            p = Path(dirpath)
            # img1/ or frames/ holding PNGs, or explicit frames.npy in v2 roots
            has_img1 = "img1" in dirnames and any((p / "img1").glob("*.png"))
            has_frames_dir = "frames" in dirnames and any((p / "frames").glob("*.png"))
            has_npy = "frames.npy" in filenames
            if not (has_img1 or has_frames_dir or has_npy):
                continue
            key = str(p.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            found.append(p)

    found.sort(key=_v2_sequence_rank)
    items: list[dict[str, str]] = []
    for p in found[:limit]:
        title, sub_text = _format_sequence_meta(p)
        items.append({"path": str(p), "label": title, "sub": sub_text})
    return items


def _build_views(sequence, predictions, track_rows, index: int, settings: dict[str, Any]):
    frames = sequence["frames"]
    truth = sequence["masks"]
    prediction = None if predictions is None else predictions[index]
    base = viz.enhance(
        frames[index],
        settings.get("mode", "percentile"),
        settings.get("cmap", "gray"),
        bool(settings.get("denoise", False)),
    )

    view1 = base.copy()
    if settings.get("show_truth", True) and truth is not None:
        view1 = viz.overlay_mask(view1, truth[index], viz.TRUTH_COLOR)
    if settings.get("show_pred", True) and prediction is not None:
        view1 = viz.overlay_mask(view1, prediction, viz.PREDICTION_COLOR)

    view2 = viz.temporal_difference(frames, index, settings.get("diff_ref", "median"))

    view3 = base.copy()
    if prediction is not None:
        view3 = viz.overlay_mask(view3, prediction, viz.PREDICTION_COLOR)
    view3 = viz.draw_tracks(view3, track_rows, index)

    center = viz.centroid(prediction)
    if center is None and truth is not None:
        center = viz.centroid(truth[index])
    view4, _roi = viz.roi_zoom(view1, center, factor=4)
    return [view1, view2, view3, view4], center


# ---------------------------------------------------------------------------
# Background command runner with SSE streaming
# ---------------------------------------------------------------------------
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_MAX_JOBS = 40


def _start_job(commands: list[list[str]], result_builder) -> str:
    job_id = uuid.uuid4().hex[:12]
    state: dict[str, Any] = {"logs": [], "done": False, "ok": False, "result": None}
    with _JOBS_LOCK:
        if len(_JOBS) > _MAX_JOBS:
            for stale in [k for k, v in _JOBS.items() if v["done"]][: len(_JOBS) - _MAX_JOBS]:
                _JOBS.pop(stale, None)
        _JOBS[job_id] = state

    def worker():
        def emit(line: Any):
            state["logs"].append(str(line))

        ok = cmd.run_commands(commands, scan.REPO_ROOT, emit)
        state["ok"] = ok
        if ok:
            try:
                state["result"] = _clean(result_builder())
            except Exception as exc:  # pragma: no cover - defensive
                state["logs"].append(f"[后处理异常] {exc}")
                state["ok"] = False
        state["done"] = True

    threading.Thread(target=worker, daemon=True).start()
    return job_id


def _start_grouped_job(groups: list[tuple[str, list[list[str]]]], result_builder) -> str:
    job_id = uuid.uuid4().hex[:12]
    state: dict[str, Any] = {"logs": [], "done": False, "ok": False, "result": None}
    with _JOBS_LOCK:
        if len(_JOBS) > _MAX_JOBS:
            for stale in [k for k, v in _JOBS.items() if v["done"]][: len(_JOBS) - _MAX_JOBS]:
                _JOBS.pop(stale, None)
        _JOBS[job_id] = state

    def worker():
        def emit(line: Any):
            state["logs"].append(str(line))

        outcomes: dict[str, bool] = {}
        for name, commands in groups:
            emit(f"=== {name} ===")
            outcomes[name] = cmd.run_commands(commands, scan.REPO_ROOT, emit)
            if not outcomes[name]:
                emit(f"[{name}] 失败，继续其余检测器")
        state["ok"] = any(outcomes.values())
        if state["ok"]:
            try:
                state["result"] = _clean(result_builder(outcomes))
            except Exception as exc:  # pragma: no cover - defensive
                state["logs"].append(f"[后处理异常] {exc}")
                state["ok"] = False
        state["done"] = True

    threading.Thread(target=worker, daemon=True).start()
    return job_id


# ---------------------------------------------------------------------------
# Request schemas (v2.0 only)
# ---------------------------------------------------------------------------
class DisplaySettings(BaseModel):
    mode: str = "percentile"
    cmap: str = "gray"
    denoise: bool = False
    diff_ref: str = "median"
    show_truth: bool = True
    show_pred: bool = True


class BrowserMetaRequest(BaseModel):
    sequence_dir: str
    detect_dir: str | None = None
    track_dir: str | None = None
    evaluate_dir: str | None = None


class FrameRequest(BrowserMetaRequest):
    index: int = 0
    settings: DisplaySettings = DisplaySettings()


class BatchFrameRequest(FrameRequest):
    indices: list[int] = []


class StripRequest(BaseModel):
    sequence_dir: str
    detect_dir: str | None = None
    settings: DisplaySettings = DisplaySettings()
    width: int = 96


class ExportRequest(BrowserMetaRequest):
    format: str = "gif"  # gif | mp4
    settings: DisplaySettings = DisplaySettings()


class CompareSide(BaseModel):
    detect_dir: str
    evaluate_dir: str | None = None
    label: str | None = None


class CompareFrameRequest(BaseModel):
    sequence_dir: str
    left_dir: str | None = None
    right_dir: str | None = None
    sides: list[CompareSide] | None = None
    index: int = 0
    settings: DisplaySettings = DisplaySettings()


class ProbeRequest(BaseModel):
    sequence_dir: str
    detect_dir: str | None = None
    index: int = 0
    x: int = 0
    y: int = 0
    diff_ref: str = "median"


class V2RunRequest(BaseModel):
    mode: str = "smoke"
    mwp_enabled: bool = False
    maps_enabled: bool = False
    backend: str = "real_bg_injection"
    data_root: str | None = None
    run_name: str | None = None
    detector: str = "baseline"


class V2DetectRequest(BaseModel):
    sequence_dir: str
    detectors: list[str] = ["baseline"]
    match_iou: float = 0.5
    max_frames: int = 120


# ---------------------------------------------------------------------------
# Routes (pure v2.0)
# ---------------------------------------------------------------------------
@app.get("/")
def root_page():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/bootstrap")
def api_bootstrap():
    outputs = _v2_outputs_root()
    detectors = list_detectors()
    data_roots = [
        str((scan.REPO_ROOT / rel).resolve())
        for rel in ("data/snl_v2_aligned", "data/proposal_v2_snl520")
        if (scan.REPO_ROOT / rel).is_dir()
    ]
    return JSONResponse(_clean({
        "version": "2.0.0",
        "repo_root": str(scan.REPO_ROOT),
        "outputs_root": str(outputs),
        "v2_modes": list(v2.V2_MODES),
        "detectors": detectors,
        "detector_labels": {d: DETECTOR_LABELS.get(d, d) for d in detectors},
        "default_data_roots": data_roots,
        "modes": list(viz.MODES),
        "mode_labels": viz.MODE_LABELS,
        "cmaps": list(viz.CMAPS),
    }))


@app.get("/api/v2/sequences")
def api_v2_sequences():
    outputs = _v2_outputs_root()
    return JSONResponse(_clean({
        "sequences": _discover_v2_sequences(outputs),
    }))


@app.get("/api/v2/sequence_results")
def api_v2_sequence_results(sequence_dir: str = Query(...)):
    seq_path = _opt_path(sequence_dir)
    if seq_path is None or not seq_path.is_dir():
        raise HTTPException(status_code=400, detail="序列目录无效")
    seq = _cached_sequence(seq_path)
    if seq is None:
        raise HTTPException(status_code=400, detail="无法加载该序列")

    shape = tuple(seq["frames"].shape)
    detect_root = _v2_outputs_root() / "ui_detect"
    by_detector: dict[str, dict[str, Any]] = {}
    if detect_root.is_dir():
        candidates = sorted(
            [p for p in detect_root.glob("*/*/detect") if p.is_dir()],
            key=lambda p: -_mtime(p / "predictions.npy"),
        )
        for detect_dir in candidates:
            receipt = scan.read_json_safe(detect_dir / "source.json") or {}
            if not _same_path(receipt.get("sequence", ""), seq_path):
                continue
            if not _pred_shape_ok(detect_dir, shape):
                continue
            det_name = str(receipt.get("detector") or detect_dir.parent.name)
            if det_name in by_detector:
                continue
            parent = detect_dir.parent
            by_detector[det_name] = {
                "method": det_name,
                "label": DETECTOR_LABELS.get(det_name, det_name),
                "detect": str(detect_dir),
                "track": str(parent / "track") if (parent / "track").is_dir() else None,
                "evaluate": str(parent / "evaluate") if (parent / "evaluate").is_dir() else None,
            }
    return JSONResponse(_clean({"results": list(by_detector.values())}))


@app.post("/api/v2/detect")
def api_v2_detect(req: V2DetectRequest):
    seq_path = _opt_path(req.sequence_dir)
    if seq_path is None or not seq_path.is_dir():
        raise HTTPException(status_code=400, detail="序列目录无效")
    available = set(list_detectors())
    detectors = [d for d in req.detectors if d in available]
    if not detectors:
        raise HTTPException(status_code=400, detail="请选择至少一个有效的检测器")

    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    out_root = _v2_outputs_root() / "ui_detect" / stamp
    script = scan.REPO_ROOT / "scripts" / "detect_v2_sequence.py"
    groups = [
        (
            det,
            [[
                sys.executable, str(script),
                "--sequence-dir", str(seq_path),
                "--detector", det,
                "--output-dir", str(out_root / det),
                "--match-iou", f"{float(req.match_iou):g}",
                "--max-frames", str(int(req.max_frames)),
            ]],
        )
        for det in detectors
    ]

    def collect(outcomes: dict[str, bool]):
        results = []
        for det in detectors:
            folder = out_root / det
            results.append({
                "method": det,
                "label": DETECTOR_LABELS.get(det, det),
                "ok": bool(outcomes.get(det)),
                "detect": folder / "detect",
                "track": folder / "track",
                "evaluate": folder / "evaluate",
            })
        return {"sequence": seq_path, "results": results}

    job_id = _start_grouped_job(groups, collect)
    return JSONResponse({"job_id": job_id, "detectors": detectors})


@app.post("/api/browser/meta")
def api_browser_meta(req: BrowserMetaRequest):
    seq_path = _opt_path(req.sequence_dir)
    if seq_path is None or not seq_path.is_dir():
        raise HTTPException(status_code=400, detail=f"目录不存在：{req.sequence_dir}")
    seq = _cached_sequence(seq_path)
    if seq is None:
        raise HTTPException(status_code=400, detail=f"无法加载序列：{seq_path}")

    frames = seq["frames"]
    count = int(len(frames))
    detect_path = _opt_path(req.detect_dir)
    track_path = _opt_path(req.track_dir)
    eval_path = _opt_path(req.evaluate_dir)

    tracks = _cached_tracks(track_path)
    metrics = scan.load_metrics(eval_path)
    predictions = _cached_predictions(detect_path, frames.shape)

    return JSONResponse(_clean({
        "count": count,
        "shape": list(frames.shape),
        "has_truth": seq["masks"] is not None,
        "has_predictions": predictions is not None,
        "metadata": seq["metadata"],
        "match_iou": scan.format_metric(metrics["match_iou"]) if metrics and metrics.get("match_iou") is not None else None,
        "track_rows": tracks["rows"],
    }))


def _frame_payload(req: FrameRequest) -> dict[str, Any]:
    seq_path = _opt_path(req.sequence_dir)
    if seq_path is None:
        raise HTTPException(status_code=400, detail="缺少序列目录")
    seq = _cached_sequence(seq_path)
    if seq is None:
        raise HTTPException(status_code=400, detail=f"无法加载序列：{seq_path}")

    frames = seq["frames"]
    count = int(len(frames))
    idx = max(0, min(count - 1, int(req.index)))
    predictions = _cached_predictions(_opt_path(req.detect_dir), frames.shape)
    tracks = _cached_tracks(_opt_path(req.track_dir))

    views, center = _build_views(seq, predictions, tracks["rows"], idx, req.settings.model_dump())
    return {
        "index": idx,
        "count": count,
        "center": list(center) if center else None,
        "panels": [_encode_png(v) for v in views],
    }


@app.post("/api/browser/frame")
def api_browser_frame(req: FrameRequest):
    return JSONResponse(_clean(_frame_payload(req)))


@app.post("/api/browser/frames")
def api_browser_frames(req: BatchFrameRequest):
    if not req.indices:
        return JSONResponse({"frames": []})
    payloads = []
    for index in req.indices[:24]:
        single = req.model_copy(update={"index": index})
        payloads.append(_frame_payload(single))
    return JSONResponse(_clean({"frames": payloads}))


def _frame_status(pred, truth) -> str:
    if truth is None:
        return "unknown"
    has_truth = bool(np.any(truth))
    n_pred = int(np.count_nonzero(pred)) if pred is not None else 0
    if has_truth and n_pred == 0:
        return "missed"
    if not has_truth:
        return "fp_high" if n_pred > 0 else "ok"
    overlap = int(np.count_nonzero(pred & truth)) if pred is not None else 0
    if overlap == 0:
        return "missed"
    n_truth = int(np.count_nonzero(truth))
    if n_pred > max(4, 3 * n_truth):
        return "fp_high"
    return "ok"


def _strip_payload(req: StripRequest) -> dict[str, Any]:
    seq_path = _opt_path(req.sequence_dir)
    if seq_path is None:
        raise HTTPException(status_code=400, detail="缺少序列目录")
    seq = _cached_sequence(seq_path)
    if seq is None:
        raise HTTPException(status_code=400, detail="无法加载序列")
    frames = seq["frames"]
    detect_path = _opt_path(req.detect_dir)
    predictions = _cached_predictions(detect_path, frames.shape)
    settings = req.settings.model_dump()

    width = max(48, min(240, int(req.width)))
    scale = width / float(frames.shape[2])
    height = max(1, int(round(frames.shape[1] * scale)))
    thumbs = []
    statuses = []
    for index in range(len(frames)):
        pred_i = predictions[index] if predictions is not None else None
        truth_i = seq["masks"][index] if seq["masks"] is not None else None
        view = viz.enhance(frames[index], settings["mode"], settings["cmap"], settings["denoise"])
        if pred_i is not None and settings["show_pred"]:
            view = viz.overlay_mask(view, pred_i, viz.PREDICTION_COLOR)
        if truth_i is not None and settings["show_truth"]:
            view = viz.overlay_mask(view, truth_i, viz.TRUTH_COLOR)
        image = Image.fromarray(np.asarray(view, dtype=np.uint8)).resize(
            (width, height), Image.Resampling.NEAREST)
        thumbs.append(_encode_png(np.asarray(image)))
        statuses.append(_frame_status(pred_i, truth_i))
    return {
        "count": len(thumbs), "width": width, "height": height,
        "thumbs": thumbs, "frame_status": statuses,
    }


@app.post("/api/browser/strip")
def api_browser_strip(req: StripRequest):
    seq_path = _opt_path(req.sequence_dir)
    detect_path = _opt_path(req.detect_dir)
    key = (
        str(seq_path.resolve()) if seq_path else "",
        _mtime(seq_path / "frames.npy") if seq_path else 0.0,
        str(detect_path.resolve()) if detect_path else "",
        _mtime(detect_path / "predictions.npy") if detect_path else 0.0,
        tuple(sorted(req.settings.model_dump().items())),
        int(req.width),
    )
    return JSONResponse(_clean(_STRIP_CACHE.get(key, lambda: _strip_payload(req))))


@app.post("/api/browser/export")
def api_browser_export(req: ExportRequest):
    seq_path = _opt_path(req.sequence_dir)
    if seq_path is None:
        raise HTTPException(status_code=400, detail="缺少序列目录")
    seq = _cached_sequence(seq_path)
    if seq is None:
        raise HTTPException(status_code=400, detail="无法加载序列")

    frames = seq["frames"]
    predictions = _cached_predictions(_opt_path(req.detect_dir), frames.shape)
    tracks = _cached_tracks(_opt_path(req.track_dir))
    settings = req.settings.model_dump()

    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    output = _v2_outputs_root() / "ui_export" / stamp
    panels = [
        viz.compose_quad(_build_views(seq, predictions, tracks["rows"], i, settings)[0])
        for i in range(len(frames))
    ]
    if req.format == "mp4":
        try:
            saved = viz.save_mp4(panels, output / "quad.mp4", fps=8)
        except (ImportError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=500, detail=f"MP4 导出失败：{exc}（请安装 imageio-ffmpeg）")
        filename = "sar_quad.mp4"
    else:
        saved = viz.save_gif(panels, output / "quad.gif", duration_ms=125)
        filename = "sar_quad.gif"

    return JSONResponse(_clean({
        "path": str(saved),
        "filename": filename,
        "download_url": _media_url(saved, download=True, name=filename),
    }))


def _side_summary(evaluate_dir: Path | None) -> dict[str, Any] | None:
    metrics = scan.load_metrics(evaluate_dir)
    if not metrics:
        return None
    detection = metrics.get("detection") or {}
    tracking = metrics.get("tracking") or {}
    return {
        "precision": detection.get("precision"),
        "recall": detection.get("recall"),
        "target_f1": detection.get("target_f1"),
        "ap": detection.get("ap"),
        "iou": detection.get("iou"),
        "ber": detection.get("ber"),
        "fp_per_frame": detection.get("false_positive_per_frame"),
        "matched": detection.get("matched"),
        "missed": detection.get("missed"),
        "false_positive": detection.get("false_positive"),
        "mota": tracking.get("mota"),
        "idf1": tracking.get("idf1"),
        "hota": tracking.get("hota"),
        "id_switches": tracking.get("id_switches"),
        "continuity": tracking.get("continuity"),
        "location_rmse_px": tracking.get("location_rmse_px"),
        "velocity_error_mps": tracking.get("velocity_error_mps"),
        "match_iou": metrics.get("match_iou"),
    }


@app.post("/api/compare/frame")
def api_compare_frame(req: CompareFrameRequest):
    seq_path = _opt_path(req.sequence_dir)
    if seq_path is None:
        raise HTTPException(status_code=400, detail="缺少序列目录")
    seq = _cached_sequence(seq_path)
    if seq is None:
        raise HTTPException(status_code=400, detail="无法加载序列")

    if req.sides:
        targets = [(side.detect_dir, side.evaluate_dir, side.label) for side in req.sides]
    else:
        targets = [(req.left_dir, None, None), (req.right_dir, None, None)]
    targets = [item for item in targets if item[0]]
    if not targets:
        raise HTTPException(status_code=400, detail="未提供检测结果目录")

    frames = seq["frames"]
    count = int(len(frames))
    idx = max(0, min(count - 1, int(req.index)))
    truth = seq["masks"]
    s = req.settings.model_dump()
    base = viz.enhance(frames[idx], s["mode"], s["cmap"], s["denoise"])

    out_sides = []
    for detect_dir, evaluate_dir, label in targets:
        pred = _cached_predictions(_opt_path(detect_dir), frames.shape)
        view = base.copy()
        if pred is not None and s["show_pred"]:
            view = viz.overlay_mask(view, pred[idx], viz.PREDICTION_COLOR)
        if truth is not None and s["show_truth"]:
            view = viz.overlay_mask(view, truth[idx], viz.TRUTH_COLOR)
        components = viz.count_components(pred[idx]) if pred is not None else None
        overlap = int(np.count_nonzero(pred[idx] & truth[idx])) if pred is not None and truth is not None else None
        out_sides.append({
            "label": label or Path(detect_dir).name,
            "path": detect_dir,
            "image": _encode_png(view),
            "components": scan.format_metric(components),
            "overlap": scan.format_metric(overlap),
            "summary": _side_summary(_opt_path(evaluate_dir)),
        })

    return JSONResponse(_clean({"index": idx, "count": count, "sides": out_sides}))


@app.post("/api/browser/probe")
def api_browser_probe(req: ProbeRequest):
    """Read-only pixel probe returning raw SAR intensity and temporal difference at (x, y)."""
    seq_path = _opt_path(req.sequence_dir)
    if seq_path is None:
        raise HTTPException(status_code=400, detail="缺少序列目录")
    seq = _cached_sequence(seq_path)
    if seq is None:
        raise HTTPException(status_code=400, detail=f"无法加载序列：{seq_path}")

    frames = seq["frames"]
    count, height, width = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    idx = max(0, min(count - 1, int(req.index)))
    x = max(0, min(width - 1, int(req.x)))
    y = max(0, min(height - 1, int(req.y)))

    raw = float(frames[idx, y, x])
    diff = None
    if idx > 0:
        if req.diff_ref == "previous":
            ref = float(frames[idx - 1, y, x])
        else:
            start = max(0, idx - 4)
            ref = float(np.median(frames[start:idx, y, x]))
        diff = raw - ref

    truth_arr = seq["masks"]
    truth = bool(truth_arr[idx, y, x]) if truth_arr is not None else None
    predictions = _cached_predictions(_opt_path(req.detect_dir), frames.shape)
    pred = bool(predictions[idx, y, x]) if predictions is not None else None

    return JSONResponse(_clean({
        "index": idx,
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "raw": raw,
        "diff": diff,
        "truth": truth,
        "pred": pred,
    }))


_DIALOG_LOCK = threading.Lock()
_DIALOG_SCRIPT = """
import os, tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
title = os.environ.get("DIALOG_TITLE", "Select")
initial = os.environ.get("DIALOG_INITIAL", "") or None
picked = filedialog.askdirectory(title=title, initialdir=initial, mustexist=True)
print(picked or "")
root.destroy()
"""


@app.post("/api/dialog/{kind}")
def api_dialog(kind: str):
    if kind not in ("folder",):
        raise HTTPException(status_code=404, detail="未知的选择类型")
    if not _DIALOG_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="已有一个选择窗口在打开")
    try:
        env = dict(os.environ)
        env["DIALOG_TITLE"] = "选择序列或数据目录"
        data_dir = scan.REPO_ROOT / "data"
        env["DIALOG_INITIAL"] = str(data_dir if data_dir.is_dir() else scan.REPO_ROOT)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _DIALOG_SCRIPT],
                capture_output=True, text=True, timeout=600, env=env, creationflags=flags,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise HTTPException(status_code=500, detail=f"无法打开系统对话框：{exc}")
        lines = [line for line in (proc.stdout or "").splitlines() if line.strip()]
        return JSONResponse({"path": lines[-1].strip() if lines else None})
    finally:
        _DIALOG_LOCK.release()


# ---------------------------------------------------------------------------
# Video-SAR v2.0 benchmark contract (runs live under outputs/)
# ---------------------------------------------------------------------------
@app.get("/api/v2/runs")
def api_v2_runs():
    outputs = _v2_outputs_root()
    return JSONResponse(_clean({
        "outputs_root": str(outputs),
        "runs": v2.list_v2_runs(outputs),
    }))


def _infer_split_detector(split_name: str, condition_tag: str | None, fallback: str) -> str:
    text = f"{split_name} {condition_tag or ''}".lower()
    if "rot_hr_tbd" in text:
        return "rot_hr_tbd"
    if "rot_hr_causal" in text:
        return "rot_hr_causal"
    if "rot_soft_tbd_tracked" in text:
        return "rot_soft_tbd_tracked"
    if "rot_soft_tbd" in text or "soft_tbd" in text:
        return "rot_soft_tbd"
    if "rot_center_p2_tbd" in text or "rot_p2_tbd" in text:
        return "rot_center_p2_tbd"
    if "rot_center_p2_causal" in text or "rot_p2_causal" in text:
        return "rot_center_p2_causal"
    if "rot_center_tbd" in text:
        return "rot_center_tbd"
    if "rot_center_causal" in text:
        return "rot_center_causal"
    if "radar_center_tbd" in text:
        return "radar_center_tbd"
    if "spd_unet_tbd" in text:
        return "spd_unet_tbd"
    if "spd_unet" in text or "_spd" in text:
        return "spd_unet_causal"
    if "unet" in text:
        return "unet_temporal_causal"
    if "center" in text:
        return "radar_center_causal"
    if "yolo11_p2_tbd" in text:
        return "yolo11_p2_tbd"
    if "yolo11_p2_tracked" in text:
        return "yolo11_p2_tracked"
    if "yolo" in text or "snl_train" in text or "synth_only" in text or "snl_plus_aug" in text:
        return "yolo11_p2_registered"
    if "multi_interval" in text:
        return "multi_interval_baseline"
    if "baseline" in text:
        return "baseline"
    return fallback


def _cached_detectors_for_seq(seq_path: Path, outputs_root: Path) -> list[str]:
    detect_root = outputs_root / "ui_detect"
    if not detect_root.is_dir():
        return []
    found: set[str] = set()
    for detect_dir in detect_root.glob("*/*/detect"):
        if not (detect_dir / "predictions.npy").is_file():
            continue
        receipt = scan.read_json_safe(detect_dir / "source.json") or {}
        if _same_path(receipt.get("sequence", ""), seq_path):
            det = str(receipt.get("detector") or detect_dir.parent.name)
            found.add(det)
    return sorted(found)


def _resolve_run_visual_links(run_dir: Path, data: dict[str, Any], outputs_root: Path) -> dict[str, dict[str, Any]]:
    """Map benchmark summary splits to inspectable local MOT/PNG sequences."""
    links: dict[str, dict[str, Any]] = {}
    config = data.get("config") or {}
    cfg_detector = str(config.get("detector") or "baseline")
    sim_mot = run_dir / "simulated_mot"
    has_sim_mot = sim_mot.is_dir() and ((sim_mot / "img1").is_dir() or (sim_mot / "frames").is_dir())
    snl_dir = scan.REPO_ROOT / "data" / "snl_v2_aligned"
    has_snl = snl_dir.is_dir() and (snl_dir / "frames").is_dir()
    prop_test = scan.REPO_ROOT / "data" / "proposal_v2_snl520" / "sequences" / "id_test_000"
    has_prop = prop_test.is_dir() and ((prop_test / "img1").is_dir() or (prop_test / "frames").is_dir())
    cache_by_seq: dict[str, list[str]] = {}

    def _cached(p: Path) -> list[str]:
        key = str(p)
        if key not in cache_by_seq:
            cache_by_seq[key] = _cached_detectors_for_seq(p, outputs_root)
        return cache_by_seq[key]

    for row in data.get("summary") or []:
        split = str(row.get("split_name") or "")
        domain = str(row.get("domain") or "")
        if not split:
            continue
        det = _infer_split_detector(split, row.get("condition_tag"), cfg_detector)
        target: Path | None = None
        note = ""
        if domain == "synthetic" and has_sim_mot:
            target = sim_mot
            note = "本次仿真导出的 MOT 序列"
        elif domain == "real" and "snl" in split.lower() and has_snl:
            target = snl_dir
            note = "SNL 实测盲测尾段序列"
        elif domain == "synthetic" and "proposal_v2" in split.lower() and has_prop:
            target = prop_test
            note = "SNL520 仿真测试代表序列 (id_test_000)"
        if target is None:
            continue
        cached = _cached(target)
        links[split] = {
            "sequence_dir": str(target),
            "detector": det,
            "detector_label": DETECTOR_LABELS.get(det, det),
            "cached_detectors": cached,
            "has_cached_result": det in cached,
            "note": note,
        }
    return links


@app.get("/api/v2/runs/{run_id:path}")
def api_v2_run_detail(run_id: str):
    outputs = _v2_outputs_root()
    run_dir = v2.resolve_run_dir(outputs, run_id)
    if run_dir is None:
        raise HTTPException(status_code=404, detail=f"运行结果不存在或 run_id 非法：{run_id}")
    data = v2.load_v2_run(run_dir)
    data["run_id"] = run_id.replace("\\", "/")
    data["visual_links"] = _resolve_run_visual_links(run_dir, data, outputs)
    return JSONResponse(_clean(data))


@app.post("/api/v2/run")
def api_v2_run(req: V2RunRequest):
    if req.mode not in v2.V2_MODES:
        raise HTTPException(status_code=400, detail=f"未知的运行模式：{req.mode}")
    available = set(list_detectors())
    if req.detector not in available:
        raise HTTPException(status_code=400, detail=f"未知的因果检测器：{req.detector}")
    if req.backend not in ("real_bg_injection", "coherent_pulse", "maps_coherent"):
        raise HTTPException(status_code=400, detail=f"未知的仿真后端：{req.backend}")
    data_root = _opt_path(req.data_root)
    if req.mode.startswith("eval-"):
        if data_root is None or not data_root.is_dir():
            raise HTTPException(status_code=400, detail="评测模式需要提供存在的数据目录")
    if req.run_name:
        name = req.run_name.strip()
        if not V2_RUN_NAME_RE.match(name):
            raise HTTPException(status_code=400, detail="run_name 仅允许字母、数字、下划线与连字符")
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        name = f"v2-{req.mode}-{stamp}"

    outputs = _v2_outputs_root()
    run_dir = outputs / name
    command = cmd.build_v2_benchmark_command(
        req.mode, run_dir, mwp_enabled=req.mwp_enabled,
        data_root=str(data_root) if data_root else None,
        detector=req.detector,
        maps_enabled=req.maps_enabled,
        backend=req.backend,
    )
    commands = [command]
    if req.mode == "simulate":
        # Auto-populate sequence comparison cache so clicking "查看影像" opens directly.
        commands.append([
            sys.executable,
            str(scan.REPO_ROOT / "scripts" / "detect_v2_sequence.py"),
            "--sequence-dir", str(run_dir / "simulated_mot"),
            "--detector", req.detector,
            "--output-dir", str(outputs / "ui_detect" / name / req.detector),
            "--max-frames", "120",
        ])
    job_id = _start_job(commands, lambda: {
        "run_id": name,
        "run_dir": str(run_dir),
    })
    return JSONResponse({
        "job_id": job_id,
        "run_id": name,
        "stream_url": f"/api/jobs/{job_id}/stream",
    })


@app.get("/api/jobs/{job_id}/stream")
async def api_job_stream(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    async def event_gen():
        cursor = 0
        while True:
            logs = job["logs"]
            while cursor < len(logs):
                line = logs[cursor]
                cursor += 1
                yield f"event: log\ndata: {json.dumps({'line': line}, ensure_ascii=False)}\n\n"
            if job["done"] and cursor >= len(logs):
                payload = {"ok": job["ok"], "result": job["result"]}
                yield f"event: done\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                break
            await asyncio.sleep(0.08)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/media")
def api_media(path: str = Query(...), download: int = Query(default=0), name: str | None = Query(default=None)):
    target = _opt_path(path)
    if target is None or not target.is_file():
        raise HTTPException(status_code=404, detail=f"文件不存在：{path}")
    headers = {}
    if download:
        fname = name or target.name
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(fname, safe='')}"
    return FileResponse(target, headers=headers)


if __name__ == "__main__":
    print("Ka Video SAR v2.0 Workbench running at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
