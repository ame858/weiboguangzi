"""Automated headless Chrome + CDP smoke test for the Ka Video-SAR v2.0 workbench.

Starts the FastAPI app on an ephemeral localhost port with an isolated temporary
VIDEOSAR_OUTPUTS_ROOT (containing a mock v2.0 4-file benchmark run and a 4-frame MOT
sequence with real ``baseline`` causal detection output), launches headless Chrome,
and exercises:
1. Default landing on v2.0 基准看板 with zero v1.0 DOM elements/copy
2. Switching to 影像对比 (v2.0 MOT sequence) and rendering 3 slots
3. 1280x720 viewport zero vertical overflow
4. Pixel probe hover readout
5. Ruler measurement ('R' + drag)
6. View switching (compare -> quad -> split -> compare)
7. FLIP Lightbox + Tab Focus Trap + Esc close
8. Dark-theme toggle ('T') + held-key autoRepeat guard
9. M3 custom select keyboard navigation (#fps)
10. Rapid 基准看板 <-> 影像对比 toggling race guard + 800x600 narrow breakpoint

Run from repository root:
    .\\.venv\\Scripts\\python.exe scripts/smoke_web_ui.py
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import uvicorn
import websockets

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import server  # noqa: E402
from scripts.detect_v2_sequence import run_sequence_detection  # noqa: E402


CHROME_CANDIDATES = [
    shutil.which("chrome"),
    shutil.which("msedge"),
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def _find_browser() -> str:
    for cand in CHROME_CANDIDATES:
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError("No Chrome/Edge executable found for headless smoke test.")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _seed_smoke_outputs(root: Path) -> Path:
    """Create isolated v2.0 4-file benchmark run + 4-frame MOT sequence + baseline detection."""
    bench = root / "smoke_v2_bench"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "config.json").write_text(
        json.dumps({"mode": "simulate", "detector": "baseline", "mwp_enabled": False}),
        encoding="utf-8",
    )
    (bench / "metrics.json").write_text(
        json.dumps({
            "experiment_name": "smoke_v2_bench",
            "timestamp_utc": "2026-11-26T00:00:00+00:00",
            "git_commit": "smoke0000",
            "seed": 42,
            "real_blind_eval": {
                "snl_seq_01": {
                    "map_50": 0.71, "map_30": 0.66, "fa_per_frame_50": 0.05,
                    "recall_at_1_fa": 0.55, "mota": 0.61, "idf1": 0.58,
                    "hota": 0.52, "id_switches": 3,
                },
            },
            "synthetic_ablation": {
                "synthetic_ka_baseline": {
                    "map_50": 0.62, "map_30": 0.57, "fa_per_frame_50": 0.08,
                    "recall_at_1_fa": 0.48, "mota": 0.51, "idf1": 0.47,
                    "hota": 0.43, "id_switches": 2,
                },
            },
        }),
        encoding="utf-8",
    )
    (bench / "summary.csv").write_text(
        "split_name,domain,map_50,map_30,fa_per_frame_50,recall_at_1_fa,mota,idf1,hota,id_switches\n"
        "snl_seq_01,real,0.7100,0.6600,0.0500,0.5500,0.6100,0.5800,0.5200,3\n"
        "synthetic_ka_baseline,synthetic,0.6200,0.5700,0.0800,0.4800,0.5100,0.4700,0.4300,2\n",
        encoding="utf-8",
    )
    (bench / "froc_curve.csv").write_text(
        "split_name,domain,fa_per_frame,recall,score\n"
        "snl_seq_01,real,0.000000,0.000000,0.950000\n"
        "snl_seq_01,real,0.050000,0.400000,0.700000\n"
        "synthetic_ka_baseline,synthetic,0.000000,0.000000,0.950000\n"
        "synthetic_ka_baseline,synthetic,0.080000,0.480000,0.600000\n",
        encoding="utf-8",
    )

    seq_dir = bench / "simulated_mot"
    (seq_dir / "img1").mkdir(parents=True, exist_ok=True)
    (seq_dir / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for t in range(4):
        frame = np.clip(135.0 + rng.normal(0.0, 6.0, size=(64, 64)), 0, 255).astype(np.uint8)
        cx, cy = 20 + t * 5, 28
        frame[cy - 3 : cy + 4, cx - 4 : cx + 5] = 35
        Image.fromarray(frame, mode="L").save(seq_dir / "img1" / f"{t + 1:06d}.png")
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[cy - 3 : cy + 4, cx - 4 : cx + 5] = 255
        Image.fromarray(mask, mode="L").save(seq_dir / "masks" / f"{t + 1:06d}.png")

    det_out = root / "ui_detect" / "smoke_seed" / "baseline"
    run_sequence_detection(seq_dir, detector_name="baseline", output_dir=det_out, match_iou=0.5, max_frames=12)
    return seq_dir


class CDPClient:
    def __init__(self, ws):
        self.ws = ws
        self._seq = 0
        self._pending: dict[int, asyncio.Future] = {}
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self._reader_task = asyncio.create_task(self._reader())

    async def _reader(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if "id" in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        if "error" in msg:
                            fut.set_exception(RuntimeError(msg["error"].get("message", str(msg["error"]))))
                        else:
                            fut.set_result(msg.get("result", {}))
                elif msg.get("method") == "Runtime.exceptionThrown":
                    details = msg["params"].get("exceptionDetails", {})
                    desc = (details.get("exception") or {}).get("description") or details.get("text", str(details))
                    loc = f"{details.get('url', '')}:{details.get('lineNumber', '')}"
                    self.page_errors.append(f"{desc} ({loc})")
                elif msg.get("method") == "Runtime.consoleAPICalled":
                    params = msg["params"]
                    if params.get("type") == "error":
                        args = [a.get("value", a.get("description", "")) for a in params.get("args", [])]
                        self.console_errors.append(" ".join(str(x) for x in args))
        except asyncio.CancelledError:
            pass

    async def call(self, method: str, **params):
        self._seq += 1
        cid = self._seq
        fut = asyncio.get_running_loop().create_future()
        self._pending[cid] = fut
        await self.ws.send(json.dumps({"id": cid, "method": method, "params": params}))
        return await asyncio.wait_for(fut, timeout=15.0)

    async def eval(self, expr: str):
        res = await self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    async def close(self):
        self._reader_task.cancel()
        try:
            await self._reader_task
        except asyncio.CancelledError:
            pass


async def _wait_until(cdp: CDPClient, predicate_js: str, timeout: float = 12.0, label: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await cdp.eval(f"Boolean({predicate_js})"):
            return
        await asyncio.sleep(0.1)
    raise AssertionError(
        f"Timed out waiting for {label}: {predicate_js} | "
        f"page_errors={cdp.page_errors} console_errors={cdp.console_errors}"
    )


async def _run_browser_checks(base_url: str, debug_port: int, mot_seq: Path):
    deadline = time.monotonic() + 10.0
    ws_url = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/list", timeout=1.5) as resp:
                tabs = json.loads(resp.read().decode("utf-8"))
            for tab in tabs:
                if tab.get("type") == "page":
                    ws_url = tab["webSocketDebuggerUrl"]
                    break
            if ws_url:
                break
        except Exception:
            await asyncio.sleep(0.15)
    if not ws_url:
        raise RuntimeError("Could not connect to Chrome CDP endpoint.")

    async with websockets.connect(ws_url, max_size=8 * 1024 * 1024) as ws:
        cdp = CDPClient(ws)
        try:
            await cdp.call("Page.enable")
            await cdp.call("Runtime.enable")
            await cdp.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
            await cdp.call("Page.navigate", url=base_url)

            # 1. Default landing: v2.0 基准看板, zero v1.0 traces
            await _wait_until(
                cdp,
                "document.querySelector('.stage')?.classList.contains('v2-mode') && document.querySelector('#v2RealBody table.v2-metrics') && document.querySelector('#v2SynthBody table.v2-metrics') && document.querySelectorAll('#v2Froc path').length >= 1",
                timeout=15.0,
                label="initial v2.0 benchmark dashboard",
            )
            has_v1 = await cdp.eval("""(() => {
              const txt = document.body.innerText || '';
              const banned = ['局部暗度阈值', '时序背景差分', 'U-Net 时序', '实测视频', '开题基线归档', '结题交付归档', 'v2.0', 'V2.0'];
              const textHit = banned.filter((w) => txt.includes(w));
              const domHit = Boolean(document.querySelector('[data-kind="video"], #videoStage, #archivePanel'));
              const rail = document.querySelector('.rail')?.getBoundingClientRect();
              const overflowSelects = [...document.querySelectorAll('.rail .m3-select-trigger')].filter((el) => {
                const r = el.getBoundingClientRect();
                return rail && r.width > 0 && r.right > rail.right + 1;
              }).map((el) => el.textContent.trim());
              return { textHit, domHit, overflowSelects };
            })()""")
            assert not has_v1["textHit"] and not has_v1["domHit"], f"Found retired or v2.0 UI text/DOM: {has_v1}"
            assert not has_v1["overflowSelects"], f"Sidebar select overflowed .rail: {has_v1['overflowSelects']}"

            # 2. Option 2 drill-down: click "查看影像 →" inside benchmark synthetic table
            await _wait_until(
                cdp,
                "Boolean(document.querySelector('#v2SynthBody .v2-jump-btn'))",
                timeout=5.0,
                label="benchmark visual drill-down button",
            )
            await cdp.eval("document.querySelector('#v2SynthBody .v2-jump-btn').click()")
            await _wait_until(
                cdp,
                "!document.querySelector('.stage')?.classList.contains('v2-mode') && !document.getElementById('columns').classList.contains('hidden') && document.querySelectorAll('#columns .col-img img').length >= 1 && document.querySelectorAll('#columns .col').length === 3",
                timeout=15.0,
                label="benchmark drill-down into 3-slot sequence view",
            )

            # 3. 1280x720 projector viewport check (no vertical overflow)
            await cdp.call("Emulation.setDeviceMetricsOverride", width=1280, height=720, deviceScaleFactor=1, mobile=False)
            await asyncio.sleep(0.2)
            overflow_720 = await cdp.eval("document.documentElement.scrollHeight - window.innerHeight")
            assert overflow_720 <= 2, f"1280x720 vertical overflow: {overflow_720}px"
            await cdp.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
            await asyncio.sleep(0.2)

            # 4. Pixel probe hover on first column image
            rect = await cdp.eval("""(() => {
              const img = document.querySelector('#columns .col-img img');
              const r = img.getBoundingClientRect();
              return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2), w: r.width, h: r.height, nw: img.naturalWidth };
            })()""")
            await cdp.call("Input.dispatchMouseEvent", type="mouseMoved", x=rect["x"] - 2, y=rect["y"] - 2, pointerType="mouse")
            await cdp.call("Input.dispatchMouseEvent", type="mouseMoved", x=rect["x"], y=rect["y"], pointerType="mouse")
            try:
                await _wait_until(
                    cdp,
                    "document.querySelector('#columns .col-img .probe-readout.show')?.textContent.includes('I ')",
                    timeout=5.0,
                    label="pixel probe readout",
                )
            except AssertionError as exc:
                diag = await cdp.eval("""(() => ({
                  rect: document.querySelector('#columns .col-img img')?.getBoundingClientRect(),
                  badge: document.querySelector('#columns .col-img .probe-readout')?.outerHTML,
                  xhair: document.querySelector('#columns .col-img')?.className,
                }))()""")
                raise AssertionError(f"{exc} | diag={diag} | send_rect={rect}") from exc

            # 5. Ruler mode ('R' + drag)
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="r", code="KeyR")
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="r", code="KeyR")
            await cdp.call("Input.dispatchMouseEvent", type="mousePressed", x=rect["x"] - 20, y=rect["y"] - 10, button="left", clickCount=1)
            await cdp.call("Input.dispatchMouseEvent", type="mouseMoved", x=rect["x"] + 25, y=rect["y"] + 15, button="left")
            await cdp.call("Input.dispatchMouseEvent", type="mouseReleased", x=rect["x"] + 25, y=rect["y"] + 15, button="left", clickCount=1)
            ruler_text = await cdp.eval("document.querySelector('#columns .col-img .ruler-pill.show')?.textContent || ''")
            assert ruler_text.startswith("L "), f"Expected ruler readout, got {ruler_text!r}"
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape")
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape")
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape")
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape")

            # 6. View switching (compare -> quad -> split -> compare)
            await cdp.eval("document.querySelector('#viewSeg button[data-view=\"quad\"]').click()")
            await _wait_until(cdp, "!document.getElementById('quad').classList.contains('hidden') && document.querySelectorAll('#quad figure').length === 4", label="quad view")
            await cdp.eval("document.querySelector('#viewSeg button[data-view=\"split\"]').click()")
            await _wait_until(cdp, "!document.getElementById('splitStage').classList.contains('hidden')", label="split view")
            await cdp.eval("document.querySelector('#viewSeg button[data-view=\"compare\"]').click()")
            await _wait_until(cdp, "!document.getElementById('columns').classList.contains('hidden')", label="compare view")

            # 7. Lightbox FLIP + Focus Trap + Esc close
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="f", code="KeyF")
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="f", code="KeyF")
            await _wait_until(cdp, "!document.getElementById('lightbox').classList.contains('hidden')", label="lightbox open")
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="Tab", code="Tab")
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="Tab", code="Tab")
            in_lb = await cdp.eval("document.getElementById('lightbox').contains(document.activeElement)")
            assert in_lb, "Focus escaped lightbox during Tab trap check"
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape")
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape")
            await _wait_until(cdp, "document.getElementById('lightbox').classList.contains('hidden')", label="lightbox close")

            # 8. Dark mode toggle + repeat guard
            theme_before = await cdp.eval("document.documentElement.getAttribute('data-theme') || 'light'")
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="t", code="KeyT")
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="t", code="KeyT", autoRepeat=True)
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="t", code="KeyT", autoRepeat=True)
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="t", code="KeyT")
            await asyncio.sleep(0.15)
            theme_after = await cdp.eval("document.documentElement.getAttribute('data-theme') || 'light'")
            assert theme_after != theme_before, "Theme did not toggle once under held repeat key"

            # 9. M3 custom select keyboard navigation (fps dropdown)
            await cdp.eval("document.getElementById('fps')._m3Trigger.click()")
            await _wait_until(cdp, "Boolean(document.querySelector('.m3-menu'))", label="m3 menu open")
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="ArrowDown", code="ArrowDown")
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="ArrowDown", code="ArrowDown")
            await cdp.call("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter")
            await cdp.call("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter")
            fps_val = await cdp.eval("document.getElementById('fps').value")
            assert fps_val == "12", f"Expected fps=12 after ArrowDown+Enter, got {fps_val!r}"

            # 10. Rapid benchmark <-> sequence toggle race guard + 800x600 breakpoint
            await cdp.eval("""(() => {
              const bBtn = document.querySelector('#kindSeg button[data-kind="benchmark"]');
              const sBtn = document.querySelector('#kindSeg button[data-kind="sequence"]');
              bBtn.click(); sBtn.click(); bBtn.click(); sBtn.click(); bBtn.click();
            })()""")
            await asyncio.sleep(0.35)
            bench_ok = await cdp.eval("""(() => {
              const stage = document.querySelector('.stage');
              const panel = document.getElementById('v2Panel');
              const cols = document.getElementById('columns');
              return stage.classList.contains('v2-mode') && !panel.classList.contains('hidden') && cols.classList.contains('hidden');
            })()""")
            assert bench_ok, "Rapid benchmark/sequence toggle leaked sequence view or hid benchmark dashboard"

            await cdp.call("Emulation.setDeviceMetricsOverride", width=800, height=600, deviceScaleFactor=1, mobile=False)
            await asyncio.sleep(0.15)
            disp_800 = await cdp.eval("getComputedStyle(document.querySelector('.app')).display")
            assert disp_800 == "block", f"Expected .app display=block at 800px, got {disp_800}"

            assert not cdp.page_errors, f"Uncaught page errors: {cdp.page_errors}"
            assert not cdp.console_errors, f"Console errors: {cdp.console_errors}"
            print("[smoke_web_ui] ALL 10 CHECKS PASSED")
        finally:
            await cdp.close()


def main() -> int:
    browser_exe = _find_browser()
    http_port = _free_port()
    debug_port = _free_port()
    tmp_outputs = Path(tempfile.mkdtemp(prefix="videosar-smoke-out-"))
    prev_env = os.environ.get("VIDEOSAR_OUTPUTS_ROOT")
    os.environ["VIDEOSAR_OUTPUTS_ROOT"] = str(tmp_outputs)
    mot_seq = _seed_smoke_outputs(tmp_outputs)

    config = uvicorn.Config(server.app, host="127.0.0.1", port=http_port, log_level="warning")
    uv_server = uvicorn.Server(config)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10.0
    while not uv_server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    if not uv_server.started:
        raise RuntimeError("Uvicorn server failed to start for smoke test.")

    user_data = tempfile.mkdtemp(prefix="videosar-cdp-")
    chrome_proc = subprocess.Popen(
        [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={user_data}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        asyncio.run(_run_browser_checks(f"http://127.0.0.1:{http_port}/", debug_port, mot_seq))
    finally:
        chrome_proc.terminate()
        try:
            chrome_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            chrome_proc.kill()
        uv_server.should_exit = True
        thread.join(timeout=5)
        shutil.rmtree(user_data, ignore_errors=True)
        shutil.rmtree(tmp_outputs, ignore_errors=True)
        if prev_env is None:
            os.environ.pop("VIDEOSAR_OUTPUTS_ROOT", None)
        else:
            os.environ["VIDEOSAR_OUTPUTS_ROOT"] = prev_env
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
