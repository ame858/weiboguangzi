/* HTTP fetch with AbortController cancellation, delayed progress bar, and SSE streaming. */
import { $, state, setBadge } from "./store.js";

const inFlight = new Map();
let busyCount = 0;
let progressTimer = 0;

function setProgressActive(on) {
  const bar = $("topProgress");
  if (bar) bar.classList.toggle("active", Boolean(on));
}

function beginBusy() {
  busyCount += 1;
  if (busyCount === 1) {
    clearTimeout(progressTimer);
    progressTimer = setTimeout(() => {
      if (busyCount > 0) setProgressActive(true);
    }, 150);
  }
}

function endBusy() {
  busyCount = Math.max(0, busyCount - 1);
  if (busyCount === 0) {
    clearTimeout(progressTimer);
    setProgressActive(false);
  }
}

export function isAbortError(err) {
  return Boolean(err && (err.name === "AbortError" || err.code === 20));
}

export function abortRequests(keys = null) {
  const list = keys ? [...keys] : [...inFlight.keys()];
  for (const key of list) {
    const ctrl = inFlight.get(key);
    if (ctrl) {
      ctrl.abort();
      inFlight.delete(key);
    }
  }
}

export async function apiJson(url, options = {}) {
  const { abortKey, showProgress = true, signal: outerSignal, ...fetchOpts } = options;
  let ctrl = null;
  if (abortKey) {
    const prev = inFlight.get(abortKey);
    if (prev) prev.abort();
    ctrl = new AbortController();
    inFlight.set(abortKey, ctrl);
    if (outerSignal) {
      if (outerSignal.aborted) ctrl.abort();
      else outerSignal.addEventListener("abort", () => ctrl.abort(), { once: true });
    }
    fetchOpts.signal = ctrl.signal;
  } else if (outerSignal) {
    fetchOpts.signal = outerSignal;
  }

  if (showProgress) beginBusy();
  try {
    const resp = await fetch(url, fetchOpts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    return data;
  } finally {
    if (abortKey && inFlight.get(abortKey) === ctrl) {
      inFlight.delete(abortKey);
    }
    if (showProgress) endBusy();
  }
}

function resetSteps() {
  $("logWrap").classList.remove("hidden", "collapsed");
  $("log").classList.add("hidden");
  $("log").textContent = "";
  $("btnRawLog").textContent = "原始日志";
  $("steps").innerHTML = "";
  $("runDots").classList.remove("done", "err");
  $("runTitle").textContent = "正在运行…";
  state.stepNo = 0;
}

function addStep(text, cls = "") {
  const host = $("steps");
  const prev = host.lastElementChild;
  if (prev && !prev.classList.contains("group")) prev.classList.add("done");
  const el = document.createElement("div");
  el.className = `step ${cls}`.trim();
  state.stepNo += 1;
  const idx = document.createElement("span");
  idx.className = "idx";
  idx.textContent = String(state.stepNo).padStart(2, "0");
  const body = document.createElement("span");
  body.className = "txt";
  body.textContent = text;
  el.append(idx, body);
  host.appendChild(el);
  const scroller = $("steps").parentElement;
  if (scroller) scroller.scrollTop = scroller.scrollHeight;
  return el;
}

function stepLine(raw) {
  const line = String(raw).trim();
  if (!line) return;
  if (line.startsWith("===")) {
    addStep(line.replace(/=/g, "").trim(), "group");
    return;
  }
  if (line.includes("run_benchmark.py")) {
    const mode = (line.match(/--mode\s+(\S+)/) || [])[1] || "benchmark";
    const det = (line.match(/--detector\s+(\S+)/) || [])[1] || "baseline";
    addStep(`基准评测 · ${mode} · ${det}`);
    return;
  }
  if (line.includes("detect_v2_sequence.py")) {
    const det = (line.match(/--detector\s+(\S+)/) || [])[1] || "baseline";
    addStep(`因果推理 · ${det}`);
    return;
  }
  if (/^\[退出码/.test(line)) {
    const last = $("steps").lastElementChild;
    if (last) last.classList.add("done");
    return;
  }
  if (/^\[.+?\]\s+frames=/.test(line) || /失败|Error|Traceback|异常/.test(line)) {
    addStep(line);
  }
}

export function streamJob(jobId, onDone) {
  resetSteps();
  setBadge($("runBadge"), "运行中", "warn");
  const es = new EventSource(`/api/jobs/${jobId}/stream`);
  es.addEventListener("log", (ev) => {
    const { line } = JSON.parse(ev.data);
    $("log").textContent += (($("log").textContent) ? "\n" : "") + line;
    stepLine(line);
  });
  es.addEventListener("done", (ev) => {
    es.close();
    const { ok, result } = JSON.parse(ev.data);
    setBadge($("runBadge"), ok ? "已完成" : "执行失败", ok ? "ok" : "err");
    $("runDots").classList.add(ok ? "done" : "err");
    const countText = state.stepNo ? ` · ${state.stepNo} 步` : "";
    $("runTitle").textContent = ok ? `已完成${countText}` : "执行失败";
    $("steps").querySelectorAll(".step").forEach((el) => el.classList.add("done"));
    if (ok) setTimeout(() => $("logWrap").classList.add("collapsed"), 1400);
    onDone(ok, result);
  });
  es.onerror = () => {
    es.close();
    setBadge($("runBadge"), "连接中断", "err");
    $("runDots").classList.add("err");
    $("runTitle").textContent = "连接中断";
  };
}
