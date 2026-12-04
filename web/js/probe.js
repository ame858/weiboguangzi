/* Pixel-level SAR probe (coordinates, luma/raw intensity, temporal diff) and synchronized distance ruler. */
import { $, state, ui, getSettings } from "./store.js";
import { apiJson, isAbortError } from "./api.js";

const PIXEL_CACHE_MAX = 24;
const pixelCache = new Map();
const probeCache = new Map();
let lastProbeKey = "";
let probeTimer = 0;

function sampleDisplayPixel(img, x, y) {
  if (!img || !img.naturalWidth || !img.naturalHeight) return null;
  const key = img.src;
  let entry = pixelCache.get(key);
  if (!entry) {
    try {
      const cv = document.createElement("canvas");
      cv.width = img.naturalWidth;
      cv.height = img.naturalHeight;
      const ctx = cv.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0);
      entry = ctx.getImageData(0, 0, cv.width, cv.height);
      pixelCache.set(key, entry);
      while (pixelCache.size > PIXEL_CACHE_MAX) {
        pixelCache.delete(pixelCache.keys().next().value);
      }
    } catch {
      return null;
    }
  }
  const px = Math.max(0, Math.min(entry.width - 1, x));
  const py = Math.max(0, Math.min(entry.height - 1, y));
  const off = (py * entry.width + px) * 4;
  const d = entry.data;
  const luma = Math.round(0.299 * d[off] + 0.587 * d[off + 1] + 0.114 * d[off + 2]);
  return { r: d[off], g: d[off + 1], b: d[off + 2], luma };
}

function imageMetricsInBox(box) {
  const img = box?.querySelector("img");
  if (!img || !img.naturalWidth || !img.naturalHeight) return null;
  const br = box.getBoundingClientRect();
  const ir = img.getBoundingClientRect();
  if (!br.width || !br.height || !ir.width || !ir.height) return null;
  const natW = img.naturalWidth;
  const natH = img.naturalHeight;
  const scale = Math.min(ir.width / natW, ir.height / natH);
  const drawW = natW * scale;
  const drawH = natH * scale;
  const offsetX = ir.left + (ir.width - drawW) / 2;
  const offsetY = ir.top + (ir.height - drawH) / 2;
  return { img, br, natW, natH, drawW, drawH, offsetX, offsetY };
}

export function clientToImagePoint(box, clientX, clientY) {
  const m = imageMetricsInBox(box);
  if (!m) return null;
  const nx = Math.max(0, Math.min(1, (clientX - m.offsetX) / m.drawW));
  const ny = Math.max(0, Math.min(1, (clientY - m.offsetY) / m.drawH));
  const x = Math.max(0, Math.min(m.natW - 1, Math.floor(nx * m.natW)));
  const y = Math.max(0, Math.min(m.natH - 1, Math.floor(ny * m.natH)));
  return { x, y, nx: (x + 0.5) / m.natW, ny: (y + 0.5) / m.natH, w: m.natW, h: m.natH };
}

function formatProbeText(x, y, disp, rawData) {
  const parts = [`(${x}, ${y})`];
  if (rawData && Number.isFinite(rawData.raw)) {
    parts.push(`I ${rawData.raw.toFixed(1)}`);
    if (Number.isFinite(rawData.diff)) {
      const sign = rawData.diff >= 0 ? "+" : "";
      parts.push(`Δt ${sign}${rawData.diff.toFixed(1)}`);
    }
  } else if (disp) {
    parts.push(`灰度 ${disp.luma}`);
  }
  return parts.join(" · ");
}

function paintProbeBadges(x, y, rawData = null) {
  document.querySelectorAll("#columns .col[data-side] .col-img").forEach((box) => {
    const badge = box.querySelector(".probe-readout");
    if (!badge) return;
    const img = box.querySelector("img");
    const disp = sampleDisplayPixel(img, x, y);
    badge.textContent = formatProbeText(x, y, disp, rawData);
    badge.classList.add("show");
  });
}

function scheduleServerProbe(col, x, y) {
  if (!state.seq || state.kind !== "sequence" || state.view !== "compare") return;
  const slot = Number(col?.dataset.slot);
  const resIdx = Number.isFinite(slot) ? state.slots[slot] : -1;
  const res = resIdx >= 0 ? state.results[resIdx] : null;
  const diffRef = getSettings().diff_ref;
  const key = `${state.seq}|${state.index}|${x}|${y}|${diffRef}|${res?.detect || ""}`;
  lastProbeKey = key;

  const hit = probeCache.get(key);
  if (hit) {
    paintProbeBadges(x, y, hit);
    return;
  }

  clearTimeout(probeTimer);
  probeTimer = setTimeout(async () => {
    if (lastProbeKey !== key || state.kind !== "sequence") return;
    try {
      const data = await apiJson("/api/browser/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sequence_dir: state.seq,
          detect_dir: res?.detect || null,
          index: state.index,
          x,
          y,
          diff_ref: diffRef,
        }),
        abortKey: "probe",
        showProgress: false,
      });
      probeCache.set(key, data);
      if (probeCache.size > 160) probeCache.clear();
      if (lastProbeKey === key && state.kind === "sequence") {
        paintProbeBadges(x, y, data);
      }
    } catch (err) {
      if (!isAbortError(err)) { /* 静默降级为本地灰度读数 */ }
    }
  }, 75);
}

export function syncCrosshair(ev) {
  const cols = $("columns");
  if (!cols || cols.classList.contains("hidden")) return;
  const boxes = cols.querySelectorAll(".col-img");
  const box = ev.target.closest ? ev.target.closest(".col-img") : null;
  if (!box) {
    clearCrosshair();
    return;
  }
  const r = box.getBoundingClientRect();
  if (!r.width || !r.height) return;
  const fx = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width));
  const fy = Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height));
  boxes.forEach((b) => {
    b.classList.add("crosshair-on");
    const h = b.querySelector(".xhair-h");
    const v = b.querySelector(".xhair-v");
    if (h) h.style.top = `${(fy * 100).toFixed(3)}%`;
    if (v) v.style.left = `${(fx * 100).toFixed(3)}%`;
  });

  const pt = clientToImagePoint(box, ev.clientX, ev.clientY);
  if (pt) {
    paintProbeBadges(pt.x, pt.y, null);
    scheduleServerProbe(box.closest(".col"), pt.x, pt.y);
  }
}

export function clearCrosshair() {
  clearTimeout(probeTimer);
  lastProbeKey = "";
  document.querySelectorAll("#columns .col-img.crosshair-on").forEach((b) => {
    b.classList.remove("crosshair-on");
    const badge = b.querySelector(".probe-readout");
    if (badge) badge.classList.remove("show");
  });
}

/* ---------------------------------------------------------- 像素测距标尺 */
export function refreshRulerOverlay() {
  const ruler = ui.ruler;
  document.querySelectorAll("#columns .col[data-side] .col-img").forEach((box) => {
    const svg = box.querySelector(".ruler-svg");
    const pill = box.querySelector(".ruler-pill");
    if (!svg || !pill) return;
    box.classList.toggle("ruler-on", ui.rulerMode);
    if (!ruler) {
      svg.innerHTML = "";
      pill.classList.remove("show");
      return;
    }
    const m = imageMetricsInBox(box);
    if (!m) return;
    const x1 = (m.offsetX - m.br.left) + ruler.nx0 * m.drawW;
    const y1 = (m.offsetY - m.br.top) + ruler.ny0 * m.drawH;
    const x2 = (m.offsetX - m.br.left) + ruler.nx1 * m.drawW;
    const y2 = (m.offsetY - m.br.top) + ruler.ny1 * m.drawH;
    svg.innerHTML = `
      <line class="ruler-line" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"/>
      <circle class="ruler-dot" cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="3"/>
      <circle class="ruler-dot" cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="3"/>`;
    const dx = Math.round((ruler.nx1 - ruler.nx0) * ruler.w);
    const dy = Math.round((ruler.ny1 - ruler.ny0) * ruler.h);
    const dist = Math.hypot(dx, dy);
    pill.textContent = `L ${dist.toFixed(1)} px (${Math.abs(dx)}×${Math.abs(dy)})`;
    pill.classList.add("show");
  });
}

export function clearRuler() {
  ui.ruler = null;
  refreshRulerOverlay();
}

export function toggleRuler(force) {
  ui.rulerMode = force === undefined ? !ui.rulerMode : Boolean(force);
  if (!ui.rulerMode) ui.ruler = null;
  const btn = $("btnRuler");
  if (btn) {
    btn.classList.toggle("is-active", ui.rulerMode);
    btn.setAttribute("aria-pressed", String(ui.rulerMode));
  }
  refreshRulerOverlay();
}

export function onRulerPointerDown(ev) {
  if (state.view !== "compare" || ev.button !== 0) return false;
  if (!ui.rulerMode && !ev.shiftKey) return false;
  const box = ev.target.closest(".col-img");
  if (!box) return false;
  const pt = clientToImagePoint(box, ev.clientX, ev.clientY);
  if (!pt) return false;
  ui.ruler = {
    nx0: pt.nx,
    ny0: pt.ny,
    nx1: pt.nx,
    ny1: pt.ny,
    w: pt.w,
    h: pt.h,
    dragging: true,
    box,
  };
  try { box.setPointerCapture(ev.pointerId); } catch { /* noop */ }
  refreshRulerOverlay();
  ev.preventDefault();
  return true;
}

export function onRulerPointerMove(ev) {
  if (!ui.ruler || !ui.ruler.dragging) return false;
  const box = ui.ruler.box;
  const pt = clientToImagePoint(box, ev.clientX, ev.clientY);
  if (pt) {
    ui.ruler.nx1 = pt.nx;
    ui.ruler.ny1 = pt.ny;
    refreshRulerOverlay();
  }
  return true;
}

export function onRulerPointerUp() {
  if (!ui.ruler || !ui.ruler.dragging) return false;
  ui.ruler.dragging = false;
  const dx = Math.abs(ui.ruler.nx1 - ui.ruler.nx0) * ui.ruler.w;
  const dy = Math.abs(ui.ruler.ny1 - ui.ruler.ny0) * ui.ruler.h;
  if (Math.hypot(dx, dy) < 1.5) {
    clearRuler();
  }
  return true;
}
