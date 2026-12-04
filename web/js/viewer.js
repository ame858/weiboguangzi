/* Sequence/video viewer, frame cache, zoom/pan inertia, FLIP lightbox, split curtain, and export. */
import {
  $, state, ui, esc, fmt, padSlots, labelOf, getSettings, settingsKey,
  setBadge, setPlayState, stopPlayback, writePrefs, METRIC_ROWS, SLOT_COUNT, ZOOM_MIN, ZOOM_MAX,
  ICON_SUN, ICON_MOON,
} from "./store.js";
import { apiJson, abortRequests, isAbortError } from "./api.js";
import { syncM3Select, upgradeAllSelects, closeM3Menu, syncSegIndicator, syncSegIndicators } from "./m3-select.js";
import { isV2Mode, setV2Mode } from "./v2.js";
import { refreshRulerOverlay } from "./probe.js";

const COL_CACHE_MAX = 40;
const colCache = new Map();
let _themeFadeTimer = 0;
let _splitFadeTimer = 0;
let _railAnimTimer = 0;
let _zoomRaf = 0;
let _renderedStripKey = "";

async function preloadImages(urls) {
  await Promise.all(
    urls.filter(Boolean).map((src) => {
      const img = new Image();
      img.src = src;
      return img.decode().catch(() => {});
    })
  );
}

function cacheGet(key) {
  if (!colCache.has(key)) return null;
  const value = colCache.get(key);
  colCache.delete(key);
  colCache.set(key, value);
  return value;
}

function cacheSet(key, value) {
  if (colCache.has(key)) colCache.delete(key);
  colCache.set(key, value);
  while (colCache.size > COL_CACHE_MAX) colCache.delete(colCache.keys().next().value);
}

export function clearFrameCaches() {
  colCache.clear();
  ui.colSig = "";
  state.quadCache.clear();
  state.strip = null;
  state.stripKey = "";
  _renderedStripKey = "";
}

export function showStageError(message, retryFn = null, retryLabel = "重试") {
  const host = $("stageEmpty");
  if (!host) return;
  state.lastErrorRetry = retryFn;
  host.innerHTML = "";
  const msg = document.createElement("div");
  msg.textContent = message;
  host.appendChild(msg);
  if (typeof retryFn === "function") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-sm retry-btn";
    btn.textContent = retryLabel;
    btn.addEventListener("click", () => retryFn());
    host.appendChild(btn);
  }
  host.classList.remove("hidden");
}

export function frameLabel() {
  if (state.kind !== "sequence") {
    $("frameLabel").textContent = "帧 0 / 0";
    return;
  }
  $("frameLabel").textContent = state.count
    ? `帧 ${state.index + 1} / ${state.count}`
    : "帧 0 / 0";
}

export function updateCtx() {
  if (state.kind === "benchmark") {
    const parts = [];
    if (state.v2.runId) parts.push(`<b>${esc(state.v2.runId)}</b>`);
    if (state.v2.data?.mode) parts.push(esc(state.v2.data.mode));
    if (state.v2.data?.config?.detector) parts.push(esc(state.v2.data.config.detector));
    $("ctxText").innerHTML = parts.length ? parts.join('<span class="sep"> | </span>') : "基准工作台";
    $("ctxChip").classList.toggle("live", Boolean(state.v2.data));
    return;
  }
  const parts = [];
  if (state.seq) {
    const tail = state.seq.split(/[\\/]/).filter(Boolean).slice(-1)[0];
    parts.push(`<b>${esc(tail)}</b>`);
  }
  if (state.count) parts.push(`${state.count} 帧`);
  const shown = state.slots.map((i) => labelOf(state.results[i])).filter((x) => x !== "—");
  if (shown.length) {
    parts.push(shown.length > 2
      ? `${shown.slice(0, 2).map(esc).join(" · ")} 等 ${shown.length} 个`
      : shown.map(esc).join(" · "));
  }
  if (!parts.length) {
    $("ctxText").textContent = "未选择序列";
    $("ctxChip").classList.remove("live");
    return;
  }
  $("ctxText").innerHTML = parts.join('<span class="sep"> | </span>');
  $("ctxChip").classList.toggle("live", state.results.length > 0);
}

function revealView(el, animate = false) {
  if (!el) return;
  el.classList.remove("view-enter");
  if (animate) {
    void el.offsetWidth;
    el.classList.add("view-enter");
  }
  el.classList.remove("hidden");
}

export function closeSlotMenus() {
  document.querySelectorAll("#columns .slot-menu").forEach((m) => m.remove());
  document.querySelectorAll("#columns .col-empty.menu-open").forEach((c) => c.classList.remove("menu-open"));
}

function selectSlotValue(slot, value) {
  if (value >= 0) {
    const other = state.slots.indexOf(value);
    if (other >= 0 && other !== slot) state.slots[other] = state.slots[slot];
  }
  state.slots[slot] = value;
  render();
}

export async function reloadSequences() {
  const gen = state.seqGen;
  let seqs;
  try {
    seqs = await apiJson("/api/v2/sequences", { abortKey: "sequences" });
  } catch (err) {
    if (isAbortError(err)) return;
    throw err;
  }
  const sel = $("seqSelect");
  sel.innerHTML = "";
  for (const item of seqs.sequences) {
    const opt = document.createElement("option");
    opt.value = item.path;
    opt.textContent = item.label;
    if (item.sub) opt.dataset.sub = item.sub;
    opt.title = item.sub ? `${item.label}\n${item.sub}\n${item.path}` : item.path;
    sel.appendChild(opt);
  }
  if (!seqs.sequences.length) {
    syncM3Select(sel);
    if (state.kind === "sequence" && gen === state.seqGen && !state.seq) {
      showStageError("data/ 与 outputs/ 下未发现序列，请在左侧粘贴路径。", () => reloadSequences());
    }
    return;
  }
  if (gen !== state.seqGen) return;
  const preferred =
    seqs.sequences.find((s) => s.path.includes("snl_v2_aligned") || s.path.includes("id_test_")) ||
    seqs.sequences[0];
  sel.value = preferred.path;
  syncM3Select(sel);
  if (state.kind === "sequence") {
    await loadSequence(preferred.path);
  } else {
    state.seq = preferred.path;
  }
}

export async function loadSequence(path) {
  if (!path) return;
  const gen = ++state.seqGen;
  state.renderGen += 1;
  abortRequests(["sequences", "seq", "meta", "frame", "strip", "probe"]);
  state.kind = "sequence";
  setV2Mode(false);
  state.seq = path;
  state.index = 0;
  clearFrameCaches();
  resetZoom();
  stopPlayback();

  try {
    const res = await apiJson(
      `/api/v2/sequence_results?sequence_dir=${encodeURIComponent(path)}`,
      { abortKey: "seq" }
    );
    if (gen !== state.seqGen || state.kind !== "sequence") return;
    state.results = (res.results || []).slice(0, SLOT_COUNT);
    state.slots = padSlots(state.results.map((_, i) => i));
    state.quadSlot = 0;
    await refreshMeta(gen);
    if (gen !== state.seqGen || state.kind !== "sequence") return;
    await render();
  } catch (err) {
    if (isAbortError(err) || gen !== state.seqGen || state.kind !== "sequence") return;
    showStageError(`载入失败：${err.message}`, () => loadSequence(path));
  }
}

export async function refreshMeta(seqGen = state.seqGen) {
  const first = state.results[state.slots.find((i) => i >= 0)] || state.results[0];
  try {
    const meta = await apiJson("/api/browser/meta", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sequence_dir: state.seq,
        detect_dir: first?.detect || null,
        track_dir: first?.track || null,
        evaluate_dir: first?.evaluate || null,
      }),
      abortKey: "meta",
    });
    if (seqGen !== state.seqGen || state.kind !== "sequence") return;
    state.meta = meta;
    state.count = state.meta.count || 0;
  } catch (err) {
    if (isAbortError(err) || seqGen !== state.seqGen || state.kind !== "sequence") return;
    state.meta = null;
    state.count = 0;
  }
  updateCtx();
}

export async function render() {
  closeM3Menu(false);
  if (state.kind !== "sequence") {
    setV2Mode(true);
    updateCtx();
    return;
  }
  setV2Mode(false);
  if (!state.results.length) {
    ["columns", "quad", "quadBar", "pills", "strip", "colHint"].forEach((id) =>
      $(id).classList.add("hidden")
    );
    $("splitStage")?.classList.add("hidden");
    const animEmpty = Boolean(ui.enterView);
    ui.enterView = false;
    showStageError(
      "当前序列尚无已运行结果。可在左侧勾选因果检测器并运行，或直接点击下方按钮生成。",
      () => $("btnRun")?.click(),
      "立即运行因果检测"
    );
    revealView($("stageEmpty"), animEmpty);
    updateCtx();
    return;
  }
  $("stageEmpty").classList.add("hidden");
  const rGen = ++state.renderGen;
  const view = state.view;
  const anim = Boolean(ui.enterView);

  if (view === "quad") {
    await renderQuad();
    if (rGen !== state.renderGen || state.kind !== "sequence" || state.view !== view) return;
    ui.enterView = false;
    $("columns").classList.add("hidden");
    $("pills").classList.add("hidden");
    $("colHint").classList.add("hidden");
    $("splitStage")?.classList.add("hidden");
    const hasErr = !$("stageEmpty").classList.contains("hidden");
    if (hasErr) {
      $("quad").classList.add("hidden");
      $("quadBar").classList.add("hidden");
    } else {
      revealView($("quad"), anim);
      $("quadBar").classList.remove("hidden");
    }
  } else if (view === "split") {
    await renderSplit();
    if (rGen !== state.renderGen || state.kind !== "sequence" || state.view !== view) return;
    ui.enterView = false;
    $("columns").classList.add("hidden");
    $("pills").classList.add("hidden");
    $("colHint").classList.add("hidden");
    $("quad").classList.add("hidden");
    $("quadBar").classList.add("hidden");
    revealView($("splitStage"), anim);
  } else {
    await renderColumns();
    if (rGen !== state.renderGen || state.kind !== "sequence" || state.view !== view) return;
    ui.enterView = false;
    $("quad").classList.add("hidden");
    $("quadBar").classList.add("hidden");
    $("splitStage")?.classList.add("hidden");
    const hasErr = !$("stageEmpty").classList.contains("hidden");
    if (hasErr) {
      $("columns").classList.add("hidden");
      $("pills").classList.add("hidden");
    } else {
      revealView($("columns"), anim);
      $("pills").classList.remove("hidden");
    }
  }
  await renderStrip();
  if (rGen !== state.renderGen || state.kind !== "sequence" || state.view !== view) return;
  updateCtx();
}

function slotOptions(current) {
  const list = state.results
    .map((r, idx) => `<option value="${idx}"${current === idx ? " selected" : ""}>${esc(labelOf(r))}</option>`)
    .join("");
  const empty = current < 0 ? " selected" : "";
  return `<option value="-1"${empty}>（空位）</option>${list}`;
}

function openSlotMenu(colEl, slot) {
  const wasOpen = colEl.classList.contains("menu-open");
  closeSlotMenus();
  closeM3Menu(false);
  if (wasOpen) return;

  colEl.classList.add("menu-open");
  const menu = document.createElement("div");
  menu.className = "slot-menu";
  menu.setAttribute("role", "menu");

  const title = document.createElement("div");
  title.className = "slot-menu-title";
  title.textContent = "选择对比结果";
  menu.appendChild(title);

  state.results.forEach((r, idx) => {
    const usedIn = state.slots.indexOf(idx);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "slot-menu-item";
    btn.innerHTML = `<span>${esc(labelOf(r))}</span>${usedIn >= 0 ? `<span class="tag">槽位 ${usedIn + 1}</span>` : ""}`;
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      closeSlotMenus();
      selectSlotValue(slot, idx);
    });
    menu.appendChild(btn);
  });

  if (state.results.length <= 1) {
    const hint = document.createElement("div");
    hint.className = "slot-menu-hint";
    hint.textContent = "在左侧勾选更多模型并点击「运行检测」，即可展开多列并排对比。";
    menu.appendChild(hint);
  }

  colEl.appendChild(menu);
}

function columnSig(filled) {
  return `${state.seq}|${filled.map((x) => `${x.slot}:${state.results[x.idx].detect}`).join(",")}|${settingsKey()}`;
}

function sidePayload(filled, index) {
  return {
    sequence_dir: state.seq,
    sides: filled.map((x) => {
      const r = state.results[x.idx];
      return { detect_dir: r.detect, evaluate_dir: r.evaluate || null, label: labelOf(r) };
    }),
    index,
    settings: getSettings(),
  };
}

async function fetchFrame(filled, index, abortKey = "frame") {
  const key = `${columnSig(filled)}|${index}`;
  const hit = cacheGet(key);
  if (hit) return hit;
  const data = await apiJson("/api/compare/frame", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(sidePayload(filled, index)),
    abortKey,
    showProgress: abortKey !== null,
  });
  cacheSet(key, data);
  return data;
}

function prefetchNeighbors(filled) {
  if (!filled.length || state.count <= 1) return;
  const targets = [state.index - 1, state.index + 1].filter((i) => i >= 0 && i < state.count);
  if (!targets.length) return;
  const run = () => targets.forEach((i) => fetchFrame(filled, i, null).catch(() => {}));
  if (typeof window.requestIdleCallback === "function") window.requestIdleCallback(run, { timeout: 900 });
  else setTimeout(run, 160);
}

const ICON_EXPAND = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 3H5a2 2 0 0 0-2 2v4M15 3h4a2 2 0 0 1 2 2v4M9 21H5a2 2 0 0 1-2-2v-4M15 21h4a2 2 0 0 0 2-2v-4"/></svg>';

function colHeadHtml(slot, current, side, sideNo) {
  return `
      <div class="col-head">
        <select class="slotPick" data-slot="${slot}" aria-label="选择槽位 ${slot + 1} 对比结果">${slotOptions(current)}</select>
        <span class="f1">${side ? `F1 ${fmt(side.summary?.target_f1)}` : ""}</span>
        ${side ? `<button class="col-zoom-btn" data-zoom-side="${sideNo}" type="button" title="放大 (F)" aria-label="放大第 ${slot + 1} 栏">${ICON_EXPAND}</button>` : ""}
      </div>`;
}

function colFootHtml(side) {
  const s = side.summary || {};
  return `
        <div class="col-foot">
          <span>IoU <span class="hot" data-metric="iou">${fmt(s.iou)}</span></span>
          <span>虚警/帧 <span class="hot" data-metric="fp_per_frame">${fmt(s.fp_per_frame, 2)}</span></span>
          <span>重叠 <span class="hot" data-overlap="1">${esc(side.overlap)}</span> px</span>
        </div>`;
}

function rebuildColumns(bySlot) {
  const cells = [];
  let sideNo = -1;
  for (let slot = 0; slot < SLOT_COUNT; slot++) {
    const side = bySlot.get(slot);
    const current = state.slots[slot] ?? -1;
    if (!side) {
      cells.push(`
        <div class="col col-empty" data-slot="${slot}" title="点击添加对比结果">
          ${colHeadHtml(slot, current, null, -1)}
          <button class="slot-empty" data-slot="${slot}" type="button">
            <span class="slot-plus" aria-hidden="true">+</span>
            <span class="slot-label">添加对比</span>
            <span class="slot-sub">选择已有结果，或在左侧勾选模型运行</span>
          </button>
          <div class="col-foot"></div>
        </div>`);
      continue;
    }
    sideNo += 1;
    cells.push(`
      <div class="col" data-slot="${slot}" data-side="${sideNo}">
        ${colHeadHtml(slot, current, side, sideNo)}
        <div class="col-img">
          <img src="${side.image}" alt="${esc(side.label)}" draggable="false" />
          <span class="xhair-h" aria-hidden="true"></span>
          <span class="xhair-v" aria-hidden="true"></span>
          <svg class="ruler-svg" aria-hidden="true"></svg>
          <span class="ruler-pill" aria-hidden="true"></span>
          <span class="probe-readout" aria-hidden="true"></span>
          <span class="zoom-badge" aria-hidden="true">1.0×</span>
        </div>
        ${colFootHtml(side)}
      </div>`);
  }
  $("columns").innerHTML = cells.join("");

  for (const sel of document.querySelectorAll("#columns .slotPick")) {
    sel.addEventListener("change", (ev) => {
      ev.stopPropagation();
      selectSlotValue(Number(ev.target.dataset.slot), Number(ev.target.value));
    });
    sel.addEventListener("click", (ev) => ev.stopPropagation());
  }
  upgradeAllSelects($("columns"));

  for (const box of document.querySelectorAll("#columns .slot-empty")) {
    box.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const slot = Number(box.dataset.slot);
      const colEl = box.closest(".col-empty");
      if (colEl) openSlotMenu(colEl, slot);
    });
  }
}

async function patchColumns(bySlot, filled) {
  const cols = [...document.querySelectorAll("#columns .col")];
  if (cols.length !== SLOT_COUNT) return false;
  if (cols.filter((c) => c.dataset.side !== undefined).length !== filled.length) return false;

  const jobs = [];
  for (let slot = 0; slot < SLOT_COUNT; slot++) {
    const side = bySlot.get(slot);
    if (!side) continue;
    const col = cols.find((c) => Number(c.dataset.slot) === slot && c.dataset.side !== undefined);
    if (!col) return false;
    const box = col.querySelector(".col-img");
    const img = box?.querySelector("img");
    if (!box || !img) return false;

    if (img.getAttribute("src") !== side.image) {
      const timer = setTimeout(() => box.classList.add("skeleton"), 130);
      jobs.push(
        (async () => {
          const pre = new Image();
          pre.src = side.image;
          try { await pre.decode(); } catch { /* noop */ }
          img.src = side.image;
          img.alt = side.label;
          clearTimeout(timer);
          box.classList.remove("skeleton");
        })()
      );
    }
    const s = side.summary || {};
    const f1 = col.querySelector(".col-head .f1");
    if (f1) f1.textContent = `F1 ${fmt(s.target_f1)}`;
    col.querySelectorAll(".col-foot .hot[data-metric]").forEach((el) => {
      const digits = el.dataset.metric === "fp_per_frame" ? 2 : 3;
      el.textContent = fmt(s[el.dataset.metric], digits);
    });
    const ov = col.querySelector(".col-foot .hot[data-overlap]");
    if (ov) ov.textContent = String(side.overlap);
  }
  await Promise.all(jobs);
  return true;
}

export async function renderColumns() {
  const rGen = state.renderGen;
  const filled = state.slots
    .map((idx, slot) => ({ slot, idx }))
    .filter((x) => x.idx >= 0 && state.results[x.idx]);

  let data = null;
  if (filled.length) {
    try {
      data = await fetchFrame(filled, state.index);
    } catch (err) {
      if (isAbortError(err) || rGen !== state.renderGen || state.kind !== "sequence") return;
      showStageError(err.message, () => render());
      return;
    }
    if (rGen !== state.renderGen || state.kind !== "sequence") return;
    state.count = data.count;
    state.index = data.index;
    frameLabel();
  }

  const bySlot = new Map();
  if (data) filled.forEach((x, k) => bySlot.set(x.slot, data.sides[k]));
  state.sides = [...bySlot.values()];
  $("columns").classList.toggle("pixelated", $("dispPixelated").checked);

  const sig = columnSig(filled);
  const patched = sig === ui.colSig && (await patchColumns(bySlot, filled));
  if (rGen !== state.renderGen || state.kind !== "sequence") return;
  if (!patched) {
    await preloadImages(state.sides.map((s) => s.image));
    if (rGen !== state.renderGen || state.kind !== "sequence") return;
    rebuildColumns(bySlot);
    ui.colSig = sig;
  }

  const hint = $("colHint");
  if (filled.length === 0) {
    hint.classList.remove("hidden");
    hint.textContent = "在左侧勾选模型后点击「运行检测」，或点击空槽位选择已有结果。";
  } else {
    hint.classList.add("hidden");
  }
  renderPills(state.sides);
  renderMetricTable(state.sides);
  markBestColumns(state.sides);
  applyZoom();
  requestAnimationFrame(refreshRulerOverlay);
  prefetchNeighbors(filled);
}

function pillCard(label, value, delta, digits = 3) {
  let tail = "";
  if (delta !== null && delta !== undefined) {
    if (Math.abs(delta) < 1e-9) {
      tail = `<em style="color:var(--on-3);">±0</em>`;
    } else {
      const cls = delta > 0 ? "up" : "down";
      const arrow = delta > 0 ? "↑" : "↓";
      tail = `<em class="${cls}">${arrow}${Math.abs(delta).toFixed(digits)}</em>`;
    }
  }
  return `<div class="pillcard"><span>${label}</span><b>${value}${tail}</b></div>`;
}

function renderPills(sides) {
  const first = sides[0]?.summary || {};
  const last = sides[sides.length - 1]?.summary || {};
  const diff = (key) => {
    if (sides.length < 2) return null;
    const a = first[key];
    const b = last[key];
    return Number.isFinite(a) && Number.isFinite(b) ? b - a : null;
  };
  const host = $("pills");
  if (!sides.length || !sides[0].summary) {
    host.classList.add("hidden");
    return;
  }
  host.classList.remove("hidden");
  host.classList.toggle("has-delta", sides.length >= 2);
  host.innerHTML = [
    pillCard("目标级 F1", fmt(last.target_f1), diff("target_f1"), 3),
    pillCard("区域 IoU", fmt(last.iou), diff("iou"), 3),
    pillCard("每帧虚警", fmt(last.fp_per_frame, 2), diff("fp_per_frame"), 2),
    pillCard("匹配帧", fmt(last.matched, 0), diff("matched"), 0),
  ].join("");
}

function bestIndices(sides, key, better) {
  if (sides.length < 2) return new Set();
  const vals = sides.map((s) => (s && s.summary ? s.summary[key] : null));
  const nums = vals.filter((v) => Number.isFinite(v));
  if (nums.length < 2) return new Set();
  const target = better === "down" ? Math.min(...nums) : Math.max(...nums);
  const out = new Set();
  vals.forEach((v, i) => { if (Number.isFinite(v) && Math.abs(v - target) < 1e-9) out.add(i); });
  return out.size >= nums.length ? new Set() : out;
}

function bestMap(sides) {
  const map = new Map();
  METRIC_ROWS.forEach((r) => map.set(r.key, bestIndices(sides, r.key, r.better)));
  return map;
}

function markBestColumns(sides) {
  document.querySelectorAll("#columns .col[data-side]").forEach((col) => {
    col.querySelectorAll(".is-best").forEach((el) => el.classList.remove("is-best"));
  });
  if (sides.length < 2) return;
  const map = bestMap(sides);
  for (const [key, set] of map) {
    if (!set.size) continue;
    for (const i of set) {
      const col = document.querySelector(`#columns .col[data-side="${i}"]`);
      if (!col) continue;
      const target = key === "target_f1"
        ? col.querySelector(".col-head .f1")
        : col.querySelector(`.col-foot .hot[data-metric="${key}"]`);
      if (target) target.classList.add("is-best");
    }
  }
}

function renderMetricTable(sides) {
  if (!sides.some((s) => s.summary)) {
    $("metricTable").innerHTML = `<tr><td style="color:var(--on-3);">暂无指标</td></tr>`;
    return;
  }
  const base = sides[0]?.summary || {};
  const best = bestMap(sides);
  const head = `<thead><tr><th>指标</th>${sides
    .map((s) => `<th>${esc(s.label)}</th>`)
    .join("")}</tr></thead>`;
  const body = METRIC_ROWS.map((row) => {
    const winners = best.get(row.key);
    const cells = sides.map((side, i) => {
      const v = side.summary ? side.summary[row.key] : null;
      let delta = "";
      if (i > 0 && side.summary) {
        const b = base[row.key];
        if (Number.isFinite(b) && Number.isFinite(v)) {
          const d = v - b;
          if (Math.abs(d) > 1e-9) {
            const good = row.better === "down" ? d < 0 : d > 0;
            delta = `<span class="delta ${good ? "up" : "down"}">${good ? "↑" : "↓"}${Math.abs(d).toFixed(row.digits)}</span>`;
          } else {
            delta = `<span class="delta flat">±0</span>`;
          }
        }
      }
      const hot = winners && winners.has(i) ? " is-best" : "";
      return `<td class="val${hot}">${fmt(v, row.digits)}${delta}</td>`;
    });
    return `<tr><td>${row.label}</td>${cells.join("")}</tr>`;
  }).join("");
  $("metricTable").innerHTML = `${head}<tbody>${body}</tbody>`;
}

export async function renderQuad() {
  const rGen = state.renderGen;
  const idx = state.slots[state.quadSlot] >= 0 ? state.slots[state.quadSlot] : state.slots.find((i) => i >= 0);
  const result = state.results[idx];
  if (!result) return;
  const key = `${result.detect}|${state.index}|${settingsKey()}`;
  let data = state.quadCache.get(key);
  if (!data) {
    try {
      data = await apiJson("/api/browser/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sequence_dir: state.seq,
          detect_dir: result.detect,
          track_dir: result.track || null,
          evaluate_dir: result.evaluate || null,
          index: state.index,
          settings: getSettings(),
        }),
        abortKey: "frame",
      });
    } catch (err) {
      if (isAbortError(err) || rGen !== state.renderGen || state.kind !== "sequence") return;
      showStageError(err.message, () => render());
      return;
    }
    if (rGen !== state.renderGen || state.kind !== "sequence") return;
    state.quadCache.set(key, data);
    if (state.quadCache.size > 60) state.quadCache.clear();
  }
  // 在显隐切换前先把 4 张面板解码完毕，避免首帧黑块后闪出图片
  const decodeUrls = data.panels.filter((src, i) => !(i === 1 && data.index === 0));
  await preloadImages(decodeUrls);
  if (rGen !== state.renderGen || state.kind !== "sequence") return;

  state.count = data.count;
  state.index = data.index;
  frameLabel();

  const panels = [
    ["1 · 增强 SAR 原图", "ENHANCED"],
    ["2 · 时序差分", data.index === 0 ? "首帧无历史" : "TEMP-DIFF"],
    ["3 · 检测与轨迹", "TRACKING"],
    ["4 · 质心 4× 放大", "ROI ×4"],
  ];
  $("quad").innerHTML = data.panels
    .map((src, i) => {
      const blank = i === 1 && data.index === 0;
      const body = blank
        ? `<div class="tile-empty">首帧无历史参考帧<br />切到第 2 帧后可见</div>`
        : `<img src="${src}" alt="" />`;
      return `
      <figure>
        <figcaption><span>${panels[i][0]}</span><span>${panels[i][1]}</span></figcaption>
        <div class="col-img">${body}</div>
      </figure>`;
    })
    .join("");
  $("quad").classList.toggle("pixelated", $("dispPixelated").checked);

  const sel = $("quadSource");
  sel.innerHTML = state.slots
    .map((slotIdx, i) => `<option value="${i}"${i === state.quadSlot ? " selected" : ""}>${esc(labelOf(state.results[slotIdx]))}</option>`)
    .join("");
  sel.classList.toggle("hidden", state.slots.length < 2);
  syncM3Select(sel);
}

export async function renderStrip() {
  const rGen = state.renderGen;
  if (state.kind === "video" || !state.results.length) {
    $("strip").classList.add("hidden");
    return;
  }
  const result = state.results[state.slots.find((i) => i >= 0)];
  const key = `${state.seq}|${result?.detect || ""}|${settingsKey()}`;
  if (state.stripKey !== key || !state.strip) {
    try {
      const stripData = await apiJson("/api/browser/strip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sequence_dir: state.seq,
          detect_dir: result?.detect || null,
          settings: getSettings(),
          width: 96,
        }),
        abortKey: "strip",
      });
      if (rGen !== state.renderGen || state.kind !== "sequence") return;
      state.strip = stripData;
      state.stripKey = key;
    } catch (err) {
      if (isAbortError(err) || rGen !== state.renderGen || state.kind !== "sequence") return;
      $("strip").classList.add("hidden");
      return;
    }
  }
  if (rGen !== state.renderGen || state.kind !== "sequence") return;
  const host = $("strip");
  host.classList.remove("hidden");
  if (_renderedStripKey !== key) {
    const statuses = Array.isArray(state.strip.frame_status) ? state.strip.frame_status : [];
    const STATUS_TEXT = { ok: "命中", missed: "漏检", fp_high: "虚警偏高", unknown: "" };
    host.innerHTML = state.strip.thumbs
      .map((src, i) => {
        const st = statuses[i] || "";
        const note = STATUS_TEXT[st] ? ` · ${STATUS_TEXT[st]}` : "";
        const heat = st && st !== "unknown" ? `<span class="heat ${st}" aria-hidden="true"></span>` : "";
        return `<button data-frame="${i}" class="${i === state.index ? "on" : ""}" title="第 ${i + 1} 帧${note}">
          <img src="${src}" alt="" /><i>${i + 1}</i>${heat}</button>`;
      })
      .join("");
    for (const btn of host.querySelectorAll("button")) {
      btn.addEventListener("click", () => gotoFrame(Number(btn.dataset.frame)));
    }
    _renderedStripKey = key;
  }
  markStrip();
}

export function markStrip() {
  const host = $("strip");
  if (!host || host.classList.contains("hidden")) return;
  host.querySelectorAll("button").forEach((b, i) => b.classList.toggle("on", i === state.index));
  const active = host.querySelector("button.on");
  if (active) active.scrollIntoView({ block: "nearest", inline: "nearest" });
}

export async function gotoFrame(idx) {
  if (!state.count) return;
  const target = Math.max(0, Math.min(state.count - 1, Number(idx) || 0));
  if (target === state.index && state.sides.length) return;
  state.index = target;
  await render();
  if (ui.lightbox.open) paintLightbox();
}

export function togglePlayback() {
  if (state.playing) {
    stopPlayback();
    return;
  }
  if (!state.count || state.count < 2 || !state.results.length) return;
  state.playing = true;
  setPlayState(true);
  const tick = async () => {
    if (!state.playing) return;
    const next = (state.index + 1) % state.count;
    await gotoFrame(next);
    if (!state.playing) return;
    const fps = Math.max(1, Number($("fps")?.value) || 8);
    state.timer = setTimeout(tick, Math.round(1000 / fps));
  };
  const fps = Math.max(1, Number($("fps")?.value) || 8);
  state.timer = setTimeout(tick, Math.round(1000 / fps));
}

export function closeSheet() {
  if ($("metricSheet").classList.contains("hidden")) return;
  $("metricSheet").classList.add("hidden");
  $("btnAllMetrics").focus();
}

/* ---------------------------------------------------------- 工作区模式切换（基准看板 <-> 影像对比） */
export function setKind(kind) {
  state.seqGen += 1;
  state.renderGen += 1;
  abortRequests(["seq", "meta", "frame", "strip", "probe"]);
  ui.enterView = true;
  state.kind = kind === "sequence" ? "sequence" : "benchmark";
  [...$("kindSeg").children].forEach((b) => b.classList.toggle("on", b.dataset.kind === state.kind));
  requestAnimationFrame(() => syncSegIndicator($("kindSeg")));
  $("benchmarkPane").classList.toggle("hidden", state.kind !== "benchmark");
  $("seqPane").classList.toggle("hidden", state.kind !== "sequence");
  $("btnRun").textContent = state.kind === "benchmark" ? "运行基准" : "运行因果检测";

  if (state.kind === "benchmark") {
    stopPlayback();
    ["stageEmpty", "columns", "quad", "quadBar", "colHint", "pills", "strip", "splitStage"].forEach(
      (id) => $(id)?.classList.add("hidden")
    );
    setV2Mode(true);
    revealView($("v2Panel"), true);
    ui.enterView = false;
  } else {
    setV2Mode(false);
    if (state.results.length && state.seq) {
      frameLabel();
      render();
    } else if (state.seq) {
      loadSequence(state.seq);
    } else {
      reloadSequences();
    }
  }
  updateCtx();
}

export async function jumpToSequence(seqDir, detectorName = "") {
  if (!seqDir) {
    setKind("sequence");
    return;
  }
  state.seqGen += 1;
  state.renderGen += 1;
  abortRequests(["sequences", "seq", "meta", "frame", "strip", "probe"]);
  ui.enterView = true;
  state.kind = "sequence";
  [...$("kindSeg").children].forEach((b) => b.classList.toggle("on", b.dataset.kind === "sequence"));
  requestAnimationFrame(() => syncSegIndicator($("kindSeg")));
  $("benchmarkPane").classList.add("hidden");
  $("seqPane").classList.remove("hidden");
  $("btnRun").textContent = "运行因果检测";
  setV2Mode(false);

  if (detectorName) {
    const btn = document.querySelector(`#methodList button[data-method="${detectorName}"]`);
    if (btn && !state.detectors.has(detectorName)) {
      state.detectors.add(detectorName);
      btn.classList.add("on");
    }
  }

  const sel = $("seqSelect");
  if (sel) {
    if (![...sel.options].some((o) => o.value === seqDir)) {
      const opt = document.createElement("option");
      opt.value = seqDir;
      opt.textContent = seqDir.split(/[\\/]/).filter(Boolean).slice(-2).join("/");
      opt.dataset.sub = seqDir;
      opt.title = seqDir;
      sel.appendChild(opt);
    }
    sel.value = seqDir;
    syncM3Select(sel);
  }
  if ($("seqPath")) $("seqPath").value = seqDir;

  await loadSequence(seqDir);
  if (state.kind !== "sequence") return;
  if (detectorName && state.results.length) {
    const idx = state.results.findIndex((r) => r.method === detectorName);
    if (idx >= 0 && state.slots[0] !== idx) {
      const rest = state.slots.filter((i) => i >= 0 && i !== idx);
      state.slots = padSlots([idx, ...rest]);
      await render();
    }
  }
}

/* ---------------------------------------------------------- T04 左侧栏收折 */
export function setRailCollapsed(on, persist = true) {
  const app = document.querySelector(".app");
  if (!app) return;
  const collapsed = Boolean(on);
  if (persist) {
    app.classList.add("rail-animating");
    clearTimeout(_railAnimTimer);
    _railAnimTimer = setTimeout(() => {
      app.classList.remove("rail-animating");
      syncSegIndicators();
      if (ui.ruler) refreshRulerOverlay();
    }, 240);
  }
  app.classList.toggle("rail-collapsed", collapsed);
  const btn = $("btnRailToggle");
  if (btn) btn.setAttribute("aria-expanded", String(!collapsed));
  if (persist) {
    writePrefs({ railCollapsed: collapsed });
    requestAnimationFrame(syncSegIndicators);
  }
}

export function toggleRail() {
  const app = document.querySelector(".app");
  setRailCollapsed(!app.classList.contains("rail-collapsed"));
}

/* ---------------------------------------------------------- T05 暗房模式 */
export function applyTheme(theme, persist = true) {
  ui.theme = theme === "dark" ? "dark" : "light";
  if (ui.theme === "dark") document.documentElement.setAttribute("data-theme", "dark");
  else document.documentElement.removeAttribute("data-theme");
  const icon = $("themeIcon");
  if (icon) icon.innerHTML = ui.theme === "dark" ? ICON_SUN : ICON_MOON;
  const btn = $("btnTheme");
  if (btn) btn.title = ui.theme === "dark" ? "切换到浅色模式 (T)" : "切换暗房模式 (T)";
  if (persist) writePrefs({ theme: ui.theme });
  requestAnimationFrame(syncSegIndicators);
}

export function toggleTheme() {
  const next = ui.theme === "dark" ? "light" : "dark";
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!document.startViewTransition || reduce) {
    document.documentElement.classList.add("theme-fade");
    applyTheme(next);
    clearTimeout(_themeFadeTimer);
    _themeFadeTimer = setTimeout(() => document.documentElement.classList.remove("theme-fade"), 260);
    return;
  }
  const rect = $("btnTheme")?.getBoundingClientRect();
  const x = rect ? rect.left + rect.width / 2 : window.innerWidth - 36;
  const y = rect ? rect.top + rect.height / 2 : 32;
  const r = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
  const vt = document.startViewTransition(() => applyTheme(next));
  vt.ready.then(() => {
    document.documentElement.animate(
      { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${r}px at ${x}px ${y}px)`] },
      { duration: 380, easing: "cubic-bezier(0.2, 0, 0, 1)", pseudoElement: "::view-transition-new(root)" }
    );
  }).catch(() => {});
}

/* ---------------------------------------------------------- T01 同步缩放与惯性平移 */
function zoomTransform() {
  const { s, tx, ty } = ui.zoom;
  return `translate(${(tx * 100).toFixed(4)}%, ${(ty * 100).toFixed(4)}%) scale(${s.toFixed(4)})`;
}

export function applyZoom() {
  const cols = $("columns");
  if (!cols) return;
  const t = zoomTransform();
  cols.querySelectorAll(".col-img img").forEach((img) => { img.style.transform = t; });
  const label = `${ui.zoom.s.toFixed(1)}×`;
  const show = ui.zoom.s > 1.001;
  cols.querySelectorAll(".zoom-badge").forEach((b) => {
    if (b.textContent !== label) b.textContent = label;
    b.classList.toggle("show", show);
  });
  if (ui.ruler) refreshRulerOverlay();
}

function scheduleZoomPaint() {
  if (_zoomRaf) return;
  _zoomRaf = requestAnimationFrame(() => {
    _zoomRaf = 0;
    applyZoom();
  });
}

function clampPan() {
  const half = Math.max(0, (ui.zoom.s - 1) / 2);
  ui.zoom.tx = Math.max(-half, Math.min(half, ui.zoom.tx));
  ui.zoom.ty = Math.max(-half, Math.min(half, ui.zoom.ty));
}

function stopPanInertia() {
  if (ui.panInertiaRaf) {
    cancelAnimationFrame(ui.panInertiaRaf);
    ui.panInertiaRaf = 0;
  }
}

export function setZoom(nextScale, fx, fy, immediate = true) {
  stopPanInertia();
  const s0 = ui.zoom.s;
  const s1 = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, nextScale));
  if (Math.abs(s1 - s0) < 1e-6) return;
  ui.zoom.tx += (fx - 0.5) * (s0 - s1);
  ui.zoom.ty += (fy - 0.5) * (s0 - s1);
  ui.zoom.s = s1;
  if (s1 <= ZOOM_MIN + 1e-4) {
    ui.zoom.tx = 0;
    ui.zoom.ty = 0;
  }
  clampPan();
  if (immediate) applyZoom();
  else scheduleZoomPaint();
}

export function resetZoom() {
  stopPanInertia();
  if (_zoomRaf) {
    cancelAnimationFrame(_zoomRaf);
    _zoomRaf = 0;
  }
  ui.zoom = { s: 1, tx: 0, ty: 0 };
  applyZoom();
}

export function onColumnsWheel(ev) {
  if (state.view !== "compare" || !state.results.length) return;
  const box = ev.target.closest(".col-img");
  if (!box) return;
  ev.preventDefault();
  const r = box.getBoundingClientRect();
  if (!r.width || !r.height) return;
  const fx = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width));
  const fy = Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height));
  const cols = $("columns");
  cols.classList.add("zooming");
  setZoom(ui.zoom.s * Math.exp(-ev.deltaY * 0.0016), fx, fy, false);
  clearTimeout(onColumnsWheel._timer);
  onColumnsWheel._timer = setTimeout(() => cols.classList.remove("zooming"), 140);
}

export function onColumnsPointerDown(ev) {
  if (state.view !== "compare") return false;
  if (ui.zoom.s <= ZOOM_MIN + 1e-3 || ev.button !== 0) return false;
  const box = ev.target.closest(".col-img");
  if (!box) return false;
  stopPanInertia();
  const r = box.getBoundingClientRect();
  ui.panning = true;
  ui.panStart = {
    x: ev.clientX,
    y: ev.clientY,
    tx: ui.zoom.tx,
    ty: ui.zoom.ty,
    w: r.width,
    h: r.height,
    lastX: ev.clientX,
    lastY: ev.clientY,
    lastT: performance.now(),
    vx: 0,
    vy: 0,
  };
  box.classList.add("panning");
  try { box.setPointerCapture(ev.pointerId); } catch { /* noop */ }
  $("columns").classList.add("zooming");
  ev.preventDefault();
  return true;
}

export function onColumnsPointerMove(ev) {
  if (!ui.panning || !ui.panStart) return false;
  const st = ui.panStart;
  if (!st.w || !st.h) return true;
  const now = performance.now();
  const dt = Math.max(4, now - st.lastT);
  const dxFrac = (ev.clientX - st.lastX) / st.w;
  const dyFrac = (ev.clientY - st.lastY) / st.h;
  st.vx = st.vx * 0.55 + (dxFrac / dt) * 16 * 0.45;
  st.vy = st.vy * 0.55 + (dyFrac / dt) * 16 * 0.45;
  st.lastX = ev.clientX;
  st.lastY = ev.clientY;
  st.lastT = now;
  ui.zoom.tx = st.tx + (ev.clientX - st.x) / st.w;
  ui.zoom.ty = st.ty + (ev.clientY - st.y) / st.h;
  clampPan();
  scheduleZoomPaint();
  return true;
}

export function onColumnsPointerUp() {
  if (!ui.panning) return;
  const st = ui.panStart;
  ui.panning = false;
  ui.panStart = null;
  document.querySelectorAll("#columns .col-img.panning").forEach((b) => b.classList.remove("panning"));
  const cols = $("columns");
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (st && !reduce && Math.hypot(st.vx, st.vy) > 0.0025) {
    let vx = st.vx;
    let vy = st.vy;
    const coast = () => {
      vx *= 0.88;
      vy *= 0.88;
      if (Math.hypot(vx, vy) < 0.0005) {
        ui.panInertiaRaf = 0;
        cols.classList.remove("zooming");
        return;
      }
      ui.zoom.tx += vx;
      ui.zoom.ty += vy;
      clampPan();
      applyZoom();
      ui.panInertiaRaf = requestAnimationFrame(coast);
    };
    ui.panInertiaRaf = requestAnimationFrame(coast);
  } else {
    cols.classList.remove("zooming");
  }
}

/* ---------------------------------------------------------- T03 原图预览 + FLIP 灯箱 */
function peekBadge(show) {
  let el = $("peekBadge");
  if (!el) {
    el = document.createElement("div");
    el.id = "peekBadge";
    el.className = "peek-badge hidden";
    el.style.top = "58px";
    el.textContent = "原图预览中";
    (document.querySelector(".stage") || document.body).appendChild(el);
  }
  el.classList.toggle("hidden", !show);
}

export async function setPeek(on) {
  const truth = $("dispTruth");
  const pred = $("dispPred");
  if (!truth || !pred) return;
  if (on) {
    if (ui.peekPrev) return;
    ui.peekPrev = { truth: truth.checked, pred: pred.checked };
    if (!truth.checked && !pred.checked) return;
    truth.checked = false;
    pred.checked = false;
    peekBadge(true);
  } else {
    if (!ui.peekPrev) { peekBadge(false); return; }
    truth.checked = ui.peekPrev.truth;
    pred.checked = ui.peekPrev.pred;
    ui.peekPrev = null;
    peekBadge(false);
  }
  if (!state.results.length) return;
  if (state.view === "split") await renderSplit();
  else await render();
}

export function lightboxSides() {
  return state.sides.filter((s) => s && s.image);
}

function sourceCardImg(idx) {
  return document.querySelector(`#columns .col[data-side="${idx}"] .col-img img`);
}

function renderLightboxBar() {
  const bar = $("lightboxBar");
  const sides = lightboxSides();
  bar.innerHTML = sides
    .map((s, i) => `<button class="lightbox-pill${i === ui.lightbox.idx ? " on" : ""}" data-lb="${i}" type="button">${i + 1} · ${esc(s.label)}</button>`)
    .join("") + `<button class="lightbox-pill" data-lb-close="1" type="button">关闭 Esc</button>`;
  bar.querySelectorAll("[data-lb]").forEach((b) => {
    b.addEventListener("click", () => {
      ui.lightbox.idx = Number(b.dataset.lb);
      renderLightboxBar();
      paintLightbox();
    });
  });
  const closer = bar.querySelector("[data-lb-close]");
  if (closer) closer.addEventListener("click", closeLightbox);
}

export function paintLightbox() {
  const sides = lightboxSides();
  const cur = sides[ui.lightbox.idx];
  if (!cur) return;
  $("lightboxImg").src = cur.image;
  $("lightboxImg").alt = cur.label;
  $("lightboxCap").textContent = `${cur.label} · 帧 ${state.index + 1} / ${state.count}`;
}

export function openLightbox(idx = 0, sourceEl = null) {
  const sides = lightboxSides();
  if (!sides.length) return;
  const targetIdx = Math.max(0, Math.min(sides.length - 1, idx));
  const originImg = sourceEl || sourceCardImg(targetIdx);
  const fromRect = originImg ? originImg.getBoundingClientRect() : null;

  if (!ui.lightbox.open) {
    ui.lightbox.returnFocus = document.activeElement;
  }
  ui.lightbox.open = true;
  ui.lightbox.idx = targetIdx;
  ui.lightbox.sourceEl = originImg || null;

  const box = $("lightbox");
  box.classList.remove("hidden", "is-closing");
  renderLightboxBar();
  paintLightbox();

  const lbImg = $("lightboxImg");
  const activeBtn = $("lightboxBar")?.querySelector(".lightbox-pill.on");
  (activeBtn || box).focus({ preventScroll: true });

  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!reduce && fromRect && fromRect.width > 8 && fromRect.height > 8) {
    requestAnimationFrame(() => {
      const toRect = lbImg.getBoundingClientRect();
      if (!toRect.width || !toRect.height) return;
      const dx = (fromRect.left + fromRect.width / 2) - (toRect.left + toRect.width / 2);
      const dy = (fromRect.top + fromRect.height / 2) - (toRect.top + toRect.height / 2);
      const sx = fromRect.width / toRect.width;
      const sy = fromRect.height / toRect.height;
      lbImg.animate(
        [
          { transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})`, opacity: 0.72 },
          { transform: "none", opacity: 1 },
        ],
        { duration: 260, easing: "cubic-bezier(0.2, 0, 0, 1)" }
      );
      box.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 200, easing: "cubic-bezier(0.2, 0, 0, 1)" });
    });
  }
}

export function closeLightbox() {
  if (!ui.lightbox.open) return;
  ui.lightbox.open = false;
  const box = $("lightbox");
  const lbImg = $("lightboxImg");
  const targetImg = sourceCardImg(ui.lightbox.idx) || ui.lightbox.sourceEl;
  const toRect = targetImg ? targetImg.getBoundingClientRect() : null;
  const fromRect = lbImg ? lbImg.getBoundingClientRect() : null;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const finish = () => {
    box.classList.add("hidden");
    box.classList.remove("is-closing");
    const ret = ui.lightbox.returnFocus;
    ui.lightbox.returnFocus = null;
    ui.lightbox.sourceEl = null;
    if (ret && typeof ret.focus === "function" && ret.isConnected) {
      ret.focus({ preventScroll: true });
    }
  };

  if (!reduce && toRect && fromRect && toRect.width > 8 && toRect.height > 8 && fromRect.width > 8) {
    box.classList.add("is-closing");
    const dx = (toRect.left + toRect.width / 2) - (fromRect.left + fromRect.width / 2);
    const dy = (toRect.top + toRect.height / 2) - (fromRect.top + fromRect.height / 2);
    const sx = toRect.width / fromRect.width;
    const sy = toRect.height / fromRect.height;
    const anim = lbImg.animate(
      [
        { transform: "none", opacity: 1 },
        { transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})`, opacity: 0.25 },
      ],
      { duration: 200, easing: "cubic-bezier(0.2, 0, 0, 1)" }
    );
    anim.onfinish = finish;
    anim.oncancel = finish;
  } else {
    finish();
  }
}

export function toggleKbdHelp(force) {
  const box = $("kbdHelp");
  const show = force === undefined ? box.classList.contains("hidden") : force;
  if (show) {
    ui.kbdReturnFocus = document.activeElement;
    box.classList.remove("hidden");
    box.focus({ preventScroll: true });
  } else {
    box.classList.add("hidden");
    const ret = ui.kbdReturnFocus;
    ui.kbdReturnFocus = null;
    if (ret && typeof ret.focus === "function" && ret.isConnected) {
      ret.focus({ preventScroll: true });
    }
  }
}

/* ---------------------------------------------------------- T07 胶片条拖拽擦洗 */
export function bindStripScrub() {
  const strip = $("strip");
  if (!strip) return;
  const frameUnder = (x, y) => {
    const el = document.elementFromPoint(x, y);
    const btn = el && el.closest ? el.closest("button[data-frame]") : null;
    return btn ? Number(btn.dataset.frame) : null;
  };
  strip.addEventListener("pointerdown", (ev) => {
    const btn = ev.target.closest && ev.target.closest("button[data-frame]");
    if (!btn) return;
    ui.stripDrag = true;
    try { strip.setPointerCapture(ev.pointerId); } catch { /* noop */ }
    stopPlayback();
    gotoFrame(Number(btn.dataset.frame));
    ev.preventDefault();
  });
  strip.addEventListener("pointermove", (ev) => {
    if (!ui.stripDrag) return;
    const f = frameUnder(ev.clientX, ev.clientY);
    if (f !== null && f !== state.index) gotoFrame(f);
  });
  const stop = () => { ui.stripDrag = false; };
  strip.addEventListener("pointerup", stop);
  strip.addEventListener("pointercancel", stop);
  window.addEventListener("pointerup", stop);
}

/* ---------------------------------------------------------- T08 复制与出图 */
function flashCopied(btn) {
  if (!btn) return;
  const old = btn.textContent;
  btn.classList.add("copied");
  btn.textContent = "已复制 ✓";
  clearTimeout(btn._copyTimer);
  btn._copyTimer = setTimeout(() => {
    btn.classList.remove("copied");
    btn.textContent = old;
  }, 1400);
}

export function copyText(text, btn) {
  const done = () => flashCopied(btn);
  const fallback = () => {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch { /* noop */ }
    ta.remove();
    done();
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(fallback);
  } else {
    fallback();
  }
}

export function metricsMarkdown() {
  const sides = state.sides;
  if (!sides.length) return "";
  const head = `| 指标 | ${sides.map((s) => s.label).join(" | ")} |`;
  const sep = `| --- | ${sides.map(() => "---:").join(" | ")} |`;
  const body = METRIC_ROWS
    .map((r) => `| ${r.label} | ${sides.map((s) => fmt(s.summary ? s.summary[r.key] : null, r.digits)).join(" | ")} |`)
    .join("\n");
  return `${head}\n${sep}\n${body}`;
}

export function metricsCsv() {
  const sides = state.sides;
  const quote = (v) => {
    const t = String(v ?? "");
    return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t;
  };
  const lines = [["metric", ...sides.map((s) => quote(s.label))].join(",")];
  METRIC_ROWS.forEach((r) => {
    const cells = sides.map((s) => {
      const v = s.summary ? s.summary[r.key] : null;
      return Number.isFinite(v) ? v : "";
    });
    lines.push([quote(r.key), ...cells].join(","));
  });
  return lines.join("\n");
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("图片无法解码"));
    img.src = src;
  });
}

function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export async function exportComparePng() {
  const sides = state.sides.filter((s) => s && s.image);
  if (!sides.length) return;
  const btn = $("btnExportPng");
  const old = btn.textContent;
  btn.disabled = true;
  btn.textContent = "渲染中…";
  try {
    const imgs = await Promise.all(sides.map((s) => loadImage(s.image)));
    const pad = 26, gap = 18, titleH = 52, labelH = 30, metaH = 30;
    const cellW = Math.max(...imgs.map((i) => i.naturalWidth));
    const cellH = Math.max(...imgs.map((i) => i.naturalHeight));
    const w = pad * 2 + cellW * imgs.length + gap * (imgs.length - 1);
    const h = pad * 2 + titleH + labelH + cellH + metaH;
    const ratio = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
    const cv = document.createElement("canvas");
    cv.width = Math.round(w * ratio);
    cv.height = Math.round(h * ratio);
    const g = cv.getContext("2d");
    g.scale(ratio, ratio);

    g.fillStyle = "#0f1216";
    g.fillRect(0, 0, w, h);

    const seqName = (state.seq || "").split(/[\\/]/).filter(Boolean).pop() || "序列";
    g.fillStyle = "#eef1f5";
    g.font = "600 17px system-ui, -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif";
    g.textBaseline = "top";
    g.fillText(`${seqName} · 帧 ${state.index + 1} / ${state.count}`, pad, pad);
    g.fillStyle = "#9aa3ad";
    g.font = "12px system-ui, -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif";
    g.fillText(`Ka 视频 SAR 阴影对比 · ${new Date().toLocaleString("zh-CN")}`, pad, pad + 24);

    const legend = [["真值轮廓", "#40eb78"], ["预测轮廓", "#ff5c5c"]];
    let lx = w - pad;
    g.font = "12px system-ui, -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif";
    [...legend].reverse().forEach(([text, color]) => {
      const tw = g.measureText(text).width;
      g.fillStyle = "#cfd5dc";
      g.fillText(text, lx - tw, pad + 6);
      lx -= tw + 8;
      g.fillStyle = color;
      g.fillRect(lx - 9, pad + 8, 9, 9);
      lx -= 22;
    });

    const top = pad + titleH;
    imgs.forEach((img, i) => {
      const x = pad + i * (cellW + gap);
      g.fillStyle = "#0b0d10";
      g.fillRect(x, top, cellW, cellH);
      const scale = Math.min(cellW / img.naturalWidth, cellH / img.naturalHeight);
      const dw = img.naturalWidth * scale;
      const dh = img.naturalHeight * scale;
      g.drawImage(img, x + (cellW - dw) / 2, top + (cellH - dh) / 2, dw, dh);

      const s = sides[i].summary || {};
      g.fillStyle = "#eef1f5";
      g.font = "600 13px system-ui, -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif";
      g.fillText(`${i + 1} · ${sides[i].label}`, x, top - labelH + 8);
      g.fillStyle = "#9aa3ad";
      g.font = "12px system-ui, -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif";
      const line = `F1 ${fmt(s.target_f1)} · IoU ${fmt(s.iou)} · 虚警/帧 ${fmt(s.fp_per_frame, 2)}`;
      g.fillText(line, x, top + cellH + 8);
    });

    const blob = await new Promise((resolve) => cv.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("PNG 生成失败");
    saveBlob(blob, `sar-compare-${state.index + 1}.png`);
  } catch {
    btn.textContent = "导出失败";
    setTimeout(() => { btn.textContent = old; }, 1600);
    return;
  } finally {
    btn.disabled = false;
  }
  btn.textContent = old;
}

/* ---------------------------------------------------------- T11 卷帘对比（带阻尼惯性与百分比浮标） */
function ensureSplitStage() {
  let host = $("splitStage");
  if (!host) {
    host = document.createElement("div");
    host.id = "splitStage";
    host.className = "split-stage hidden";
    host.style.margin = "0 0 10px";
    const anchor = $("colHint");
    anchor.parentNode.insertBefore(host, anchor);
  }
  return host;
}

function bindSplitDrag(host) {
  const divider = host.querySelector(".split-divider");
  const pct = host.querySelector(".split-pct");
  if (!divider) return;
  let splitInertiaRaf = 0;

  const apply = () => {
    const pctNum = Math.round(ui.split * 100);
    host.style.setProperty("--split", `${(ui.split * 100).toFixed(2)}%`);
    if (pct) pct.textContent = `${pctNum}% | ${100 - pctNum}%`;
  };
  apply();

  const stopInertia = () => {
    if (splitInertiaRaf) {
      cancelAnimationFrame(splitInertiaRaf);
      splitInertiaRaf = 0;
    }
  };

  const flashSliding = () => {
    host.classList.add("is-sliding");
    clearTimeout(_splitFadeTimer);
    _splitFadeTimer = setTimeout(() => host.classList.remove("is-sliding"), 650);
  };

  divider.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    stopInertia();
    host.classList.add("is-sliding");
    clearTimeout(_splitFadeTimer);
    try { divider.setPointerCapture(ev.pointerId); } catch { /* noop */ }
    let lastX = ev.clientX;
    let lastT = performance.now();
    let vx = 0;

    const move = (e) => {
      const r = host.getBoundingClientRect();
      if (!r.width) return;
      const now = performance.now();
      const dt = Math.max(4, now - lastT);
      const next = Math.max(0.02, Math.min(0.98, (e.clientX - r.left) / r.width));
      vx = vx * 0.5 + ((next - ui.split) / dt) * 16 * 0.5;
      lastX = e.clientX;
      lastT = now;
      ui.split = next;
      apply();
    };
    const up = () => {
      divider.removeEventListener("pointermove", move);
      divider.removeEventListener("pointerup", up);
      try { divider.releasePointerCapture(ev.pointerId); } catch { /* noop */ }
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (!reduce && Math.abs(vx) > 0.002) {
        const coast = () => {
          vx *= 0.85;
          if (Math.abs(vx) < 0.0004) {
            splitInertiaRaf = 0;
            flashSliding();
            return;
          }
          ui.split = Math.max(0.02, Math.min(0.98, ui.split + vx));
          apply();
          splitInertiaRaf = requestAnimationFrame(coast);
        };
        splitInertiaRaf = requestAnimationFrame(coast);
      } else {
        flashSliding();
      }
    };
    divider.addEventListener("pointermove", move);
    divider.addEventListener("pointerup", up);
  });

  divider.addEventListener("keydown", (ev) => {
    const step = ev.shiftKey ? 0.1 : 0.02;
    if (ev.key === "ArrowLeft") ui.split = Math.max(0.02, ui.split - step);
    else if (ev.key === "ArrowRight") ui.split = Math.min(0.98, ui.split + step);
    else if (ev.key === "Home") ui.split = 0.02;
    else if (ev.key === "End") ui.split = 0.98;
    else return;
    ev.preventDefault();
    stopInertia();
    apply();
    flashSliding();
  });
}

export async function renderSplit() {
  const rGen = state.renderGen;
  const filled = state.slots
    .map((idx, slot) => ({ slot, idx }))
    .filter((x) => x.idx >= 0 && state.results[x.idx]);
  const host = ensureSplitStage();

  if (!filled.length) {
    host.innerHTML = `<span class="lbl" style="color:#9aa3ad;">先在左侧勾选结果，再切到卷帘对比。</span>`;
    return;
  }
  let data;
  try {
    data = await fetchFrame(filled, state.index);
  } catch (err) {
    if (isAbortError(err) || rGen !== state.renderGen || state.kind !== "sequence") return;
    host.innerHTML = `<span class="lbl" style="color:#ff8a80;">${esc(err.message)}</span>`;
    return;
  }
  if (rGen !== state.renderGen || state.kind !== "sequence") return;
  state.count = data.count;
  state.index = data.index;
  frameLabel();
  state.sides = data.sides;

  const top = data.sides[0];
  const bottom = data.sides[1] || data.sides[0];
  await preloadImages([top.image, bottom.image]);
  if (rGen !== state.renderGen || state.kind !== "sequence") return;
  const rightTag = data.sides.length > 1 ? bottom.label : "仅 1 个结果 · 左右相同";
  host.innerHTML = `
    <img class="split-top" src="${top.image}" alt="${esc(top.label)}" draggable="false" />
    <img class="split-bottom" src="${bottom.image}" alt="${esc(bottom.label)}" draggable="false" />
    <span class="split-tag left">${esc(top.label)}</span>
    <span class="split-tag right">${esc(rightTag)}</span>
    <div class="split-divider" role="separator" aria-orientation="vertical" aria-label="卷帘分隔线（可拖动，方向键微调）" tabindex="0"></div>
    <span class="split-pct" aria-hidden="true"></span>`;
  host.style.setProperty("--split", `${(ui.split * 100).toFixed(2)}%`);
  host.classList.toggle("pixelated", $("dispPixelated").checked);
  bindSplitDrag(host);
  renderPills(state.sides);
  renderMetricTable(state.sides);
  prefetchNeighbors(filled);
}
