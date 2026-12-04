/* Ka-band video SAR v2.0 workbench — ES Module entrypoint. */
import {
  $, state, ui, esc, setBadge, stopPlayback, getSettings,
  readPrefs, savePrefs, PREF_FIELDS, padSlots, SLOT_COUNT,
} from "./js/store.js";
import { apiJson, streamJob } from "./js/api.js";
import { upgradeAllSelects, syncM3Select, closeM3Menu, installSegIndicators, syncSegIndicators } from "./js/m3-select.js";
import {
  reloadSequences, loadSequence, refreshMeta, render, renderQuad,
  clearFrameCaches, showStageError, updateCtx, closeSlotMenus, closeSheet,
  setKind, jumpToSequence, setRailCollapsed, toggleRail, applyTheme, toggleTheme,
  applyZoom, resetZoom, onColumnsWheel, onColumnsPointerDown, onColumnsPointerMove, onColumnsPointerUp,
  openLightbox, closeLightbox, toggleKbdHelp, bindStripScrub, exportComparePng,
  copyText, metricsMarkdown, metricsCsv, gotoFrame, togglePlayback,
} from "./js/viewer.js";
import {
  syncCrosshair, clearCrosshair, toggleRuler,
  onRulerPointerDown, onRulerPointerMove, onRulerPointerUp,
} from "./js/probe.js";
import { v2ModeChanged, loadV2Runs, loadV2Run, runV2Benchmark } from "./js/v2.js";
import { bindKeyboard } from "./js/keyboard.js";

function applyPrefs() {
  const p = readPrefs();
  PREF_FIELDS.forEach((id) => {
    if (p[id] === undefined) return;
    const el = $(id);
    if (!el) return;
    if (el.type === "checkbox") el.checked = Boolean(p[id]);
    else if ([...el.options].some((o) => o.value === p[id])) el.value = p[id];
  });
  if (p.fps && [...$("fps").options].some((o) => o.value === p.fps)) $("fps").value = p.fps;
  syncM3Select($("dispMode"));
  syncM3Select($("dispCmap"));
  syncM3Select($("dispDiff"));
  syncM3Select($("fps"));
  $("columns").classList.toggle("pixelated", $("dispPixelated").checked);
  $("quad").classList.toggle("pixelated", $("dispPixelated").checked);
  setRailCollapsed(Boolean(p.railCollapsed), false);
  applyTheme(p.theme === "dark" ? "dark" : "light", false);
}

async function runSequenceDetection() {
  const detectors = [...state.detectors];
  if (!detectors.length) { alert("请至少选择一个因果检测器"); return; }
  if (!state.seq) { alert("请先选择序列"); return; }

  const jobSeqGen = state.seqGen;
  $("btnRun").disabled = true;
  setBadge($("runBadge"), "提交中", "warn");
  try {
    const { job_id } = await apiJson("/api/v2/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sequence_dir: state.seq,
        detectors,
        match_iou: Number($("advIou").value) || 0.5,
        max_frames: Number($("advMaxFrames").value) || 120,
      }),
    });
    streamJob(job_id, async (ok, result) => {
      $("btnRun").disabled = false;
      if (!ok || !result) return;
      const done = (result.results || []).filter((r) => r.ok && r.detect);
      if (!done.length || state.kind !== "sequence" || jobSeqGen !== state.seqGen) return;
      state.results = done.map((r) => ({
        method: r.method,
        label: r.label,
        detect: r.detect,
        track: r.track,
        evaluate: r.evaluate,
      }));
      state.slots = padSlots(state.results.slice(0, SLOT_COUNT).map((_, i) => i));
      state.quadSlot = 0;
      state.index = 0;
      clearFrameCaches();
      await refreshMeta(jobSeqGen);
      if (state.kind !== "sequence" || jobSeqGen !== state.seqGen) return;
      await render();
    });
  } catch (err) {
    $("btnRun").disabled = false;
    setBadge($("runBadge"), "启动失败", "err");
    $("logWrap").classList.remove("hidden", "collapsed");
    $("runDots").classList.add("err");
    $("runTitle").textContent = "启动失败";
    $("log").classList.remove("hidden");
    $("btnRawLog").textContent = "隐藏日志";
    $("log").textContent = err.message;
  }
}

function populateDetectors(data) {
  const detectors = data.detectors || ["baseline"];
  const labels = data.detector_labels || {};

  const sel = $("v2Detector");
  sel.innerHTML = "";
  for (const name of detectors) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = labels[name] || name;
    opt.title = name;
    opt.dataset.sub = name;
    sel.appendChild(opt);
  }
  if (detectors.includes("spd_unet_causal")) {
    sel.value = "spd_unet_causal";
  } else if (detectors.includes("radar_center_causal")) {
    sel.value = "radar_center_causal";
  } else if (detectors.includes("yolo11_p2_tracked")) {
    sel.value = "yolo11_p2_tracked";
  } else if (detectors.includes("yolo11_p2_registered")) {
    sel.value = "yolo11_p2_registered";
  }
  syncM3Select(sel);

  const list = $("methodList");
  list.innerHTML = "";
  const preferredDefaults = ["baseline", "radar_center_causal", "spd_unet_causal", "yolo11_p2_tracked", "yolo11_p2_registered"];
  const picked = preferredDefaults.filter((d) => detectors.includes(d)).slice(0, SLOT_COUNT);
  state.detectors = new Set(picked.length ? picked : detectors.slice(0, SLOT_COUNT));
  for (const name of detectors) {
    const btn = document.createElement("button");
    btn.type = "button";
    const on = state.detectors.has(name);
    btn.className = on ? "method on" : "method";
    btn.dataset.method = name;
    btn.innerHTML = `<span class="tick">✓</span>${esc(labels[name] || name)}`;
    list.appendChild(btn);
  }
}

function populateDataChips(data) {
  const host = $("v2DataChips");
  if (!host) return;
  const roots = data.default_data_roots || [];
  host.innerHTML = "";
  for (const root of roots) {
    const name = root.split(/[\\/]/).filter(Boolean).pop() || root;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "data-chip";
    btn.textContent = name;
    btn.title = root;
    btn.addEventListener("click", () => {
      $("v2DataRoot").value = root;
    });
    host.appendChild(btn);
  }
  if (roots.length && !$("v2DataRoot").value) {
    $("v2DataRoot").value = roots[0];
  }
}

function bind() {
  upgradeAllSelects(document);
  installSegIndicators();
  bindStripScrub();
  bindKeyboard();

  $("btnRailToggle").addEventListener("click", toggleRail);
  $("btnRailOpen").addEventListener("click", toggleRail);
  $("btnTheme").addEventListener("click", toggleTheme);
  $("btnRuler")?.addEventListener("click", () => toggleRuler());
  $("btnV2ToSeq")?.addEventListener("click", () => {
    const links = Object.values(state.v2.data?.visual_links || {});
    if (links.length) {
      const first = links.find((l) => l.has_cached_result) || links[0];
      jumpToSequence(first.sequence_dir, first.detector);
    } else {
      setKind("sequence");
    }
  });

  const cols = $("columns");
  let crosshairRaf = 0;
  let lastCrosshairEv = null;
  const flushCrosshair = () => {
    crosshairRaf = 0;
    if (lastCrosshairEv) syncCrosshair(lastCrosshairEv);
  };
  cols.addEventListener("wheel", onColumnsWheel, { passive: false });
  cols.addEventListener("pointerdown", (ev) => {
    if (onRulerPointerDown(ev)) return;
    onColumnsPointerDown(ev);
  });
  cols.addEventListener("pointermove", (ev) => {
    if (onRulerPointerMove(ev)) {
      lastCrosshairEv = ev;
      if (!crosshairRaf) crosshairRaf = requestAnimationFrame(flushCrosshair);
      return;
    }
    if (!onColumnsPointerMove(ev)) {
      lastCrosshairEv = ev;
      if (!crosshairRaf) crosshairRaf = requestAnimationFrame(flushCrosshair);
    }
  });
  cols.addEventListener("pointerup", () => {
    onRulerPointerUp();
    onColumnsPointerUp();
  });
  cols.addEventListener("pointercancel", () => {
    onRulerPointerUp();
    onColumnsPointerUp();
  });
  cols.addEventListener("pointerleave", (ev) => {
    onColumnsPointerUp();
    if (!ev.relatedTarget || !cols.contains(ev.relatedTarget)) {
      if (crosshairRaf) { cancelAnimationFrame(crosshairRaf); crosshairRaf = 0; }
      lastCrosshairEv = null;
      clearCrosshair();
    }
  });
  cols.addEventListener("dblclick", (ev) => {
    if (ev.target.closest(".col-img") && !ui.rulerMode) { ev.preventDefault(); resetZoom(); }
  });
  cols.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-zoom-side]");
    if (!btn) return;
    ev.stopPropagation();
    const cardImg = btn.closest(".col")?.querySelector(".col-img img") || null;
    openLightbox(Number(btn.dataset.zoomSide), cardImg);
  });

  $("lightbox").addEventListener("click", (ev) => {
    if (ev.target === $("lightbox")) closeLightbox();
  });
  $("kbdHelp").addEventListener("click", (ev) => {
    if (ev.target === $("kbdHelp")) toggleKbdHelp(false);
  });

  $("btnExportPng").addEventListener("click", exportComparePng);
  $("btnCopyMd").addEventListener("click", () => {
    if (state.sides.length) copyText(metricsMarkdown(), $("btnCopyMd"));
  });
  $("btnCopyCsv").addEventListener("click", () => {
    if (state.sides.length) copyText(metricsCsv(), $("btnCopyCsv"));
  });

  ["fps", ...PREF_FIELDS].forEach((id) => {
    const el = $(id);
    if (el) el.addEventListener("change", savePrefs);
  });

  $("kindSeg").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-kind]");
    if (!btn || btn.dataset.kind === state.kind) return;
    setKind(btn.dataset.kind);
  });

  $("seqSelect").addEventListener("change", (e) => loadSequence(e.target.value));
  $("seqPath").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadSequence(e.target.value.trim());
  });
  $("btnReloadSeqs")?.addEventListener("click", () => reloadSequences());

  $("btnPickFolder")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    const label = btn.textContent;
    btn.disabled = true;
    btn.textContent = "打开窗口中…";
    try {
      const { path } = await apiJson("/api/dialog/folder", { method: "POST" });
      if (path) {
        $("seqPath").value = path;
        const opt = [...$("seqSelect").options].find((o) => o.value === path);
        if (opt) {
          $("seqSelect").value = path;
          syncM3Select($("seqSelect"));
        }
        await loadSequence(path);
      }
    } catch (err) {
      setBadge($("runBadge"), err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = label;
    }
  });

  $("methodList").addEventListener("click", (ev) => {
    const row = ev.target.closest("button[data-method]");
    if (!row) return;
    const method = row.dataset.method;
    if (state.detectors.has(method)) {
      if (state.detectors.size === 1) return;
      state.detectors.delete(method);
      row.classList.remove("on");
    } else {
      state.detectors.add(method);
      row.classList.add("on");
    }
  });

  $("btnRun").addEventListener("click", () => {
    if (state.kind === "benchmark") runV2Benchmark();
    else runSequenceDetection();
  });

  $("v2Mode").addEventListener("change", v2ModeChanged);
  $("v2Mwp")?.addEventListener("change", () => {
    const sel = $("v2Backend");
    if (!sel) return;
    if ($("v2Mwp").checked && sel.value === "real_bg_injection") {
      sel.value = "coherent_pulse";
      syncM3Select(sel);
    }
  });
  $("v2Maps")?.addEventListener("change", () => {
    const sel = $("v2Backend");
    if (!sel) return;
    if ($("v2Maps").checked && sel.value === "real_bg_injection") {
      sel.value = "maps_coherent";
      syncM3Select(sel);
    }
  });
  $("v2Backend")?.addEventListener("change", () => {
    const val = $("v2Backend").value;
    if (val === "maps_coherent" && $("v2Maps")) $("v2Maps").checked = true;
    if (val === "coherent_pulse" && $("v2Mwp")) $("v2Mwp").checked = true;
  });
  $("btnV2Refresh").addEventListener("click", () =>
    loadV2Runs(false).catch((err) => setBadge($("runBadge"), err.message, "err")));
  $("v2RunSelect").addEventListener("change", (e) =>
    loadV2Run(e.target.value)
      .then(() => updateCtx())
      .catch((err) => setBadge($("runBadge"), err.message, "err")));

  $("btnRawLog").addEventListener("click", (ev) => {
    ev.stopPropagation();
    $("logWrap").classList.remove("collapsed");
    const isHidden = $("log").classList.toggle("hidden");
    $("btnRawLog").textContent = isHidden ? "原始日志" : "隐藏日志";
  });
  $("btnToggleLog").addEventListener("click", (ev) => {
    ev.stopPropagation();
    $("logWrap").classList.toggle("collapsed");
  });
  $("btnCloseLog").addEventListener("click", (ev) => {
    ev.stopPropagation();
    $("logWrap").classList.add("hidden");
  });
  $("logWrap").querySelector(".run-head").addEventListener("click", () => {
    $("logWrap").classList.toggle("collapsed");
  });

  $("viewSeg").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-view]");
    if (!btn || btn.dataset.view === state.view) return;
    [...$("viewSeg").children].forEach((b) => b.classList.toggle("on", b === btn));
    state.view = btn.dataset.view;
    ui.enterView = true;
    stopPlayback();
    render();
  });

  $("btnPlay").addEventListener("click", togglePlayback);
  $("btnPrev").addEventListener("click", () => gotoFrame(state.index - 1));
  $("btnNext").addEventListener("click", () => gotoFrame(state.index + 1));

  $("quadSource").addEventListener("change", (e) => {
    state.quadSlot = Number(e.target.value) || 0;
    state.quadCache.clear();
    renderQuad();
  });

  $("btnDisplay").addEventListener("click", (ev) => {
    ev.stopPropagation();
    closeM3Menu(false);
    $("displayPop").classList.toggle("hidden");
  });
  document.addEventListener("click", (ev) => {
    if (!ev.target.closest(".pop-wrap") && !ev.target.closest(".m3-menu")) $("displayPop").classList.add("hidden");
    if (!ev.target.closest(".col-empty")) closeSlotMenus();
    if (!ev.target.closest(".m3-select") && !ev.target.closest(".m3-menu")) closeM3Menu(false);
  });
  window.addEventListener("resize", () => {
    closeM3Menu(false);
    syncSegIndicators();
    applyZoom();
  });
  document.querySelector(".rail-body")?.addEventListener("scroll", () => closeM3Menu(false), { passive: true });

  ["dispMode", "dispCmap", "dispDiff", "dispDenoise", "dispTruth", "dispPred"].forEach((id) => {
    $(id).addEventListener("change", () => {
      state.quadCache.clear();
      state.stripKey = "";
      state.strip = null;
      if (state.results.length) render();
    });
  });
  $("dispPixelated").addEventListener("change", () => {
    const on = $("dispPixelated").checked;
    $("columns").classList.toggle("pixelated", on);
    $("quad").classList.toggle("pixelated", on);
    $("splitStage")?.classList.toggle("pixelated", on);
  });

  $("btnAllMetrics").addEventListener("click", () => {
    $("metricSheet").classList.remove("hidden");
    $("btnCloseSheet").focus({ preventScroll: true });
  });
  $("btnCloseSheet").addEventListener("click", closeSheet);
  $("metricSheet").addEventListener("click", (ev) => {
    if (ev.target === $("metricSheet")) closeSheet();
  });

  const exportQuad = async (format) => {
    const result = state.results[state.slots[state.quadSlot] >= 0 ? state.slots[state.quadSlot] : state.slots.find((i) => i >= 0)];
    if (!result) return;
    $("exportStatus").textContent = `正在渲染 ${format.toUpperCase()}…`;
    try {
      const res = await apiJson("/api/browser/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sequence_dir: state.seq,
          detect_dir: result.detect,
          track_dir: result.track || null,
          evaluate_dir: result.evaluate || null,
          format,
          settings: getSettings(),
        }),
      });
      $("exportStatus").innerHTML = `<a class="btn btn-sm" href="${res.download_url}">下载 ${esc(res.filename)}</a>`;
    } catch (err) {
      $("exportStatus").textContent = err.message;
    }
  };
  $("btnGif").addEventListener("click", () => exportQuad("gif"));
  $("btnMp4").addEventListener("click", () => exportQuad("mp4"));
}

async function boot() {
  const data = await apiJson("/api/bootstrap");
  state.boot = data;

  for (const mode of data.modes) {
    const opt = document.createElement("option");
    opt.value = mode;
    opt.textContent = data.mode_labels[mode] || mode;
    $("dispMode").appendChild(opt);
  }
  for (const cmap of data.cmaps) {
    const opt = document.createElement("option");
    opt.value = cmap;
    opt.textContent = cmap;
    $("dispCmap").appendChild(opt);
  }
  syncM3Select($("dispMode"));
  syncM3Select($("dispCmap"));

  populateDetectors(data);
  populateDataChips(data);
  v2ModeChanged();

  await Promise.all([
    loadV2Runs(true).then(() => updateCtx()),
    reloadSequences().catch(() => {}),
  ]);
}

bind();
boot()
  .then(() => {
    applyPrefs();
    requestAnimationFrame(syncSegIndicators);
  })
  .catch((err) => {
    showStageError(`初始化失败：${err.message}`, () => boot().then(applyPrefs));
  });
