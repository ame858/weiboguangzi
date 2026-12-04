/* Shared state, constants, DOM helpers, and preferences (pure v2.0). */

export const $ = (id) => document.getElementById(id);

export const ICON_PLAY = '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>';
export const ICON_PAUSE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>';
export const ICON_SUN = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4.2"></circle><path d="M12 2.6v2.4M12 19v2.4M2.6 12h2.4M19 12h2.4M5.4 5.4l1.7 1.7M16.9 16.9l1.7 1.7M18.6 5.4l-1.7 1.7M7.1 16.9l-1.7 1.7"></path></svg>';
export const ICON_MOON = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"></path></svg>';

export const METRIC_ROWS = [
  { key: "target_f1", label: "目标级 F1", better: "up", digits: 3 },
  { key: "ap", label: "目标级 AP@0.5", better: "up", digits: 3 },
  { key: "iou", label: "区域 IoU", better: "up", digits: 3 },
  { key: "ber", label: "像素 BER", better: "down", digits: 4 },
  { key: "precision", label: "查准率", better: "up", digits: 3 },
  { key: "recall", label: "召回率", better: "up", digits: 3 },
  { key: "fp_per_frame", label: "每帧虚警", better: "down", digits: 2 },
  { key: "matched", label: "匹配帧", better: "up", digits: 0 },
  { key: "missed", label: "漏检帧", better: "down", digits: 0 },
  { key: "mota", label: "MOTA", better: "up", digits: 3 },
  { key: "idf1", label: "IDF1", better: "up", digits: 3 },
  { key: "hota", label: "HOTA", better: "up", digits: 3 },
  { key: "id_switches", label: "ID 切换", better: "down", digits: 0 },
  { key: "continuity", label: "轨迹连续性", better: "up", digits: 3 },
  { key: "location_rmse_px", label: "定位 RMSE (px)", better: "down", digits: 2 },
  { key: "velocity_error_mps", label: "速度误差 (m/s)", better: "down", digits: 3 },
];

export const V2_METRIC_ROWS = [
  { key: "map_50", label: "mAP@50", digits: 3 },
  { key: "map_30", label: "mAP@30", digits: 3 },
  { key: "precision_50", label: "P@50", digits: 3 },
  { key: "recall_50", label: "R@50", digits: 3 },
  { key: "recall_at_1_fa", label: "Recall@1FA", digits: 3 },
  { key: "fa_per_frame_50", label: "FA/frame", digits: 3 },
  { key: "pixel_f1", label: "Pixel F1", digits: 3 },
  { key: "region_iou", label: "Region IoU", digits: 3 },
  { key: "mota", label: "MOTA", digits: 3 },
  { key: "idf1", label: "IDF1", digits: 3 },
  { key: "hota", label: "HOTA", digits: 3 },
  { key: "id_switches", label: "ID Sw", digits: 0 },
  { key: "avg_frame_time_ms", label: "ms/帧", digits: 1 },
  { key: "speed_mae_mps", label: "测速MAE", digits: 3 },
];

export const V2_FROC_COLORS = [
  "#0b57d0", "#b3261e", "#146c2e", "#8b5cf6", "#9a5b00", "#00838f", "#c2185b", "#5f6368",
];

export const SLOT_COUNT = 3;
export const PREFS_KEY = "videosar_v2_ui_prefs";
export const PREF_FIELDS = [
  "dispMode", "dispCmap", "dispDiff", "dispDenoise", "dispTruth", "dispPred", "dispPixelated",
];
export const ZOOM_MIN = 1;
export const ZOOM_MAX = 12;

export const state = {
  boot: null,
  kind: "benchmark", // "benchmark" | "sequence"
  seq: "",
  detectors: new Set(["baseline"]),
  results: [],
  slots: [],
  quadSlot: 0,
  meta: null,
  count: 0,
  index: 0,
  view: "compare",
  playing: false,
  timer: null,
  quadCache: new Map(),
  strip: null,
  stripKey: "",
  sides: [],
  stepNo: 0,
  seqGen: 0,
  renderGen: 0,
  lastErrorRetry: null,
  v2: { runs: [], runId: "", data: null },
};

export const ui = {
  zoom: { s: 1, tx: 0, ty: 0 },
  panning: false,
  panStart: null,
  panInertiaRaf: 0,
  colSig: "",
  peekPrev: null,
  lightbox: { open: false, idx: 0, returnFocus: null, sourceEl: null },
  theme: "light",
  split: 0.5,
  stripDrag: false,
  enterView: false,
  rulerMode: false,
  ruler: null,
};

export const esc = (v) =>
  String(v).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");

export const fmt = (v, digits = 3) =>
  v === null || v === undefined || !Number.isFinite(v)
    ? "—"
    : digits === 0 ? String(Math.round(v)) : v.toFixed(digits);

export function padSlots(list) {
  const out = list.slice(0, SLOT_COUNT);
  while (out.length < SLOT_COUNT) out.push(-1);
  return out;
}

export function labelOf(result) {
  if (!result) return "—";
  const labels = state.boot?.detector_labels || {};
  return result.method && labels[result.method] ? labels[result.method] : result.label || result.method || "检测结果";
}

export function getSettings() {
  return {
    mode: $("dispMode").value || "percentile",
    cmap: $("dispCmap").value || "gray",
    denoise: $("dispDenoise").checked,
    diff_ref: $("dispDiff").value || "median",
    show_truth: $("dispTruth").checked,
    show_pred: $("dispPred").checked,
  };
}

export function settingsKey() {
  const s = getSettings();
  return `${s.mode}|${s.cmap}|${s.denoise}|${s.diff_ref}|${s.show_truth}|${s.show_pred}`;
}

export function setBadge(el, text, level = "") {
  if (!el) return;
  el.textContent = text;
  el.className = `badge ${level}`.trim();
}

export function setPlayState(playing) {
  const icon = $("playIcon");
  const label = $("playLabel");
  const btn = $("btnPlay");
  if (!icon || !label) return;
  icon.innerHTML = playing ? ICON_PAUSE : ICON_PLAY;
  label.textContent = playing ? "暂停" : "播放";
  if (btn) btn.classList.toggle("playing", Boolean(playing));
}

export function stopPlayback() {
  state.playing = false;
  if (state.timer) {
    clearTimeout(state.timer);
    state.timer = null;
  }
  setPlayState(false);
}

export function readPrefs() {
  try { return JSON.parse(localStorage.getItem(PREFS_KEY) || "{}") || {}; } catch { return {}; }
}

export function writePrefs(patch) {
  try { localStorage.setItem(PREFS_KEY, JSON.stringify({ ...readPrefs(), ...patch })); } catch { /* noop */ }
}

export function savePrefs() {
  const out = { fps: $("fps").value };
  PREF_FIELDS.forEach((id) => {
    const el = $(id);
    if (el) out[id] = el.type === "checkbox" ? el.checked : el.value;
  });
  writePrefs(out);
}
