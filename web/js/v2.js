/* v2.0 benchmark dashboard and interactive FROC chart. */
import { $, state, esc, fmt, setBadge, stopPlayback, V2_METRIC_ROWS, V2_FROC_COLORS } from "./store.js";
import { apiJson, streamJob, isAbortError } from "./api.js";
import { syncM3Select } from "./m3-select.js";
import { jumpToSequence } from "./viewer.js";

export function isV2Mode() {
  return state.kind === "benchmark";
}

export function setV2Mode(on) {
  const active = Boolean(on);
  if (active) stopPlayback();
  document.querySelector(".stage")?.classList.toggle("v2-mode", active);
  $("v2Panel")?.classList.toggle("hidden", !active);
  if (!active) $("v2FrocTip")?.classList.add("hidden");
}

export function v2ModeChanged() {
  const mode = $("v2Mode").value;
  const isEval = mode.startsWith("eval-");
  const mwp = $("v2Mwp");
  const maps = $("v2Maps");
  const backend = $("v2Backend");
  if (mwp) {
    mwp.disabled = isEval;
    if (isEval) mwp.checked = false;
  }
  if (maps) {
    maps.disabled = isEval;
    if (isEval) maps.checked = false;
  }
  if (backend) {
    backend.disabled = isEval;
    syncM3Select(backend);
  }
  $("v2DataRootField").classList.toggle("hidden", !isEval);
}

const KNOWN_RUN_LABELS = {
  eval_snl_p4_rot_hr_tbd: ["SNL 盲测 · 全分辨率 stride=1 C4 + TBD", "eval_snl_p4_rot_hr_tbd · 617–899"],
  external_sar_rot_hr_tbd: ["外部实测跨域 · 全分辨率 stride=1 C4 + TBD", "external_sar_rot_hr_tbd · 5景实测+注入"],
  eval_snl_p3_rot_soft_tbd_tracked: ["SNL 盲测 · Soft-TBD + 长程仿射 TBD", "eval_snl_p3_rot_soft_tbd_tracked · 617–899"],
  eval_snl_p3_rot_soft_tbd: ["SNL 盲测 · 端到端 Soft-TBD", "eval_snl_p3_rot_soft_tbd · 617–899"],
  eval_snl_p2_rot_tbd: ["SNL 盲测 · SAR-MAE 多源微调 + TBD", "eval_snl_p2_rot_tbd · 617–899"],
  eval_snl_p1_rot_tbd: ["SNL 盲测 · C4 旋转等变 + TBD", "eval_snl_p1_rot_tbd · 617–899"],
  eval_snl_center_tbd: ["SNL 盲测 · 雷达中心热图 + 仿射 TBD", "eval_snl_center_tbd · 617–899"],
  eval_snl_spd_tbd: ["SNL 盲测 · SPD-UNet + 仿射 TBD", "eval_snl_spd_tbd · 617–899"],
  eval_snl_sim2real_circular: ["SNL 盲测 · 零实测标注圆周 Sim-to-Real", "eval_snl_sim2real_circular · 617–899"],
  external_sar_rot_soft_tbd: ["外部实测跨域 · 端到端 Soft-TBD (VSD+ICEYE)", "external_sar_rot_soft_tbd · 5景实测+注入"],
  external_sar_rot_soft_tbd_tracked: ["外部实测跨域 · Soft-TBD + 长程 TBD", "external_sar_rot_soft_tbd_tracked · 5景实测+注入"],
  external_sar_rot_p2_tbd: ["外部实测跨域 · SAR-MAE C4 + TBD", "external_sar_rot_p2_tbd · 5景实测+注入"],
  mwp_coherent_ablation_rot_soft_tbd: ["MWP 相干脉冲消融 · 端到端 Soft-TBD", "mwp_coherent_ablation_rot_soft_tbd · 5线宽"],
  mwp_coherent_ablation_rot_soft_tbd_tracked: ["MWP 相干脉冲消融 · Soft-TBD + 长程 TBD", "mwp_coherent_ablation_rot_soft_tbd_tracked · 5线宽"],
  maps_p2_rot_soft_tbd: ["MAPS 多孔径重构消融 · 端到端 Soft-TBD", "maps_p2_rot_soft_tbd · 6工况"],
  maps_p2_rot_soft_tbd_tracked: ["MAPS 多孔径重构消融 · Soft-TBD + 长程 TBD", "maps_p2_rot_soft_tbd_tracked · 6工况"],
  spd_unet_p3_benchmark: ["SPD-UNet 分割基准 · 实测+仿真", "spd_unet_p3_benchmark · 8通道配准"],
  snl_center_v2_benchmark: ["SNL 雷达中心热图基准 · 实测", "snl_center_v2_benchmark · 617–899"],
  eval_snl_center_v2: ["SNL 中心热图评测 · 实测", "eval_snl_center_v2 · 617–899"],
  spd_unet_v1_benchmark: ["SPD-UNet 分割基线 · 实测+仿真", "spd_unet_v1_benchmark · 8通道配准"],
  unet_causal_v2_benchmark: ["因果时序 U-Net 基准 · 实测+仿真", "unet_causal_v2_benchmark · 5通道"],
  snl_phase2_benchmark: ["SNL 实测全量盲测 · YOLO11s-P2", "snl_phase2_benchmark · 617–899"],
  snl_phase2_cli_verify: ["SNL CLI 验证 · YOLO11s-P2", "snl_phase2_cli_verify · 617–899"],
  maps_p2_spd: ["MAPS 多孔径重构消融 · SPD-UNet", "maps_p2_spd · 仿真消融"],
  maps_p2_yolo: ["MAPS 多孔径重构消融 · YOLO11s-P2", "maps_p2_yolo · 仿真消融"],
  maps_p2_baseline: ["MAPS 多孔径重构消融 · 基线", "maps_p2_baseline · 仿真消融"],
  mwp_coherent_ablation_spd: ["MWP 相干脉冲消融 · SPD-UNet", "mwp_coherent_ablation_spd · 仿真"],
  mwp_coherent_ablation_yolo: ["MWP 相干脉冲消融 · YOLO", "mwp_coherent_ablation_yolo · 仿真"],
  mwp_coherent_ablation_baseline: ["MWP 相干脉冲消融 · 基线", "mwp_coherent_ablation_baseline · 仿真"],
  external_sar_cross_domain_spd: ["外部实测跨域 · SPD-UNet (VSD+ICEYE)", "external_sar_cross_domain_spd · 实测+注入"],
  external_sar_cross_domain: ["外部实测跨域评测 (VSDFormer+ICEYE)", "external_sar_cross_domain · 实测+注入"],
  external_iceye_open_spd: ["外部 ICEYE 开源实测 · SPD-UNet", "external_iceye_open_spd · real"],
  external_iceye_open_yolo: ["外部 ICEYE 开源实测 · YOLO11s-P2", "external_iceye_open_yolo · real"],
};
const MODE_NAMES = {
  smoke: "冒烟验证",
  simulate: "仿真序列",
  "eval-snl": "SNL 实测盲测",
  "eval-vsmb": "VSMB 实测盲测",
};

function formatRunOption(run) {
  const flags = [run.has_real ? "实测" : "", run.has_synthetic ? "仿真" : ""].filter(Boolean).join("+");
  const known = KNOWN_RUN_LABELS[run.run_id];
  if (known) return { title: known[0], sub: known[1] };
  const modeLabel = MODE_NAMES[run.mode] || run.mode || "基准运行";
  const ts = String(run.timestamp || "").replace("T", " ").slice(5, 16);
  const title = `${modeLabel}${flags ? ` · ${flags}` : " (空)"}` + (ts ? ` · ${ts}` : "");
  return { title, sub: run.run_id };
}

export async function loadV2Runs(autoSelectFirst = false) {
  const data = await apiJson("/api/v2/runs", { abortKey: "v2-list" });
  state.v2.runs = data.runs || [];
  const sel = $("v2RunSelect");
  const previous = sel.value;
  sel.innerHTML = '<option value="">— 选择历史运行 —</option>';
  for (const run of state.v2.runs) {
    const opt = document.createElement("option");
    opt.value = run.run_id;
    const { title, sub } = formatRunOption(run);
    opt.textContent = title;
    opt.dataset.sub = sub;
    opt.title = `${title}\n${run.path}\n${run.timestamp}`;
    sel.appendChild(opt);
  }
  if (previous && [...sel.options].some((o) => o.value === previous)) {
    sel.value = previous;
  } else if (autoSelectFirst && state.v2.runs.length) {
    const preferred =
      state.v2.runs.find((r) => r.run_id === "eval_snl_p3_rot_soft_tbd_tracked") ||
      state.v2.runs.find((r) => r.run_id === "eval_snl_center_tbd") ||
      state.v2.runs.find((r) => r.run_id === "external_sar_rot_soft_tbd") ||
      state.v2.runs.find((r) => r.run_id === "spd_unet_p3_benchmark") ||
      state.v2.runs.find((r) => r.run_id === "snl_center_v2_benchmark") ||
      state.v2.runs[0];
    sel.value = preferred.run_id;
  }
  syncM3Select(sel);
  if (autoSelectFirst && sel.value) {
    await loadV2Run(sel.value);
  } else if (!state.v2.runs.length) {
    $("v2RunId").textContent = "暂无运行";
  }
}

export async function loadV2Run(runId) {
  state.v2.runId = runId || "";
  if (!runId) {
    state.v2.data = null;
    $("v2RunId").textContent = "未选择";
    $("v2Meta").innerHTML = "";
    $("v2RealBody").innerHTML = '<div class="v2-empty">请选择或运行一次基准</div>';
    $("v2SynthBody").innerHTML = '<div class="v2-empty">请选择或运行一次基准</div>';
    $("v2RealCount").textContent = "";
    $("v2SynthCount").textContent = "";
    renderFroc([]);
    return;
  }
  const encoded = String(runId).split("/").map(encodeURIComponent).join("/");
  let data;
  try {
    data = await apiJson(`/api/v2/runs/${encoded}`, { abortKey: "v2-run" });
  } catch (err) {
    if (isAbortError(err)) return;
    throw err;
  }
  state.v2.data = data;
  renderV2(data);
}

function renderV2(data) {
  $("v2RunId").textContent = data.run_id || "";
  const meta = [];
  if (data.mode) meta.push(`模式 <span class="mono">${esc(data.mode)}</span>`);
  if (data.config?.detector) meta.push(`检测器 <span class="mono">${esc(data.config.detector)}</span>`);
  if (data.timestamp_utc) meta.push(`时间 <span class="mono">${esc(data.timestamp_utc)}</span>`);
  if (data.git_commit) meta.push(`git <span class="mono">${esc(String(data.git_commit).slice(0, 10))}</span>`);
  if (data.seed !== null && data.seed !== undefined) meta.push(`seed <span class="mono">${esc(data.seed)}</span>`);
  $("v2Meta").innerHTML = meta.join('<span class="sep"> | </span>');
  const summary = data.summary || [];
  renderV2Partition("v2RealBody", "v2RealCount", "real", summary, data);
  renderV2Partition("v2SynthBody", "v2SynthCount", "synthetic", summary, data);
  renderFroc(data.froc_curve || []);
}

function renderV2Partition(bodyId, countId, domain, summary, data) {
  const body = $(bodyId);
  const partition = domain === "real" ? (data.real_blind_eval || {}) : (data.synthetic_ablation || {});
  const names = new Set(Object.keys(partition));
  const rows = (summary || []).filter((r) => r.domain === domain || names.has(r.split_name));
  if (!rows.length) {
    $(countId).textContent = "0 split";
    body.innerHTML = '<div class="v2-empty">本次运行未包含该分区</div>';
    return;
  }
  $(countId).textContent = `${rows.length} split`;
  const activeCols = V2_METRIC_ROWS.filter((metric) =>
    rows.some((r) => Number.isFinite(r[metric.key]))
  );
  const cols = activeCols.length ? activeCols : V2_METRIC_ROWS.slice(0, 8);
  const vlinks = data.visual_links || {};
  const hasAnyLink = rows.some((r) => Boolean(vlinks[r.split_name]));
  const head = ["split_name", "domain", ...cols.map((r) => r.label), ...(hasAnyLink ? ["影像"] : [])];
  let html = '<table class="v2-metrics"><thead><tr>' + head.map((h) => `<th>${esc(h)}</th>`).join("") + "</tr></thead><tbody>";
  for (const row of rows) {
    const tag = row.condition_tag && row.condition_tag !== "default"
      ? `<div style="font-size:10.5px; color:var(--on-3); font-weight:400;">${esc(row.condition_tag)}</div>`
      : "";
    html += `<tr><td>${esc(row.split_name)}${tag}</td><td>${esc(row.domain)}</td>`;
    for (const metric of cols) html += `<td>${fmt(row[metric.key], metric.digits)}</td>`;
    if (hasAnyLink) {
      const link = vlinks[row.split_name];
      if (link) {
        const tip = `${link.note || "查看对应序列影像"} (${link.detector_label || link.detector})`;
        const btnLabel = link.has_cached_result ? "查看影像 →" : "去检测看图 →";
        html += `<td><button type="button" class="btn btn-sm v2-jump-btn" data-seq="${esc(link.sequence_dir)}" data-det="${esc(link.detector)}" title="${esc(tip)}">${btnLabel}</button></td>`;
      } else {
        html += `<td style="color:var(--on-3);">—</td>`;
      }
    }
    html += "</tr>";
  }
  body.innerHTML = html + "</tbody></table>";
  body.querySelectorAll(".v2-jump-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      jumpToSequence(btn.dataset.seq, btn.dataset.det || "");
    });
  });
}

function renderFroc(points) {
  const svg = $("v2Froc");
  const legend = $("v2FrocLegend");
  const tip = $("v2FrocTip");
  if (!svg || !legend) return;
  svg.innerHTML = "";
  legend.innerHTML = "";
  if (tip) tip.classList.add("hidden");
  if (!points.length) {
    svg.innerHTML = '<text x="360" y="150" text-anchor="middle" font-size="13" fill="var(--on-3)">本次运行无 FROC 曲线数据</text>';
    return;
  }
  const groups = new Map();
  points.forEach((point) => {
    const key = `${point.split_name}||${point.domain}`;
    if (!groups.has(key)) groups.set(key, { split: point.split_name, domain: point.domain, pts: [] });
    groups.get(key).pts.push(point);
  });
  const width = 720, height = 300, left = 64, right = 18, top = 16, bottom = 44;
  const pw = width - left - right, ph = height - top - bottom;
  const maxFa = Math.max(1, ...points.map((p) => Number(p.fa_per_frame) || 0));
  const px = (v) => left + (Math.max(0, Number(v) || 0) / maxFa) * pw;
  const py = (v) => top + (1 - Math.max(0, Math.min(1, Number(v) || 0))) * ph;
  const parts = [];
  for (let i = 0; i <= 4; i++) {
    const gy = top + (ph * i) / 4;
    parts.push(`<line x1="${left}" y1="${gy}" x2="${width - right}" y2="${gy}" stroke="var(--outline)" stroke-width="1"/>`);
    parts.push(`<text x="${left - 8}" y="${gy + 4}" text-anchor="end" font-size="11" fill="var(--on-3)">${(1 - i / 4).toFixed(2)}</text>`);
  }
  for (let i = 0; i <= 5; i++) {
    const gx = left + (pw * i) / 5;
    parts.push(`<line x1="${gx}" y1="${top}" x2="${gx}" y2="${top + ph}" stroke="var(--outline)" stroke-width="1"/>`);
    parts.push(`<text x="${gx}" y="${top + ph + 18}" text-anchor="middle" font-size="11" fill="var(--on-3)">${((maxFa * i) / 5).toFixed(2)}</text>`);
  }
  if (maxFa >= 1) {
    const x1 = px(1);
    parts.push(`<line x1="${x1.toFixed(2)}" y1="${top}" x2="${x1.toFixed(2)}" y2="${top + ph}" stroke="var(--cta)" stroke-opacity="0.35" stroke-width="1.2" stroke-dasharray="4 4"/>`);
    parts.push(`<text x="${Math.min(x1 + 4, width - right - 38).toFixed(2)}" y="${top + 12}" font-size="10.5" fill="var(--cta)" opacity="0.8">1.0 FA</text>`);
  }
  parts.push(`<line x1="${left}" y1="${top + ph}" x2="${width - right}" y2="${top + ph}" stroke="var(--outline-2)" stroke-width="1"/>`);
  parts.push(`<line x1="${left}" y1="${top}" x2="${left}" y2="${top + ph}" stroke="var(--outline-2)" stroke-width="1"/>`);
  parts.push(`<text x="${left + pw / 2}" y="${height - 6}" text-anchor="middle" font-size="11" fill="var(--on-2)">FA / frame</text>`);
  parts.push(`<text x="14" y="${top + ph / 2}" text-anchor="middle" font-size="11" fill="var(--on-2)" transform="rotate(-90 14 ${top + ph / 2})">Recall</text>`);
  let colorIndex = 0;
  for (const group of groups.values()) {
    const color = V2_FROC_COLORS[colorIndex % V2_FROC_COLORS.length];
    const ordered = [...group.pts].sort((a, b) => (Number(a.fa_per_frame) || 0) - (Number(b.fa_per_frame) || 0));
    const d = ordered.map((p, i) => `${i ? "L" : "M"}${px(p.fa_per_frame).toFixed(2)},${py(p.recall).toFixed(2)}`).join(" ");
    parts.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/>`);
    const stride = Math.max(1, Math.ceil(ordered.length / 40));
    ordered.forEach((p, idx) => {
      if (idx % stride !== 0 && idx !== ordered.length - 1) return;
      const cx = px(p.fa_per_frame).toFixed(2);
      const cy = py(p.recall).toFixed(2);
      const faText = fmt(Number(p.fa_per_frame), 3);
      const rcText = fmt(Number(p.recall), 3);
      const label = esc(`${group.split} · ${group.domain}`);
      parts.push(`<circle class="froc-pt" cx="${cx}" cy="${cy}" r="3.2" fill="${color}" stroke="var(--surface-white)" stroke-width="1.2" data-label="${label}" data-fa="${faText}" data-recall="${rcText}"><title>${label} | FA/frame ${faText} | Recall ${rcText}</title></circle>`);
    });
    legend.insertAdjacentHTML("beforeend", `<span class="lg"><span class="sw" style="background:${color}"></span>${esc(`${group.split} · ${group.domain}`)}</span>`);
    colorIndex++;
  }
  svg.innerHTML = parts.join("");

  if (tip) {
    const wrap = svg.parentElement;
    svg.querySelectorAll(".froc-pt").forEach((pt) => {
      pt.addEventListener("mouseenter", () => {
        const wRect = wrap.getBoundingClientRect();
        const pRect = pt.getBoundingClientRect();
        tip.innerHTML = `<b>${pt.dataset.label}</b><br/>FA/frame: ${pt.dataset.fa} · Recall: ${pt.dataset.recall}`;
        tip.style.left = `${Math.round(pRect.left - wRect.left + pRect.width / 2)}px`;
        tip.style.top = `${Math.round(pRect.top - wRect.top)}px`;
        tip.classList.remove("hidden");
      });
      pt.addEventListener("mouseleave", () => tip.classList.add("hidden"));
    });
  }
}

export async function runV2Benchmark() {
  const mode = $("v2Mode").value;
  const detector = $("v2Detector")?.value || "baseline";
  const isEval = mode.startsWith("eval-");
  const body = {
    mode,
    detector,
    mwp_enabled: !isEval && Boolean($("v2Mwp")?.checked),
    maps_enabled: !isEval && Boolean($("v2Maps")?.checked),
    backend: !isEval ? ($("v2Backend")?.value || "real_bg_injection") : "real_bg_injection",
  };
  if (mode.startsWith("eval-")) {
    const root = $("v2DataRoot").value.trim();
    if (!root) { alert("评测模式请先填写数据目录"); return; }
    body.data_root = root;
  }
  const button = $("btnRun");
  button.disabled = true;
  setBadge($("runBadge"), "提交中", "warn");
  try {
    const result = await apiJson("/api/v2/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    streamJob(result.job_id, async (ok, jobResult) => {
      button.disabled = false;
      if (!ok || !jobResult || !jobResult.run_id) return;
      await loadV2Runs(false);
      $("v2RunSelect").value = jobResult.run_id;
      syncM3Select($("v2RunSelect"));
      await loadV2Run(jobResult.run_id);
    });
  } catch (err) {
    button.disabled = false;
    setBadge($("runBadge"), "启动失败", "err");
    $("logWrap").classList.remove("hidden", "collapsed");
    $("runDots").classList.add("err");
    $("runTitle").textContent = "启动失败";
    $("log").classList.remove("hidden");
    $("btnRawLog").textContent = "隐藏日志";
    $("log").textContent = err.message;
  }
}
