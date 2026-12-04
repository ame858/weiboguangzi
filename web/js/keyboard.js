/* Unified global keyboard handler with modal Focus Trap. */
import { $, state, ui } from "./store.js";
import { closeM3Menu, isM3MenuOpen } from "./m3-select.js";
import { isV2Mode } from "./v2.js";
import {
  closeSlotMenus, closeSheet, closeLightbox, openLightbox, lightboxSides,
  toggleKbdHelp, setPeek, toggleTheme, toggleRail, resetZoom,
  gotoFrame, togglePlayback,
} from "./viewer.js";
import { toggleRuler, clearRuler } from "./probe.js";

function typingTarget() {
  const el = document.activeElement;
  if (!el) return false;
  if (el.isContentEditable) return true;
  return ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName);
}

function focusablesIn(root) {
  if (!root) return [];
  return [...root.querySelectorAll('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')]
    .filter((el) => !el.classList.contains("hidden") && el.offsetParent !== null);
}

function activeModal() {
  if (ui.lightbox.open) return $("lightbox");
  if (!$("kbdHelp").classList.contains("hidden")) return $("kbdHelp");
  if (!$("metricSheet").classList.contains("hidden")) return $("metricSheet");
  return null;
}

function trapModalFocus(modal, ev) {
  if (ev.key !== "Tab") return false;
  const list = focusablesIn(modal);
  if (!list.length) {
    ev.preventDefault();
    modal.focus({ preventScroll: true });
    return true;
  }
  const first = list[0];
  const last = list[list.length - 1];
  const cur = document.activeElement;
  if (ev.shiftKey) {
    if (cur === first || !modal.contains(cur)) {
      ev.preventDefault();
      last.focus({ preventScroll: true });
    }
  } else if (cur === last || !modal.contains(cur)) {
    ev.preventDefault();
    first.focus({ preventScroll: true });
  }
  return true;
}

function onGlobalKeydown(ev) {
  const key = ev.key;

  if (key === "Escape") {
    if (isM3MenuOpen()) {
      ev.preventDefault();
      closeM3Menu(true);
      return;
    }
    closeSlotMenus();
    if (ui.lightbox.open) { ev.preventDefault(); closeLightbox(); return; }
    if (!$("kbdHelp").classList.contains("hidden")) { ev.preventDefault(); toggleKbdHelp(false); return; }
    if (!$("metricSheet").classList.contains("hidden")) { ev.preventDefault(); closeSheet(); return; }
    if (ui.ruler || ui.rulerMode) {
      ev.preventDefault();
      if (ui.ruler) clearRuler();
      else toggleRuler(false);
    }
    return;
  }

  const modal = activeModal();
  if (modal) {
    if (trapModalFocus(modal, ev)) return;
    // 灯箱内仍允许左右切帧与数字切换，指标表/帮助卡阻塞全局影像键
    if (modal !== $("lightbox")) return;
  }

  if (typingTarget()) return;

  if (key === "?") { ev.preventDefault(); if (!ev.repeat) toggleKbdHelp(); return; }
  if (key === "t" || key === "T") { ev.preventDefault(); if (!ev.repeat) toggleTheme(); return; }
  if (key === "[") { ev.preventDefault(); if (!ev.repeat) toggleRail(); return; }
  if (isV2Mode()) return;

  if (key === "h" || key === "H") { if (!ev.repeat) setPeek(true); return; }
  if (key === "0") { ev.preventDefault(); if (!ev.repeat) resetZoom(); return; }
  if (key === "r" || key === "R") { ev.preventDefault(); if (!ev.repeat) toggleRuler(); return; }

  if (key === "f" || key === "F") {
    ev.preventDefault();
    if (ev.repeat) return;
    if (ui.lightbox.open) closeLightbox();
    else openLightbox(0);
    return;
  }
  if (["1", "2", "3"].includes(key)) {
    const idx = Number(key) - 1;
    if (idx < lightboxSides().length) { ev.preventDefault(); openLightbox(idx); }
    return;
  }

  if (!state.results.length || state.kind !== "sequence") return;

  if (ev.code === "Space") {
    if (document.activeElement?.tagName === "BUTTON") return;
    if (state.count <= 1) return;
    ev.preventDefault();
    if (!ev.repeat) togglePlayback();
    return;
  }
  if (ev.code === "ArrowLeft" && !ev.target.closest?.(".split-divider")) {
    ev.preventDefault();
    gotoFrame(state.index - 1);
    return;
  }
  if (ev.code === "ArrowRight" && !ev.target.closest?.(".split-divider")) {
    ev.preventDefault();
    gotoFrame(state.index + 1);
    return;
  }
  if (key === ",") { ev.preventDefault(); gotoFrame(state.index - 1); return; }
  if (key === ".") { ev.preventDefault(); gotoFrame(state.index + 1); return; }
  if (key === "j" || key === "J") { ev.preventDefault(); gotoFrame(state.index - 1); return; }
  if (key === "l" || key === "L") { ev.preventDefault(); gotoFrame(state.index + 1); return; }
  if (key === "k" || key === "K") { ev.preventDefault(); if (!ev.repeat) togglePlayback(); return; }
  if (key === "Home" && !ev.target.closest?.(".split-divider")) { ev.preventDefault(); gotoFrame(0); return; }
  if (key === "End" && !ev.target.closest?.(".split-divider")) { ev.preventDefault(); gotoFrame(state.count - 1); }
}

function onGlobalKeyup(ev) {
  if (ev.key === "h" || ev.key === "H") setPeek(false);
}

export function bindKeyboard() {
  window.addEventListener("keydown", onGlobalKeydown);
  window.addEventListener("keyup", onGlobalKeyup);
  window.addEventListener("blur", () => {
    if (ui.peekPrev) setPeek(false);
  });
}
