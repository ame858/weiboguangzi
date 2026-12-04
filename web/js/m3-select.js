/* Material Design 3 custom select (with full keyboard navigation) & segmented indicator. */
import { esc } from "./store.js";

const ICON_CHEVRON = '<svg class="m3-select-chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"></polyline></svg>';
const ICON_CHECK = '<svg class="m3-menu-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>';

let activeM3Menu = null;
let activeM3Trigger = null;
let activeM3KeyHandler = null;

export function isM3MenuOpen() {
  return Boolean(activeM3Menu);
}

export function closeM3Menu(restoreFocus = false) {
  if (activeM3KeyHandler) {
    document.removeEventListener("keydown", activeM3KeyHandler, true);
    activeM3KeyHandler = null;
  }
  if (activeM3Menu) {
    activeM3Menu.remove();
    activeM3Menu = null;
  }
  if (activeM3Trigger) {
    activeM3Trigger.setAttribute("aria-expanded", "false");
    if (restoreFocus) activeM3Trigger.focus();
    activeM3Trigger = null;
  }
}

export function syncM3Select(sel) {
  if (!sel || !sel._m3Wrap) return;
  const wrap = sel._m3Wrap;
  const label = sel._m3Label;
  wrap.classList.toggle("hidden", sel.classList.contains("hidden"));
  const opt = sel.options[sel.selectedIndex] || sel.options[0];
  label.textContent = opt ? opt.textContent : "—";
  if (sel._m3Trigger) {
    sel._m3Trigger.title = opt ? (opt.title || opt.textContent) : "";
    sel._m3Trigger.disabled = sel.disabled;
  }
}

export function openM3Menu(sel) {
  const trigger = sel._m3Trigger;
  if (!trigger) return;
  const isSame = activeM3Trigger === trigger;
  closeM3Menu(false);
  if (isSame) return;

  const menu = document.createElement("div");
  menu.className = "m3-menu";
  menu.setAttribute("role", "listbox");

  const items = [];
  let activeIdx = Math.max(0, sel.selectedIndex);

  const commitItem = (opt) => {
    const changed = sel.value !== opt.value;
    sel.value = opt.value;
    syncM3Select(sel);
    closeM3Menu(true);
    if (changed) sel.dispatchEvent(new Event("change", { bubbles: true }));
  };

  const setActive = (nextIdx) => {
    if (!items.length) return;
    activeIdx = (nextIdx + items.length) % items.length;
    items.forEach((btn, idx) => btn.classList.toggle("is-active", idx === activeIdx));
    items[activeIdx].scrollIntoView({ block: "nearest" });
  };

  [...sel.options].forEach((opt, idx) => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "m3-menu-item";
    item.setAttribute("role", "option");
    const selected = opt.value === sel.value;
    if (selected) {
      item.classList.add("is-selected");
      item.setAttribute("aria-selected", "true");
      activeIdx = idx;
    }
    const sub = opt.dataset?.sub || "";
    item.innerHTML = `<span class="m3-menu-item-body"><span class="m3-menu-item-text">${esc(opt.textContent)}</span>${sub ? `<span class="m3-menu-item-sub">${esc(sub)}</span>` : ""}</span>${selected ? ICON_CHECK : ""}`;
    if (opt.title) item.title = opt.title;
    item.addEventListener("mouseenter", () => setActive(idx));
    item.addEventListener("click", (ev) => {
      ev.stopPropagation();
      commitItem(opt);
    });
    items.push(item);
    menu.appendChild(item);
  });

  document.body.appendChild(menu);
  activeM3Menu = menu;
  activeM3Trigger = trigger;
  trigger.setAttribute("aria-expanded", "true");

  const rect = trigger.getBoundingClientRect();
  const minW = Math.max(rect.width, 160);
  menu.style.minWidth = `${Math.min(minW, 340)}px`;
  const mRect = menu.getBoundingClientRect();
  const pad = 10;

  let left = rect.left;
  if (left + mRect.width > window.innerWidth - pad) {
    left = Math.max(pad, rect.right - mRect.width);
  }
  let top = rect.bottom + 6;
  if (top + mRect.height > window.innerHeight - pad && rect.top - 6 - mRect.height > pad) {
    top = rect.top - 6 - mRect.height;
    menu.classList.add("flip-up");
  }
  menu.style.left = `${Math.round(left)}px`;
  menu.style.top = `${Math.round(top)}px`;

  setActive(activeIdx);

  activeM3KeyHandler = (ev) => {
    if (!activeM3Menu) return;
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      ev.stopPropagation();
      setActive(activeIdx + 1);
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      ev.stopPropagation();
      setActive(activeIdx - 1);
    } else if (ev.key === "Home") {
      ev.preventDefault();
      ev.stopPropagation();
      setActive(0);
    } else if (ev.key === "End") {
      ev.preventDefault();
      ev.stopPropagation();
      setActive(items.length - 1);
    } else if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      ev.stopPropagation();
      const opt = sel.options[activeIdx];
      if (opt) commitItem(opt);
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      closeM3Menu(true);
    } else if (ev.key === "Tab") {
      closeM3Menu(false);
    }
  };
  document.addEventListener("keydown", activeM3KeyHandler, true);
}

export function upgradeSelect(sel) {
  if (!sel || sel._m3Wrap) {
    if (sel) syncM3Select(sel);
    return;
  }
  const wrap = document.createElement("div");
  wrap.className = "m3-select";
  if (sel.style.maxWidth) wrap.style.maxWidth = sel.style.maxWidth;

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "m3-select-trigger";
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  if (sel.getAttribute("aria-label")) {
    trigger.setAttribute("aria-label", sel.getAttribute("aria-label"));
  }

  const label = document.createElement("span");
  label.className = "m3-select-label";
  trigger.appendChild(label);
  trigger.insertAdjacentHTML("beforeend", ICON_CHEVRON);

  sel.parentNode.insertBefore(wrap, sel);
  wrap.appendChild(sel);
  wrap.appendChild(trigger);
  sel.classList.add("native-select-hidden");

  sel._m3Wrap = wrap;
  sel._m3Trigger = trigger;
  sel._m3Label = label;

  trigger.addEventListener("click", (ev) => {
    ev.stopPropagation();
    openM3Menu(sel);
  });
  trigger.addEventListener("keydown", (ev) => {
    if (["ArrowDown", "ArrowUp"].includes(ev.key) && activeM3Trigger !== trigger) {
      ev.preventDefault();
      openM3Menu(sel);
    }
  });

  sel.addEventListener("change", () => syncM3Select(sel));

  const obs = new MutationObserver(() => syncM3Select(sel));
  obs.observe(sel, { childList: true, attributes: true, attributeFilter: ["class", "disabled"] });

  syncM3Select(sel);
}

export function upgradeAllSelects(root = document) {
  root.querySelectorAll("select").forEach((sel) => {
    if (sel.closest(".col-empty")) return;
    upgradeSelect(sel);
  });
}

export function syncSegIndicator(seg) {
  if (!seg) return;
  const on = seg.querySelector("button.on");
  const ind = seg.querySelector(".seg-indicator");
  if (!on || !ind) return;
  seg.classList.add("has-indicator");
  ind.style.left = `${on.offsetLeft}px`;
  ind.style.width = `${on.offsetWidth}px`;
}

export function syncSegIndicators() {
  document.querySelectorAll(".seg").forEach(syncSegIndicator);
}

export function installSegIndicators() {
  document.querySelectorAll(".seg").forEach((seg) => {
    if (!seg.querySelector(".seg-indicator")) {
      const ind = document.createElement("span");
      ind.className = "seg-indicator";
      ind.setAttribute("aria-hidden", "true");
      seg.insertBefore(ind, seg.firstChild);
    }
    seg.addEventListener("click", () => requestAnimationFrame(() => syncSegIndicator(seg)));
  });
  syncSegIndicators();
}
