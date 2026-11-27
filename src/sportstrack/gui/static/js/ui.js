/* Toasts, menus and dialogs. */

import { h } from "./dom.js";
import { icon } from "./icons.js";

export function toast(message, { error = false, ms = 3200 } = {}) {
  const host = document.getElementById("toasts");
  const el = h("div", { class: `toast${error ? " error" : ""}`, role: error ? "alert" : "status" },
    icon(error ? "alert" : "check", 18), h("span", {}, message));
  host.append(el);
  setTimeout(() => el.remove(), error ? ms + 2400 : ms);
}

/** A button that opens a small menu of links/actions below it. */
export function menuButton(button, items) {
  const wrap = h("div", { class: "menu-wrap" }, button);
  let menu = null;
  const close = () => { if (menu) { menu.remove(); menu = null; document.removeEventListener("click", outside, true); } };
  const outside = (e) => { if (menu && !wrap.contains(e.target)) close(); };
  button.addEventListener("click", () => {
    if (menu) return close();
    menu = h("div", { class: "menu", role: "menu" }, items(close));
    wrap.append(menu);
    document.addEventListener("click", outside, true);
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  return wrap;
}

/** Show a modal <dialog>; ``build(close)`` returns its content.  Resolves when closed. */
export function openDialog(build, { onClose } = {}) {
  const dlg = document.createElement("dialog");
  const close = (value) => { dlg.close(value); };
  dlg.append(build(close));
  document.body.append(dlg);
  dlg.addEventListener("close", () => { dlg.remove(); if (onClose) onClose(dlg.returnValue); });
  dlg.addEventListener("click", (e) => { if (e.target === dlg) close("dismiss"); });
  dlg.showModal();
  return dlg;
}

/** A labelled switch row used in dialogs and settings. */
export function switchEl(checked, onChange, label) {
  const input = h("input", { type: "checkbox", checked, "aria-label": label || null, onchange: (e) => onChange(e.target.checked) });
  return h("label", { class: "switch" }, input, h("span"));
}
