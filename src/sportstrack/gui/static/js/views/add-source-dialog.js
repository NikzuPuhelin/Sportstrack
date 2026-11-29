/* "Add a source": a stream address or the path of a video file. */

import { api } from "../api.js";
import { h } from "../dom.js";
import { icon } from "../icons.js";
import { refreshSources } from "../state.js";
import { openDialog, toast } from "../ui.js";

export function openAddSourceDialog({ onAdded } = {}) {
  let target = "";
  let name = "";
  const errorBox = h("div", { class: "hint", style: { color: "var(--danger)", flex: "1", alignSelf: "center" }, role: "alert" });
  return openDialog((close) => {
    const submit = h("button", { type: "submit", class: "btn btn-primary" }, icon("plus", 16), "Add source");
    const form = h("form", { class: "dialog", onsubmit: async (e) => {
      e.preventDefault();
      errorBox.textContent = "";
      if (!target.trim()) { errorBox.textContent = "Enter a stream address or the path of a video file."; return; }
      submit.disabled = true;
      try {
        const r = await api.post("/api/sources", { target: target.trim(), name: name.trim() || null });
        toast(r.message);
        await refreshSources();
        close("added");
        if (onAdded) onAdded(r);
      } catch (err) {
        errorBox.textContent = err.message;
        submit.disabled = false;
      }
    } },
      h("div", { class: "dialog-head" }, h("h2", { style: { fontSize: "20px" } }, "Add a source"),
        h("p", {}, "A network camera or stream, or a video file. Cameras plugged into this computer are found by themselves.")),
      h("div", { class: "dialog-body" },
        h("div", { class: "field" }, h("label", { for: "src-target" }, "Stream address or file"),
          h("input", { id: "src-target", class: "input mono", placeholder: "rtsp://192.168.1.20:554/stream1", autocomplete: "off", spellcheck: "false", autofocus: true,
            oninput: (e) => (target = e.target.value) }),
          h("div", { class: "hint" }, "rtsp://, rtmp://, http:// or https:// streams, or the full path of a video file such as /home/me/match.mp4. A password in the address is kept private.")),
        h("div", { class: "field" }, h("label", { for: "src-name" }, "Name (optional)"),
          h("input", { id: "src-name", class: "input", placeholder: "Front door", autocomplete: "off", oninput: (e) => (name = e.target.value) }),
          h("div", { class: "hint" }, "Only sources that are connected are shown. A stream that does not answer right now is remembered and appears here when it does."))),
      h("div", { class: "dialog-foot" }, errorBox, h("button", { type: "button", class: "btn btn-ghost", onclick: () => close("cancel") }, "Cancel"), submit));
    return form;
  });
}
