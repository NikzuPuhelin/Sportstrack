/* Runs before first paint (classic script, allowed by the CSP): applies the saved theme and
   accent so the page never flashes the wrong colours.  js/state.js writes "rm.boot". */
(function () {
  var root = document.documentElement;
  try {
    var b = JSON.parse(localStorage.getItem("rm.boot") || "null");
    if (b) {
      if (b.theme) root.setAttribute("data-theme", b.theme);
      if (b.density) root.setAttribute("data-density", b.density);
      if (b.accent) root.style.setProperty("--accent", b.accent);
      return;
    }
  } catch (e) { /* private mode: fall through to the system preference */ }
  if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
    root.setAttribute("data-theme", "dark");
  }
})();
