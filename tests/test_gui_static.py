"""Consistency checks on the front-end files (no browser needed)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from sportstrack.gui.app import STATIC_DIR

JS = sorted(STATIC_DIR.rglob("*.js"))
CSS = sorted(STATIC_DIR.rglob("*.css"))
ROOT = Path(__file__).resolve().parents[1]


def text(p):
    return p.read_text(encoding="utf-8")


def test_the_expected_files_ship():
    names = {p.relative_to(STATIC_DIR).as_posix() for p in STATIC_DIR.rglob("*") if p.is_file()}
    for need in [
        "index.html", "favicon.svg", "css/tokens.css", "css/base.css", "css/components.css", "css/views.css",
        "js/boot.js", "js/main.js", "js/api.js", "js/charts.js", "js/state.js", "js/views/live.js", "js/views/replay.js",
        "fonts/inter-latin-400-normal.woff2", "fonts/inter-latin-500-normal.woff2", "fonts/inter-latin-600-normal.woff2", "fonts/OFL.txt",
    ]:  # fmt: skip
        assert need in names, need
    assert "OFL" in text(STATIC_DIR / "fonts" / "OFL.txt")  # the font's licence travels with it


def test_package_data_includes_the_front_end():
    assert "gui/static/**/*" in text(ROOT / "pyproject.toml")


@pytest.mark.parametrize("path", JS, ids=lambda p: p.relative_to(STATIC_DIR).as_posix())
def test_module_imports_resolve(path):
    src = text(path)
    for spec in re.findall(r'(?:from|import)\s*\(?\s*["\'](\.{1,2}/[^"\']+)["\']', src):
        assert (path.parent / spec).resolve().is_file(), f"{path.name} imports missing {spec}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("path", JS, ids=lambda p: p.relative_to(STATIC_DIR).as_posix())
def test_javascript_parses(path):
    flag = [] if path.name == "boot.js" else ["--input-type=module"]
    r = subprocess.run(
        ["node", "--check", *flag, "-"] if flag else ["node", "--check", "-"],
        input=text(path),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr


def test_every_icon_used_is_defined():
    defined = set(
        re.findall(
            r'^\s*"?([a-z][a-z0-9-]*)"?:\s*[\'"`]<',
            text(STATIC_DIR / "js" / "icons.js"),
            flags=re.M,
        )
    )
    assert {"logo", "live", "camera", "play", "pause", "download", "chevron-down"} <= defined
    used = set()
    for p in JS:
        used |= set(re.findall(r'\bicon\(\s*"([a-z0-9-]+)"', text(p)))
        used |= set(re.findall(r'\bicon:\s*"([a-z0-9-]+)"', text(p)))
        used |= set(
            re.findall(r'\[\s*"[a-z]+"\s*,\s*"[^"]*"\s*,\s*"([a-z-]+)"\s*\]', text(p))
            if p.name == "settings.js"
            else []
        )
    assert used and used <= defined, f"undefined icons: {sorted(used - defined)}"


def test_page_is_csp_clean():
    html = text(STATIC_DIR / "index.html")
    assert not re.search(r"<script(?![^>]*\bsrc=)", html), (
        "inline <script> would be blocked by the CSP"
    )
    assert not re.search(r"\son[a-z]+\s*=", html) and "style=" not in html
    assert '<meta name="viewport"' in html and "<title>ReplayMaster</title>" in html
    assert 'src="/js/boot.js"' in html and 'type="module" src="/js/main.js"' in html


def test_innerhtml_is_only_used_for_static_svg():
    allowed = {"icons.js", "live.js", "sessions.js"}
    for p in JS:
        if "innerHTML" in text(p):
            assert p.name in allowed, f"{p.name} writes innerHTML"
    for name in ("live.js", "sessions.js"):  # only through the svgFrom() helper, fed by constants
        calls = re.findall(r"svgFrom\(([^)]*)\)", text(STATIC_DIR / "js" / "views" / name))
        assert all(c.strip() in {"PITCH_ART", "EMPTY_ART", "markup"} for c in calls), calls
    assert "innerHTML" not in "".join(
        text(p)
        for p in JS
        if p.name in {"replay.js", "settings.js", "cameras.js", "start-dialog.js", "dom.js"}
    )


def test_no_remote_assets_so_it_works_offline():
    for p in [*CSS, *JS, STATIC_DIR / "index.html"]:
        src = text(p)
        for url in re.findall(r"https?://[^\s\"')]+", src):
            assert "w3.org" in url or "localhost" in url, f"{p.name} references {url}"


def test_css_variables_used_are_defined():
    css = "\n".join(text(p) for p in CSS)
    js = "\n".join(text(p) for p in JS)
    defined = (
        set(re.findall(r"(--[a-z0-9-]+)\s*:", css))
        | set(re.findall(r'setProperty\("(--[a-z-]+)"', js))
        | {"--swatch"}
    )
    used = set(re.findall(r"var\((--[a-z0-9-]+)", css + js))
    assert used <= defined, f"undefined CSS variables: {sorted(used - defined)}"


def test_static_class_names_have_styles():
    css = "\n".join(text(p) for p in CSS)
    known = set(re.findall(r"\.([a-zA-Z][\w-]*)", css))
    # classes that are state hooks / semantic markers without their own rule
    free = {
        "num",
        "mono",
        "grow",
        "off",
        "sub",
        "name",
        "val",
        "when",
        "what",
        "t",
        "r",
        "k-label",
        "k-value",
        "k-unit",
        "v",
        "art",
        "ctl",
        "unit",
        "row",
        "ticks",
        "stat-note",
        "faint",
        "mod-dot",
    }
    missing = {}
    for p in JS:
        for lit in re.findall(r'class:\s*"([^"$`]+)"', text(p)):
            for token in lit.split():
                if token not in known and token not in free:
                    missing.setdefault(token, p.name)
    assert not missing, f"classes without CSS: {missing}"
