"""The installer's payload as WiX source.

Every file is a component of its own with the file as its key path - WiX's own recommendation, so that repair and
upgrade work file by file.  Folders are mirrored as ``Directory`` elements.  Identifiers are made from each path
(case-insensitively, as Windows treats paths), so the same payload always gives the same source and a newer
installer recognises the files of an older one.

Only the standard library is used: this runs on any system, and is tested on Linux.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

NAMESPACE = "http://wixtoolset.org/schemas/v4/wxs"
MAX_IDENTIFIER = 72  # Windows Installer's limit


def identifier(kind: str, relative: str) -> str:
    """A stable identifier for a payload path: ``<kind>_<digest of the path>`` (``kind`` is ``d``, ``c`` or ``f``)."""
    key = relative.replace("\\", "/").strip("/").lower()
    ident = f"{kind}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}"
    assert len(ident) <= MAX_IDENTIFIER
    return ident


@dataclass
class Harvest:
    source: str  # the WiX source
    files: int
    bytes: int
    folders: int


def harvest(
    payload: str | Path,
    roots: Mapping[str, str],
    *,
    group: str = "PayloadFiles",
    source_root: str = "$(var.PayloadDir)",
    exclude: Callable[[str], bool] | None = None,
) -> Harvest:
    """WiX source for every file under ``payload``.

    ``roots`` gives the directory identifiers the product defines for the payload's top-level folders, with ``""``
    for the installation folder itself (``{"": "INSTALLFOLDER", "python": "PYTHONFOLDER"}``); a top-level folder
    without one, and everything below the roots, is defined here.  ``exclude(relative path)`` leaves files out.
    Files are referenced as ``<source_root>\\<relative path>`` - by default through the preprocessor variable
    ``PayloadDir`` (``wix build -d PayloadDir=...``)."""
    base = Path(payload)
    if "" not in roots:
        raise ValueError("roots needs the installation folder's identifier under ''")
    root_ids = {k.lower(): v for k, v in roots.items()}
    components: list[str] = []
    trees: dict[str, list[str]] = {}  # root identifier -> its Directory elements
    counts = {"files": 0, "bytes": 0, "folders": 0}

    def visit(folder: Path, relative: str, depth: int) -> list[str]:
        """Directory elements below ``folder`` (and the components of its files)."""
        lines: list[str] = []
        entries = sorted(os.scandir(folder), key=lambda e: (e.is_dir(), e.name.lower()))
        for entry in entries:
            rel = f"{relative}/{entry.name}" if relative else entry.name
            if entry.is_dir(follow_symlinks=False):
                if rel.lower() in root_ids:
                    trees.setdefault(root_ids[rel.lower()], []).extend(
                        visit(Path(entry.path), rel, 3)
                    )
                    continue
                inner = visit(Path(entry.path), rel, depth + 1)
                if not inner and not _has_files(Path(entry.path), rel, exclude):
                    continue  # nothing to install here (Windows Installer makes no empty folders)
                counts["folders"] += 1
                pad = "  " * depth
                lines.append(
                    f"{pad}<Directory Id={quoteattr(identifier('d', rel))} Name={quoteattr(entry.name)}>"
                )
                lines.extend(inner)
                lines.append(f"{pad}</Directory>")
            elif entry.is_file(follow_symlinks=False):
                if exclude is not None and exclude(rel):
                    continue
                parent = relative
                directory = root_ids.get(parent.lower()) or identifier("d", parent)
                source = f"{source_root}\\" + rel.replace("/", "\\")
                components.append(
                    f'      <Component Id={quoteattr(identifier("c", rel))} Directory={quoteattr(directory)} Guid="*">\n'
                    f'        <File Id={quoteattr(identifier("f", rel))} Source={quoteattr(source)} KeyPath="yes" />\n'
                    f"      </Component>"
                )
                counts["files"] += 1
                counts["bytes"] += entry.stat(follow_symlinks=False).st_size
        return lines

    trees.setdefault(roots[""], []).extend(visit(base, "", 3))
    out = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<!-- Made by packaging/windows/wixgen.py from the payload: do not edit. -->",
        f"<Wix xmlns={quoteattr(NAMESPACE)}>",
        "  <Fragment>",
    ]
    for root_id in sorted(trees):
        if trees[root_id]:
            out.append(f"    <DirectoryRef Id={quoteattr(root_id)}>")
            out.extend(trees[root_id])
            out.append("    </DirectoryRef>")
    out += [
        "  </Fragment>",
        "  <Fragment>",
        f"    <ComponentGroup Id={quoteattr(group)}>",
        *components,
        "    </ComponentGroup>",
        "  </Fragment>",
        "</Wix>",
        "",
    ]
    return Harvest("\n".join(out), counts["files"], counts["bytes"], counts["folders"])


def _has_files(folder: Path, relative: str, exclude: Callable[[str], bool] | None) -> bool:
    for current, _dirs, files in os.walk(folder):
        for name in files:
            rel = os.path.relpath(os.path.join(current, name), folder).replace(os.sep, "/")
            if exclude is None or not exclude(f"{relative}/{rel}"):
                return True
    return False


def comment(text: str) -> str:
    """``text`` as an XML comment (for notes in generated sources)."""
    return f"<!-- {escape(text).replace('--', '- -')} -->"


__all__ = ["Harvest", "comment", "harvest", "identifier"]
