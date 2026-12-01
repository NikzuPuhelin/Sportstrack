"""The model weights: a list of the ones this project is built and tested with, verified downloads, lookup.

Ultralytics downloads a missing ``yolov8m-pose.pt`` by itself, into the current folder, without checking
what arrives.  A backend that runs unattended wants the opposite: the files in one known folder
(:func:`~sportstrack.backend.paths.models_dir`), fetched once - by the installer, ``sportstrack models fetch``
or, as a last resort, the first session that needs them - and every download compared with the checksum below
before it is used.  The files are Ultralytics' official release assets; the checksums are those of the files the
tracking was developed with.

* ``sportstrack models list``     what is there and what is missing
* ``sportstrack models fetch``    download (the defaults, or the names given)
* ``sportstrack models verify``   check what is there against the list
* offline: ``sportstrack models fetch --from /some/folder`` copies from a folder, ``SPORTSTRACK_MODELS_URL``
  points the download at a mirror inside your network.  A file is never used before it matches.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import ssl
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import paths

logger = logging.getLogger(__name__)

RELEASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
CHUNK = 1 << 20


class WeightsError(RuntimeError):
    """A model file could not be fetched or does not match its checksum."""


@dataclass(frozen=True)
class Weights:
    name: str
    sha256: str
    size: int  # bytes
    role: str  # "pose" (people) or "objects" (balls, rackets ...)
    note: str

    @property
    def mib(self) -> float:
        return self.size / (1 << 20)


MANIFEST: dict[str, Weights] = {
    w.name: w
    for w in (
        Weights(
            "yolov8m-pose.pt",
            "dbe539ea268db2534390942cfdf206e521f376f19e5415967a57f6a2ddfa3c90",
            53266977,
            "pose",
            "people: the default (the accuracy / speed balance the tracking was tuned on)",
        ),
        Weights(
            "yolov8s.pt",
            "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a",
            22588772,
            "objects",
            "balls, rackets ...: the default",
        ),
        Weights(
            "yolov8x.pt",
            "3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8",
            136890692,
            "objects",
            "balls, rackets ...: the largest, for hard footage (slow)",
        ),
        Weights(
            "yolov8s-pose.pt",
            "234314cd8baf62616791aceb9ea6ad5c19f26cf6c0d8f3a1bfce1e23b186cfb3",
            23513657,
            "pose",
            "people: smaller and about twice as fast as the default; finds fewer small people",
        ),
        Weights(
            "yolov8n-pose.pt",
            "c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212",
            6832633,
            "pose",
            "people: the smallest and fastest; for weak machines and large crowds",
        ),
    )
}
DEFAULTS = ("yolov8m-pose.pt", "yolov8s.pt")


# ----------------------------------------------------------------------------- lookup


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def find(
    weights: str | Path, directory: str | Path | Sequence[str | Path] | None = None
) -> Path | None:
    """The file ``weights`` names: an existing path, or a bare name found in ``directory`` (a folder or a list of
    them; by default the models folder and then the model files the installation came with)."""
    name = str(weights)
    path = Path(name).expanduser()
    if path.is_file():
        return path
    if any(sep and sep in name for sep in (os.sep, os.altsep)) or name.startswith("."):
        return None
    if directory is None:
        folders = paths.models_search_path()
    elif isinstance(directory, (str, Path)):
        folders = [Path(directory)]
    else:
        folders = [Path(d) for d in directory]
    for folder in folders:
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def resolve_weights(weights: str | Path, *, fetch_missing: bool = True) -> str:
    """What to hand to the model loader for ``weights``.

    A path that exists is used as it is.  A bare name (``yolov8m-pose.pt``) is looked for in the models
    folder, and - when it is one of the files in :data:`MANIFEST` and ``fetch_missing`` - fetched and
    verified there if it is not.  Anything else, or a download that fails, comes back unchanged, so the
    loader reports it the way it always did."""
    name = str(weights)
    found = find(name)
    if found is not None:
        return str(found)
    if fetch_missing and name in MANIFEST:
        try:
            return str(fetch(name))
        except WeightsError as exc:
            logger.warning("%s", exc)
    return name


# ----------------------------------------------------------------------------- download


def _ssl_context() -> ssl.SSLContext:
    """The default context, plus a certificate bundle given by ``REQUESTS_CA_BUNDLE`` / ``CURL_CA_BUNDLE``
    (what a company proxy usually sets) when ``SSL_CERT_FILE`` - which OpenSSL honours itself - is not."""
    ctx = ssl.create_default_context()
    if not os.environ.get("SSL_CERT_FILE"):
        for var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            bundle = os.environ.get(var)
            if bundle and Path(bundle).is_file():
                ctx.load_verify_locations(cafile=bundle)
                break
    return ctx


def _base(source: str | None) -> str:
    """Where to get files from: ``source`` (a folder or URL), else ``SPORTSTRACK_MODELS_URL``, else the release."""
    base = source or paths.env("MODELS_URL") or RELEASE_URL
    return base if base.endswith(("/", os.sep)) else base + "/"


def fetch(
    name: str,
    destination: str | Path | None = None,
    *,
    source: str | None = None,
    force: bool = False,
    progress: Callable[[int, int], None] | None = None,
    timeout: float = 30.0,
) -> Path:
    """Get ``name`` into the models folder and check it against :data:`MANIFEST`; returns its path.

    The file is written under a temporary name and only moved into place once its size and SHA-256 match, so
    a broken download is never left behind to be used.  ``source`` is a folder or an ``http(s)`` URL
    (default: the official release, or ``SPORTSTRACK_MODELS_URL``).  A file that is already there and
    correct is left alone (``force`` fetches it again)."""
    info = MANIFEST.get(name)
    if info is None:
        raise WeightsError(
            f"{name!r} is not one of the models this backend knows ({', '.join(MANIFEST)}); "
            f"put the file into {paths.models_dir()} yourself"
        )
    dest_dir = Path(destination or paths.models_dir())
    final = dest_dir / name
    if final.is_file() and not force:
        if final.stat().st_size == info.size and sha256_file(final) == info.sha256:
            return final
        logger.warning("%s does not match its checksum; fetching it again", final)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(dest_dir).free
    except OSError as exc:
        raise WeightsError(f"cannot use the models folder {dest_dir}: {exc}") from exc
    if free < info.size * 1.1:
        raise WeightsError(
            f"not enough room for {name} in {dest_dir}: {info.mib:.0f} MiB needed, "
            f"{free / (1 << 20):.0f} MiB free"
        )
    base = _base(source)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=dest_dir)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        digest = hashlib.sha256()
        if base.startswith(("http://", "https://")):
            # (an http mirror is fine: what arrives is checked against the checksum before it is used)
            request = urllib.request.Request(base + name, headers={"User-Agent": "sportstrack"})
            try:
                with (
                    urllib.request.urlopen(
                        request, timeout=timeout, context=_ssl_context()
                    ) as resp,
                    open(tmp, "wb") as out,
                ):
                    total = int(resp.headers.get("Content-Length") or info.size)
                    done = _copy_hashed(resp, out, digest, total, progress)
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                raise WeightsError(f"could not download {name} from {base}: {exc}") from exc
        else:
            src = Path(base.rstrip("/" + os.sep)) / name
            if not src.is_file():
                raise WeightsError(f"{name} is not in {src.parent}")
            with open(src, "rb") as inp, open(tmp, "wb") as out:
                done = _copy_hashed(inp, out, digest, src.stat().st_size, progress)
        if done != info.size:
            raise WeightsError(
                f"{name} is {done} bytes, expected {info.size}: the download is incomplete"
            )
        if digest.hexdigest() != info.sha256:
            raise WeightsError(
                f"{name} does not match its checksum (got {digest.hexdigest()[:12]}..., "
                f"expected {info.sha256[:12]}...): it was changed or damaged - not using it"
            )
        os.chmod(tmp, 0o644)
        os.replace(tmp, final)
        return final
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def _copy_hashed(
    inp: Any, out: Any, digest: Any, total: int, progress: Callable[[int, int], None] | None
) -> int:
    """Copy ``inp`` to ``out`` in pieces, feeding ``digest`` and ``progress``; returns the bytes copied."""
    done = 0
    while chunk := inp.read(CHUNK):
        out.write(chunk)
        digest.update(chunk)
        done += len(chunk)
        if progress:
            progress(done, total)
    return done


# ----------------------------------------------------------------------------- state


@dataclass
class WeightsStatus:
    name: str
    role: str
    present: bool
    path: Path | None
    ok: bool | None  # None: not there (or not on the list) - nothing to compare
    problem: str = ""


def status(
    names: list[str] | None = None, directory: str | Path | None = None
) -> list[WeightsStatus]:
    """For each of ``names`` (default: everything on the list): is it there, and is it the right file?"""
    out = []
    for name in names or list(MANIFEST):
        info = MANIFEST.get(name)
        path = find(name, directory)
        if path is None:
            out.append(WeightsStatus(name, info.role if info else "?", False, None, None))
            continue
        if info is None:
            out.append(WeightsStatus(name, "?", True, path, None, "not on the list: not checked"))
            continue
        if path.stat().st_size != info.size:
            out.append(WeightsStatus(name, info.role, True, path, False, "wrong size"))
        elif sha256_file(path) != info.sha256:
            out.append(WeightsStatus(name, info.role, True, path, False, "checksum differs"))
        else:
            out.append(WeightsStatus(name, info.role, True, path, True))
    return out
