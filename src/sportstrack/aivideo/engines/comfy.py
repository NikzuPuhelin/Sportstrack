"""The ComfyUI bridge: generate the clips of a pack with a workflow of your own on a ComfyUI server.

ComfyUI runs on every NVIDIA GPU it can find - it manages the card's memory itself (offloading, 8-bit and GGUF
weights, tiled decoding) and has workflows for nearly every video model.  So this is the bridge for models and
settings the local engine does not know: export your working workflow in *API format* (Settings -> enable the dev
mode options, then "Save (API Format)"), write ``{pose}``, ``{prompt}``, ``{seed}`` ... where the clip's values go,
and ``sportstrack aivideo run PACK --engine comfyui --workflow wf.json`` uploads each clip's control videos to the
server, fills the workflow in, queues it, waits and takes the video that comes out.

Placeholders (a string that is exactly ``{seed}`` becomes the number; ``{prompt}`` inside a longer text is replaced
in the text): ``{pose} {depth} {boxes} {proxy} {trail} {topdown} {source} {first_frame} {reference_1..3}`` (files:
uploaded, replaced by the name the server gives them), ``{prompt} {negative} {movement}`` (``{movement}``: the
players', the ball's and the camera's movement the tracking measured, in sentences) and ``{seed} {frames} {fps}
{width} {height} {index} {first_frame_index} {strength}`` (the frame of the clip the first frame shows - a chained
one lies on the overlap; how strictly to follow the skeletons, 0.7..1.0 from how well the clip was tracked).

The protocol (``/prompt``, ``/history``, ``/view``, ``/upload/image``, ``/system_stats``, ``/object_info``) is
ComfyUI's own; the client here is checked against a stand-in server in the tests, not against ComfyUI itself.
"""

from __future__ import annotations

import contextlib
import copy
import json
import mimetypes
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..motion import reference_strength
from .base import ClipJob, EngineError, Progress, read_frames, write_frames

FILE_KEYS = ("pose", "depth", "boxes", "proxy", "trail", "topdown", "source", "first_frame")
REFERENCE_KEYS = ("reference_1", "reference_2", "reference_3")
TEXT_KEYS = ("prompt", "negative", "movement")
NUMBER_KEYS = {
    "seed": int, "frames": int, "width": int, "height": int, "index": int, "fps": float, "first_frame_index": int,
    "strength": float,
}  # fmt: skip
PLACEHOLDERS = (*FILE_KEYS, *REFERENCE_KEYS, *TEXT_KEYS, *NUMBER_KEYS)
VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".mkv", ".gif", ".avi")
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


class ComfyError(EngineError):
    """The ComfyUI server said no, or is not there."""


# ----------------------------------------------------------------------------- the server


class ComfyClient:
    """ComfyUI's HTTP API, with nothing but the standard library."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8188",
        *,
        token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        if urllib.parse.urlsplit(base_url).scheme not in ("http", "https"):
            raise ComfyError(
                f"{base_url!r} is not an http:// or https:// address of a ComfyUI server"
            )
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.client_id = uuid.uuid4().hex

    def _open(self, req: urllib.request.Request) -> bytes:
        for k, v in self.headers.items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise ComfyError(f"{req.full_url} answered {exc.code}: {body[:600]}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise ComfyError(
                f"cannot reach the ComfyUI server at {self.base}: {getattr(exc, 'reason', exc)} - is it running (and --server right)?"
            ) from exc

    def get_json(self, path: str) -> Any:
        return json.loads(self._open(urllib.request.Request(self.base + path)).decode("utf-8"))

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        raw = self._open(req)
        return json.loads(raw.decode("utf-8")) if raw else {}

    def system_stats(self) -> dict[str, Any]:
        return self.get_json("/system_stats")

    def object_info(self) -> dict[str, Any]:
        return self.get_json("/object_info")

    def upload(self, path: Path, name: str, subfolder: str = "sportstrack") -> str:
        """Put a file in the server's input folder; the name to refer to it by (``subfolder/name``)."""
        boundary = "----sportstrack" + uuid.uuid4().hex
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        parts: list[bytes] = []
        for key, value in (("type", "input"), ("overwrite", "true"), ("subfolder", subfolder)):
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
            )
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode()
        )
        parts.append(path.read_bytes())
        parts.append(f"\r\n--{boundary}--\r\n".encode())
        req = urllib.request.Request(
            self.base + "/upload/image",
            data=b"".join(parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        reply = json.loads(self._open(req).decode("utf-8"))
        sub = reply.get("subfolder") or ""
        return f"{sub}/{reply['name']}" if sub else str(reply["name"])

    def queue(self, workflow: dict[str, Any]) -> str:
        try:
            reply = self.post_json("/prompt", {"prompt": workflow, "client_id": self.client_id})
        except ComfyError as exc:
            raise ComfyError(_explain_prompt_error(str(exc))) from exc
        if reply.get("node_errors"):
            raise ComfyError(_node_errors(reply["node_errors"]))
        return str(reply["prompt_id"])

    def history(self, prompt_id: str) -> dict[str, Any]:
        return self.get_json(f"/history/{urllib.parse.quote(prompt_id)}").get(prompt_id, {})

    def view(self, filename: str, subfolder: str = "", kind: str = "output") -> bytes:
        q = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": kind})
        return self._open(urllib.request.Request(f"{self.base}/view?{q}"))

    def interrupt(self) -> None:
        with contextlib.suppress(ComfyError):
            self.post_json("/interrupt", {})


def _node_errors(errors: dict[str, Any]) -> str:
    lines = []
    for node_id, info in errors.items():
        what = "; ".join(
            e.get("message", "") + (f" ({e.get('details')})" if e.get("details") else "")
            for e in info.get("errors", [])
        )
        lines.append(f"node {node_id} ({info.get('class_type', '?')}): {what}")
    return "ComfyUI rejected the workflow: " + " | ".join(lines)


def _explain_prompt_error(text: str) -> str:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            body = json.loads(m.group(0))
            if body.get("node_errors"):
                return _node_errors(body["node_errors"])
            err = body.get("error")
            if isinstance(err, dict):
                return f"ComfyUI rejected the workflow: {err.get('message', '')} {err.get('details', '')}".strip()
        except ValueError:
            pass
    return text


# ----------------------------------------------------------------------------- the workflow


def load_workflow(path: str | Path) -> dict[str, Any]:
    try:
        wf = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ComfyError(f"cannot read the workflow {path}: {exc}") from exc
    if (
        not isinstance(wf, dict)
        or not wf
        or not all(isinstance(n, dict) and "class_type" in n for n in wf.values())
    ):
        raise ComfyError(
            f"{path} is not a workflow in API format (a JSON object of nodes with a class_type each): in ComfyUI turn on the "
            "dev mode options in the settings and use 'Save (API Format)', not 'Save'"
        )
    return wf


def placeholders_in(workflow: dict[str, Any]) -> dict[str, int]:
    """The placeholders a workflow uses (``{name}`` in the values of its nodes) and how often."""
    found: dict[str, int] = {}
    for node in workflow.values():
        for value in (node.get("inputs") or {}).values():
            if isinstance(value, str):
                for name in _PLACEHOLDER.findall(value):
                    found[name] = found.get(name, 0) + 1
    return found


def fill_workflow(
    workflow: dict[str, Any],
    texts: dict[str, str],
    numbers: dict[str, int | float],
    files: dict[str, str],
) -> dict[str, Any]:
    """A copy of ``workflow`` with the clip's values in.  A value that is exactly a placeholder gets the value's
    own type (a seed is a number); a placeholder inside a longer text is replaced in the text."""
    values: dict[str, Any] = {**texts, **numbers, **files}
    out = copy.deepcopy(workflow)
    for node in out.values():
        inputs = node.get("inputs") or {}
        for key, value in list(inputs.items()):
            if not isinstance(value, str):
                continue
            whole = _PLACEHOLDER.fullmatch(value)
            if whole and whole.group(1) in PLACEHOLDERS:
                name = whole.group(1)
                if name not in values:
                    raise ComfyError(
                        f"the workflow uses {{{name}}} but this clip has nothing for it"
                    )
                inputs[key] = values[name]
            else:

                def sub(m: re.Match[str]) -> str:
                    name = m.group(1)
                    if name not in PLACEHOLDERS:
                        return m.group(0)  # not ours: {a|b} and friends belong to ComfyUI
                    if name not in values:
                        raise ComfyError(
                            f"the workflow uses {{{name}}} but this clip has nothing for it"
                        )
                    return str(values[name])

                inputs[key] = _PLACEHOLDER.sub(sub, value)
    return out


def find_video_outputs(entry: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The video files a finished prompt wrote: ``(node id, {filename, subfolder, type})``, in node order."""
    found: list[tuple[str, dict[str, Any]]] = []
    outputs = entry.get("outputs") or {}
    for node_id in sorted(outputs, key=lambda k: (0, int(k)) if str(k).isdigit() else (1, str(k))):
        for items in outputs[node_id].values():
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and str(it.get("filename", "")).lower().endswith(
                        VIDEO_SUFFIXES
                    ):
                        found.append((str(node_id), it))
    return found


def check_workflow(workflow: dict[str, Any], client: ComfyClient | None = None) -> dict[str, Any]:
    """What a workflow needs and whether the server has it (``client``: ask the server; ``None``: only read the file)."""
    used = placeholders_in(workflow)
    report: dict[str, Any] = {
        "nodes": len(workflow),
        "placeholders": used,
        "unknown_placeholders": sorted(n for n in used if n not in PLACEHOLDERS),
        "files_needed": sorted(n for n in used if n in FILE_KEYS or n in REFERENCE_KEYS),
        "class_types": sorted({n["class_type"] for n in workflow.values()}),
        "problems": [],
    }
    if not any(n in used for n in ("prompt", "seed")) and not report["files_needed"]:
        report["problems"].append(
            "the workflow has no placeholder at all: every clip would be the same (write {pose}, {prompt}, {seed} ... where the clip's values go)"
        )
    if client is not None:
        stats = client.system_stats()
        report["devices"] = [
            {
                "name": d.get("name"),
                "vram_gb": round((d.get("vram_total") or 0) / 2**30, 1),
                "vram_free_gb": round((d.get("vram_free") or 0) / 2**30, 1),
            }
            for d in stats.get("devices", [])
        ]
        known = set(client.object_info())
        report["missing_nodes"] = sorted(c for c in report["class_types"] if c not in known)
        if report["missing_nodes"]:
            report["problems"].append(
                f"the server has no node of the types {', '.join(report['missing_nodes'])}: install the custom nodes the workflow came with"
            )
    return report


# ----------------------------------------------------------------------------- the engine


class ComfyEngine:
    """Generate the clips of a pack with a workflow on a ComfyUI server."""

    name = "comfyui"

    def __init__(
        self,
        workflow: str | Path,
        *,
        server: str = "http://127.0.0.1:8188",
        token: str | None = None,
        output_node: str | None = None,
        timeout_s: float = 3600.0,
        poll_s: float = 2.0,
        progress: Progress | None = None,
        client: ComfyClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.workflow_path = Path(workflow)
        self.client = client or ComfyClient(server, token=token)
        self.output_node, self.timeout_s, self.poll_s = output_node, timeout_s, poll_s
        self.say: Progress = progress or (lambda _m: None)
        self.sleep, self.clock = sleep, clock
        self.workflow: dict[str, Any] = {}
        self.devices: list[dict[str, Any]] = []

    def describe(self) -> str:
        gpu = (
            f" on {self.devices[0]['name']}" if self.devices and self.devices[0].get("name") else ""
        )
        return f"ComfyUI at {self.client.base}{gpu}, workflow {self.workflow_path.name}"

    def start(self, manifest: dict[str, Any]) -> None:
        self.workflow = load_workflow(self.workflow_path)
        report = check_workflow(self.workflow, self.client)
        self.devices = report.get("devices", [])
        for d in self.devices:
            self.say(
                f"ComfyUI server GPU: {d['name']}, {d['vram_gb']} GB ({d['vram_free_gb']} GB free)"
            )
        for name in report["unknown_placeholders"]:
            self.say(
                f"note: {{{name}}} in the workflow is not one of the placeholders ({', '.join(PLACEHOLDERS)}); it is left as it is"
            )
        if report["problems"]:
            raise ComfyError("; ".join(report["problems"]))
        have = set(manifest["output"]["controls"]) | {"source", "first_frame"}
        missing = [
            n
            for n in report["files_needed"]
            if n in FILE_KEYS and n not in have and n != "first_frame"
        ]
        if missing:
            raise ComfyError(
                f"the workflow needs {', '.join('{' + m + '}' for m in missing)} and the pack has only {', '.join(sorted(manifest['output']['controls']))}"
            )

    def _upload_files(self, job: ClipJob, wanted: set[str]) -> dict[str, str]:
        pack = job.clip_dir.parent.parent.name
        files: dict[str, str] = {}
        sources: dict[str, Path | None] = {
            k: job.controls.get(k) for k in FILE_KEYS if k != "first_frame"
        }
        sources["first_frame"] = job.first_frame
        for i, ref in enumerate(job.references[:3], 1):
            sources[f"reference_{i}"] = ref
        for key in sorted(wanted):
            path = sources.get(key)
            if path is None or not Path(path).is_file():
                raise ComfyError(
                    f"{job.name}: the workflow uses {{{key}}} and this clip has no such file"
                    + (
                        " (make the pack with --video)"
                        if key in ("first_frame", "source") or key.startswith("reference")
                        else ""
                    )
                )
            files[key] = self.client.upload(
                Path(path), f"sportstrack_{pack}_{job.name}_{key}{Path(path).suffix}"
            )
        return files

    def generate(self, job: ClipJob) -> None:
        if not self.workflow:
            raise ComfyError("the engine has not been started")
        wanted = {
            n for n in placeholders_in(self.workflow) if n in FILE_KEYS or n in REFERENCE_KEYS
        }
        files = self._upload_files(job, wanted)
        numbers: dict[str, int | float] = {
            "seed": job.seed,
            "frames": job.frames,
            "width": job.size[0],
            "height": job.size[1],
            "index": job.index,
            "fps": job.fps,
            "first_frame_index": job.first_frame_index,
            "strength": reference_strength(job.quality),
        }
        texts = {"prompt": job.prompt, "negative": job.negative, "movement": job.movement}
        filled = fill_workflow(self.workflow, texts, numbers, files)
        prompt_id = self.client.queue(filled)
        entry = self._wait(prompt_id, job.name)
        outputs = find_video_outputs(entry)
        if self.output_node is not None:
            outputs = [o for o in outputs if o[0] == str(self.output_node)]
        if not outputs:
            raise ComfyError(
                f"{job.name}: the workflow finished but wrote no video (outputs: {sorted(entry.get('outputs') or {})}); "
                "end it with a node that saves a video (Save Video, VHS Video Combine ...) or name it with --output-node"
            )
        node_id, item = outputs[-1]
        data = self.client.view(
            item["filename"], item.get("subfolder", ""), item.get("type", "output")
        )
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / ("clip" + Path(item["filename"]).suffix)
            raw.write_bytes(data)
            frames = read_frames(raw, job.size)
            write_frames(
                frames, job.out, job.size, job.fps, comment="AI-generated; ComfyUI; sportstrack"
            )
        self.say(f"{job.name}: {len(frames)} frames from node {node_id} ({item['filename']})")

    def _wait(self, prompt_id: str, name: str) -> dict[str, Any]:
        t0 = self.clock()
        while True:
            entry = self.client.history(prompt_id)
            status = (entry.get("status") or {}) if entry else {}
            if entry and status.get("status_str") == "error":
                raise ComfyError(f"{name}: ComfyUI failed: {_execution_error(status)}")
            if entry and (status.get("completed") or (not status and entry.get("outputs"))):
                return entry
            if self.clock() - t0 > self.timeout_s:
                self.client.interrupt()
                raise ComfyError(
                    f"{name}: ComfyUI did not finish in {self.timeout_s:.0f} s (interrupted)"
                )
            self.sleep(self.poll_s)

    def close(self) -> None:
        return None


def _execution_error(status: dict[str, Any]) -> str:
    for kind, data in status.get("messages") or []:
        if kind == "execution_error" and isinstance(data, dict):
            text = f"{data.get('node_type', '?')} (node {data.get('node_id', '?')}): {data.get('exception_message', '').strip()}"
            if "out of memory" in text.lower():
                text += " - the card ran out of memory: use a lighter workflow (8-bit or GGUF weights, tiled VAE) or make the pack with a smaller picture or fewer frames"
            return text
    return "no reason given"


__all__ = [
    "PLACEHOLDERS",
    "ComfyClient",
    "ComfyEngine",
    "ComfyError",
    "check_workflow",
    "fill_workflow",
    "find_video_outputs",
    "load_workflow",
    "placeholders_in",
]
