"""Streaming JSON exporter: frames are written as they are produced (constant memory)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..types import FrameResult
from .schema import SCHEMA_VERSION, event_to_dict, frame_to_dict, to_jsonable


class JsonExporter:
    def __init__(self, path: str | Path, metadata: dict[str, Any]):
        self.path = Path(path)
        self._fh = open(self.path, "w", encoding="utf-8")  # noqa: SIM115 - streamed, closed in close()
        self._first = True
        self._events: list[dict[str, Any]] = []
        version, meta = json.dumps(SCHEMA_VERSION), json.dumps(to_jsonable(metadata))
        self._fh.write(f'{{"schema_version": {version}, "metadata": {meta}, "frames": [\n')

    def write(self, result: FrameResult) -> None:
        if not self._first:
            self._fh.write(",\n")
        self._first = False
        self._fh.write(json.dumps(frame_to_dict(result), allow_nan=False))
        self._events.extend(event_to_dict(e) for e in result.events)

    def close(self) -> None:
        if self._fh.closed:
            return
        self._fh.write('\n], "events": ' + json.dumps(self._events, allow_nan=False) + "}\n")
        self._fh.close()
