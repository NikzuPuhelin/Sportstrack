from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from ..config import ExportConfig
from ..types import FrameResult
from .csv_export import CsvExporter
from .json_export import JsonExporter
from .schema import SCHEMA_VERSION, build_metadata, frame_to_dict, to_jsonable
from .tracklog import (
    LOG_FORMAT,
    LOG_VERSION,
    JsonlExporter,
    LogFormatError,
    TrackingLog,
    frame2d_from_dict,
    frame2d_to_dict,
    frame_from_dict,
)


class Exporter(Protocol):
    def write(self, result: FrameResult) -> None: ...

    def close(self) -> None: ...


class MultiExporter:
    """Fan a frame result out to several exporters."""

    def __init__(self, exporters: list[Exporter]):
        self.exporters = exporters

    def write(self, result: FrameResult) -> None:
        for e in self.exporters:
            e.write(result)

    def close(self) -> None:
        for e in self.exporters:
            e.close()


def build_exporters(
    cfg: ExportConfig, out_dir: str | Path, metadata: dict[str, Any]
) -> MultiExporter:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exporters: list[Exporter] = []
    for fmt in cfg.formats:
        if fmt == "json":
            exporters.append(JsonExporter(out / "tracking.json", metadata))
        elif fmt == "csv":
            exporters.append(CsvExporter(out))
        elif fmt == "jsonl":
            exporters.append(JsonlExporter(out / "tracking.jsonl", metadata))
        else:
            raise ValueError(
                f"unknown export format {fmt!r}; expected 'json', 'csv' and/or 'jsonl'"
            )
    return MultiExporter(exporters)


__all__ = [
    "LOG_FORMAT",
    "LOG_VERSION",
    "SCHEMA_VERSION",
    "CsvExporter",
    "Exporter",
    "JsonExporter",
    "JsonlExporter",
    "LogFormatError",
    "MultiExporter",
    "TrackingLog",
    "build_exporters",
    "build_metadata",
    "frame2d_from_dict",
    "frame2d_to_dict",
    "frame_from_dict",
    "frame_to_dict",
    "to_jsonable",
]
