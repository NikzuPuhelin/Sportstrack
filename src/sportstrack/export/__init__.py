from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from ..config import ExportConfig
from ..types import FrameResult
from .csv_export import CsvExporter
from .json_export import JsonExporter
from .schema import SCHEMA_VERSION, build_metadata, frame_to_dict, to_jsonable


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
        else:
            raise ValueError(f"unknown export format {fmt!r}; expected 'json' and/or 'csv'")
    return MultiExporter(exporters)


__all__ = [
    "SCHEMA_VERSION",
    "CsvExporter",
    "Exporter",
    "JsonExporter",
    "MultiExporter",
    "build_exporters",
    "build_metadata",
    "frame_to_dict",
    "to_jsonable",
]
