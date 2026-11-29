"""Week-4 benchmarking hooks: per-stage timing and a run summary written next to the outputs."""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any


class StageTimer:
    """Mean time per stage; stages may run on several threads at once."""

    def __init__(self) -> None:
        self._total: dict[str, float] = defaultdict(float)
        self._n: Counter[str] = Counter()
        self._lock = threading.Lock()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            with self._lock:
                self._total[name] += dt
                self._n[name] += 1

    def mean_ms(self) -> dict[str, float]:
        with self._lock:
            return {k: 1000.0 * v / self._n[k] for k, v in self._total.items()}


@dataclass
class RunSummary:
    frames: int = 0
    wall_s: float = 0.0
    fps: float = 0.0  # end-to-end multi-view processing throughput
    stage_ms_mean: dict[str, float] = field(default_factory=dict)
    unique_player_ids: int = 0
    unique_equipment_tracks: int = 0
    events: int = 0
    mean_reproj_error_px: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
