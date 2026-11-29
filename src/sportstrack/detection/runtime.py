"""How fast the models run: the precision they run in, and how the work is shaped.

A convolutional detector in bfloat16 is 2-3x faster than in float32 on a CPU that has the matrix units
for it (Intel AMX / AVX512-BF16: recent Xeons and Core Ultra), with no visible change in what it finds
(on 60 real frames, 99.7 % of the people are found again, keypoints within about a pixel).  On any other CPU
bfloat16 is slower.  ``precision: auto`` therefore uses it on a CPU with AMX, *measures* on one with only
AVX512-BF16 (once, on a small dummy picture) and stays on float32 elsewhere.  GPUs run in half precision.
"""

from __future__ import annotations

import contextlib
import logging
import os
import statistics
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

PRECISIONS = ("auto", "fp32", "bf16")

# The precision picked per (weights, device, image size): the measurement is made once per process.
_CHOICES: dict[tuple, str] = {}


def cpu_bf16() -> str | None:
    """``"amx"`` (Intel AMX: bfloat16 matrix units, far faster than float32), ``"avx512"`` (AVX512-BF16: faster
    in most cases, worth measuring) or ``None``.  Linux only."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("flags"):
                    flags = set(line.partition(":")[2].split())
                    if "amx_bf16" in flags:
                        return "amx"
                    return "avx512" if "avx512_bf16" in flags else None
    except OSError:
        pass
    return None


def cpu_has_bf16() -> bool:
    """Whether this CPU has bfloat16 matrix units of any kind."""
    return cpu_bf16() is not None


def is_cpu(device: str) -> bool:
    return str(device).split(":")[0] == "cpu"


def inference_context(precision: str, device: str) -> Any:
    """The context a prediction runs in (bfloat16 autocast on a CPU that is set to ``bf16``).

    Autocast is per thread: every thread that predicts enters its own."""
    if precision == "bf16" and is_cpu(device):
        import torch

        return torch.autocast("cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def half_kwargs(device: str, precision: str = "auto") -> dict[str, Any]:
    """Prediction arguments that put a CUDA GPU into half precision (nothing for other devices)."""
    if not str(device).startswith("cuda") or precision == "fp32":
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
    except ImportError:
        return {}
    if "quantize" in DEFAULT_CFG_DICT:
        return {"quantize": 16}
    return {"half": True} if "half" in DEFAULT_CFG_DICT else {}


def choose_precision(
    setting: str | None,
    device: str,
    probe: Callable[[str], float],
    key: tuple,
) -> str:
    """``"bf16"`` or ``"fp32"`` for a model on ``device``.

    ``setting`` is ``"auto"``, ``"fp32"`` or ``"bf16"`` (as told).  Automatic: a CPU with AMX gets bfloat16
    (it is 2-3x faster there, every time), one with only AVX512-BF16 is *measured* once - ``probe(precision)``
    returns the seconds one prediction takes - and one without bfloat16 units stays on float32."""
    setting = (setting or "auto").lower()
    if setting not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)} (got {setting!r})")
    if not is_cpu(device) or setting == "fp32":
        return "fp32"
    if setting == "bf16":
        return "bf16"
    if key in _CHOICES:
        return _CHOICES[key]
    kind = cpu_bf16()
    choice = "fp32"
    if kind == "amx":
        choice = "bf16"
    elif kind == "avx512":
        try:
            t32, t16 = probe("fp32"), probe("bf16")
        except Exception:
            logger.warning("could not time bfloat16 for %s; using float32", key[0], exc_info=True)
        else:
            choice = "bf16" if t16 < 0.8 * t32 else "fp32"
            logger.info(
                "%s: float32 %.0f ms, bfloat16 %.0f ms per picture -> %s",
                key[0], 1000 * t32, 1000 * t16, choice,
            )  # fmt: skip
    _CHOICES[key] = choice
    return choice


def time_predictions(predict: Callable[[], Any], runs: int = 3, warmup: int = 1) -> float:
    """Median seconds one call of ``predict`` takes."""
    for _ in range(warmup):
        predict()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        predict()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def group_by_shape(images: list[Any]) -> list[list[int]]:
    """Indices of ``images`` grouped by picture size, so every batch is one shape: a batch of mixed
    sizes is padded to a square and costs more than the pictures one by one."""
    groups: dict[tuple, list[int]] = {}
    for i, img in enumerate(images):
        groups.setdefault(tuple(img.shape), []).append(i)
    return list(groups.values())


def auto_workers(device: str) -> int:
    """How many pictures to predict at the same time when nobody said: one per CPU core (at most 8) - the
    cores of a CPU scale far better across pictures than inside one - and one on a GPU, which is kept busy
    by batching."""
    return max(1, min(8, os.cpu_count() or 1)) if is_cpu(device) else 1


def set_intra_op_threads(workers: int) -> None:
    """Share the CPU between ``workers`` predictions at the same time: each gets its share of the cores.

    Ultralytics puts the thread count of torch back to *its* default (one core fewer than the machine has)
    every time it sets up a predictor, which would make every one of ``workers`` predictions use nearly all
    the cores and fight for them - so its default is changed too."""
    try:
        import torch
    except ImportError:
        return
    n = max(1, (os.cpu_count() or 1) // max(1, workers))
    torch.set_num_threads(n)
    try:
        import ultralytics.utils.torch_utils as torch_utils

        if hasattr(torch_utils, "NUM_THREADS"):
            torch_utils.NUM_THREADS = n
    except ImportError:
        pass
