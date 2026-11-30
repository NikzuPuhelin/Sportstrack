"""The few things the engine needs from PyTorch, in one place - so a test can put something else there.

Also: which GPU a plan is for.  ``nvidia-smi`` numbers GPUs by PCI bus, CUDA by "fastest first", so the same card can
be 0 for one and 1 for the other; the card is found again in PyTorch by its UUID (or, failing that, its name and size).
"""

from __future__ import annotations

import gc
import os
import re
import sys
from typing import Any

from ...gpu.inventory import GpuInfo, GpuReport
from .base import EngineError


def choose_gpu(report: GpuReport, index: int | None = None) -> GpuInfo:
    """The GPU to generate on: the one asked for, else the visible one with the most free memory."""
    visible = report.visible
    if index is not None:
        for g in report.gpus:
            if g.index == index:
                if not g.visible:
                    raise EngineError(f"GPU {index} is hidden by CUDA_VISIBLE_DEVICES")
                return g
        raise EngineError(
            f"there is no GPU {index} (found: {', '.join(str(g.index) for g in report.gpus) or 'none'})"
        )
    if not visible:
        raise EngineError(
            f"no NVIDIA GPU to generate on: {report.problem or 'none is visible'} - see `sportstrack gpu`"
        )
    return max(visible, key=lambda g: g.free_gb if g.free_gb is not None else (g.memory_gb or 0.0))


class TorchRuntime:
    """PyTorch as the engine uses it."""

    def __init__(self, gpu: GpuInfo | None = None, torch_module: Any = None) -> None:
        if torch_module is None:
            self.configure_environment()
            try:
                import torch as torch_module
            except ImportError as exc:
                raise EngineError(
                    "PyTorch is not installed: `sportstrack gpu --install` prints the command for this machine's GPU, "
                    "then `pip install 'sportstrack[gpu]'`"
                ) from exc
        self.torch = torch_module
        if not self.torch.cuda.is_available():
            raise EngineError("PyTorch cannot use the GPU: run `sportstrack gpu` to see why")
        self.index = self._ordinal(gpu) if gpu is not None else 0
        self.device = f"cuda:{self.index}"
        self.torch.cuda.set_device(self.index)

    @staticmethod
    def configure_environment() -> None:
        """Settings that must be made before CUDA starts: less fragmentation of the GPU's memory (not on Windows)."""
        if sys.platform != "win32":
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    def _ordinal(self, gpu: GpuInfo) -> int:
        torch = self.torch
        n = int(torch.cuda.device_count())
        want = (gpu.uuid or "").removeprefix("GPU-").lower()
        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            uuid = str(getattr(props, "uuid", "") or "").removeprefix("GPU-").lower()
            if want and uuid and want == uuid:
                return i
        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            if str(props.name) == gpu.name and (
                gpu.memory_mb is None or abs(int(props.total_memory) // 2**20 - gpu.memory_mb) < 64
            ):
                return i
        return min(gpu.index, max(n - 1, 0))

    # ---- what the engine asks for
    def dtype(self, name: str) -> Any:
        return {
            "bf16": self.torch.bfloat16,
            "fp16": self.torch.float16,
            "fp32": self.torch.float32,
        }[name]

    def generator(self, seed: int) -> Any:
        return self.torch.Generator(device="cpu").manual_seed(
            int(seed)
        )  # a CPU generator: the same pictures on every GPU

    def is_oom(self, exc: BaseException) -> bool:
        if isinstance(exc, getattr(self.torch.cuda, "OutOfMemoryError", ())):
            return True
        return isinstance(exc, RuntimeError) and bool(
            re.search(
                r"out of memory|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED",
                str(exc),
                re.I,
            )
        )

    def free(self) -> None:
        gc.collect()
        self.torch.cuda.empty_cache()

    def free_gb(self) -> float:
        free, _ = self.torch.cuda.mem_get_info(self.index)
        return free / 2**30

    def peak_gb(self) -> float:
        return self.torch.cuda.max_memory_allocated(self.index) / 2**30

    def reset_peak(self) -> None:
        self.torch.cuda.reset_peak_memory_stats(self.index)

    def tune(self, cc: tuple[int, int] | None) -> None:
        """TensorFloat-32 on Ampere and newer: faster 32-bit maths with the accuracy 16-bit models are used to."""
        if cc is not None and cc >= (8, 0):
            self.torch.backends.cuda.matmul.allow_tf32 = True
            self.torch.backends.cudnn.allow_tf32 = True

    def inference(self) -> Any:
        return self.torch.inference_mode()


__all__ = ["TorchRuntime", "choose_gpu"]
