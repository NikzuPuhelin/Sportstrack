"""Inference device selection."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def resolve_device(requested: str | None) -> str:
    """Map ``None`` / ``"auto"`` to the best available device; pass explicit choices through.

    Order: CUDA GPU, Apple MPS, CPU.  Torch is imported lazily so that CPU-only installs without
    the ``models`` extra can still import the package.
    """
    if requested and requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
