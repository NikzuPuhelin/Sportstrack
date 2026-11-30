"""NVIDIA GPUs: which are there, which PyTorch build runs on them, what they can do.

``sportstrack gpu`` is the command line; the video generation of :mod:`sportstrack.aivideo` uses the same facts to
fit a model to the card.  Nothing in this package imports PyTorch until it is asked to look at it.
"""

from .arch import ARCHS, Arch, arch_for, guess_cc
from .inventory import GpuInfo, GpuReport, detect_gpus
from .probe import ProbeResult, probe_device
from .torch_build import Finding, TorchAdvice, advise, check_installed, kernels_for

__all__ = [
    "ARCHS",
    "Arch",
    "Finding",
    "GpuInfo",
    "GpuReport",
    "ProbeResult",
    "TorchAdvice",
    "advise",
    "arch_for",
    "check_installed",
    "detect_gpus",
    "guess_cc",
    "kernels_for",
    "probe_device",
]
