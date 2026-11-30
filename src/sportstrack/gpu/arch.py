"""What each generation of NVIDIA GPU can do, by compute capability.

The compute capability (``8.6`` ...) is what a CUDA program is built for: a PyTorch build contains kernels for a
list of them (``sm_80 sm_86 sm_90 ...``) and a GPU whose capability is not on the list cannot run it ("no kernel
image is available for execution on the device").  The table also says which number formats the generation computes
in: ``bf16`` is native from Ampere (8.0) on, ``fp8`` math from Ada (8.9) on.  fp8 *storage* - keeping weights in 8
bits and computing in 16 - works on every GPU, because only the conversion runs.

The facts are NVIDIA's public ones; the names of the cards are examples, not a list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CC = tuple[int, int]


@dataclass(frozen=True)
class Arch:
    cc: CC
    name: str  # "Ampere"
    examples: str  # cards of the generation, for people
    fp16: str  # how fast fp16 maths is: "fast" (tensor cores / full rate), "slow" (1/64 rate or emulated)
    bf16: bool  # native bfloat16 maths
    fp8: bool  # fp8 tensor-core maths
    flash_attention: bool  # FlashAttention-2 kernels (Ampere and newer)

    @property
    def sm(self) -> str:
        return f"sm_{self.cc[0]}{self.cc[1]}"


def _a(cc: CC, name: str, examples: str, fp16: str, bf16: bool = False, fp8: bool = False) -> Arch:
    return Arch(cc, name, examples, fp16, bf16, fp8, flash_attention=cc >= (8, 0))


ARCHS: dict[CC, Arch] = {
    a.cc: a
    for a in (
        _a((3, 0), "Kepler", "GTX 600/700 series, Tesla K10", "none"),
        _a((3, 5), "Kepler", "GTX 780 Ti, Tesla K20/K40", "none"),
        _a((3, 7), "Kepler", "Tesla K80", "none"),
        _a((5, 0), "Maxwell", "GTX 750 Ti, GTX 850M", "slow"),
        _a((5, 2), "Maxwell", "GTX 900 series, Titan X (Maxwell), Tesla M40", "slow"),
        _a((5, 3), "Maxwell", "Jetson Nano, Tegra X1", "fast"),
        _a((6, 0), "Pascal", "Tesla P100", "fast"),
        _a((6, 1), "Pascal", "GTX 10 series, Titan X/Xp (Pascal), Tesla P4/P40", "slow"),
        _a((6, 2), "Pascal", "Jetson TX2", "fast"),
        _a((7, 0), "Volta", "Tesla V100, Titan V", "fast"),
        _a((7, 2), "Volta", "Jetson Xavier", "fast"),
        _a((7, 5), "Turing", "RTX 20 series, GTX 16 series, Tesla T4, Quadro RTX", "fast"),
        _a((8, 0), "Ampere", "A100, A30", "fast", bf16=True),
        _a((8, 6), "Ampere", "RTX 30 series, A10, A40, A2, RTX A-series", "fast", bf16=True),
        _a((8, 7), "Ampere", "Jetson Orin", "fast", bf16=True),
        _a(
            (8, 9),
            "Ada Lovelace",
            "RTX 40 series, L4, L40, RTX Ada-series",
            "fast",
            bf16=True,
            fp8=True,
        ),
        _a((9, 0), "Hopper", "H100, H200, GH200", "fast", bf16=True, fp8=True),
        _a((10, 0), "Blackwell", "B100, B200, GB200", "fast", bf16=True, fp8=True),
        _a((10, 3), "Blackwell Ultra", "B300, GB300", "fast", bf16=True, fp8=True),
        _a((11, 0), "Blackwell", "Jetson Thor", "fast", bf16=True, fp8=True),
        _a((12, 0), "Blackwell", "RTX 50 series, RTX PRO Blackwell", "fast", bf16=True, fp8=True),
        _a((12, 1), "Blackwell", "GB10 (DGX Spark)", "fast", bf16=True, fp8=True),
    )
}


def arch_for(cc: CC | None) -> Arch | None:
    """The generation of a compute capability; one this table does not know yet gets its newest known relative
    (so a GPU newer than the table is treated like the latest generation, not like nothing)."""
    if cc is None:
        return None
    if cc in ARCHS:
        return ARCHS[cc]
    older = [a for a in ARCHS.values() if a.cc <= cc]
    if not older:
        return None
    best = max(older, key=lambda a: a.cc)
    return Arch(cc, best.name, best.examples, best.fp16, best.bf16, best.fp8, best.flash_attention)


# ----------------------------------------------------------------------------- names, for drivers that do not say

# (pattern on the card's name, compute capability).  Only a fallback for `nvidia-smi` versions that cannot report
# the capability and for machines where PyTorch is not there to ask; the first match wins.
_NAME_RULES: tuple[tuple[str, CC], ...] = (
    (r"\bGB10\b", (12, 1)),
    (r"\b(B300|GB300)\b", (10, 3)),
    (r"\b(B200|B100|GB200)\b", (10, 0)),
    (r"RTX 50\d\d(?! Ada)|RTX PRO .*Blackwell|\bRTX PRO [4-6]000\b", (12, 0)),
    (r"\b(H100|H200|H800|H20|GH200)\b", (9, 0)),
    (r"\bL4\b|\bL40S?\b|RTX 40\d\d|RTX (\d{4}|A\d{4}) Ada|\bRTX 6000 Ada\b|\bRTX [2-5]000 Ada\b", (8, 9)),
    (r"\bA100\b|\bA30\b|\bA800\b", (8, 0)),
    (r"RTX 30\d\d|\bA10G?\b|\bA40\b|\bA16\b|\bA2\b|RTX A\d{4}|\bA(10|40)\b", (8, 6)),
    (r"RTX 20\d\d|GTX 16\d\d|\bT4\b|TITAN RTX|Quadro RTX|\bT400\b|\bT600\b|\bT1000\b|\bT2000\b", (7, 5)),
    (r"\bV100\b|TITAN V\b|Quadro GV100", (7, 0)),
    (r"\bP100\b", (6, 0)),
    (r"GTX 10\d\d|TITAN X ?\(Pascal\)|TITAN Xp|\bP40\b|\bP4\b|\bP6000\b|\bP5000\b|\bP4000\b|\bP2000\b|\bP1000\b|MX[123]\d0", (6, 1)),
    (r"GTX 9\d\d|GTX TITAN X\b|GTX 750|\bM40\b|\bM60\b|\bM4000\b", (5, 2)),
    (r"GTX [67]\d\d\b|\bK[12468]0?\b|\bK80\b", (3, 5)),
)  # fmt: skip


def guess_cc(name: str) -> CC | None:
    """The compute capability a card's name implies (``None`` when it is not a name this knows)."""
    for pattern, cc in _NAME_RULES:
        if re.search(pattern, name, re.IGNORECASE):
            return cc
    return None


def is_gtx16(name: str) -> bool:
    """GTX 16-series cards (no tensor cores): fp16 is known to give black or green pictures in several image and
    video models, so those run their picture decoder in fp32."""
    return bool(re.search(r"GTX 16\d\d", name, re.IGNORECASE))


__all__ = ["ARCHS", "CC", "Arch", "arch_for", "guess_cc", "is_gtx16"]
