"""Ask the GPU itself what it can do.

A table says what a generation of GPUs *should* do; a few small operations say what this card, this driver and this
PyTorch build *do*: a matrix product, attention and a convolution (the operations of a video model) in each number
format, the 8-bit weight storage that saves memory on any card, and whether 16-bit results agree with 32-bit ones
(some cards, notably the GTX 16 series, give black or green pictures in fp16).  Every test runs on its own and the
failure of one is a result, not a crash.  The planner reads the answers; ``sportstrack gpu --probe`` prints them.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Outcome:
    ok: bool
    ms: float = 0.0
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "ms": round(self.ms, 2),
            **({"message": self.message} if self.message else {}),
        }


@dataclass
class ProbeResult:
    device: str
    name: str = ""
    tests: dict[str, Outcome] = field(default_factory=dict)
    free_gb: float | None = None
    total_gb: float | None = None
    tflops_fp16: float | None = None  # a rough speed of 16-bit matrix products

    def ok(self, *names: str) -> bool:
        return all(self.tests.get(n, Outcome(False)).ok for n in names)

    @property
    def fp16(self) -> bool:
        return self.ok("matmul_fp16", "sdpa_fp16", "conv2d_fp16", "fp16_matches_fp32")

    @property
    def bf16(self) -> bool:
        return self.ok("matmul_bf16", "sdpa_bf16")

    @property
    def video_fp16(self) -> bool:
        return self.fp16 and self.ok("conv3d_fp16")

    @property
    def video_bf16(self) -> bool:
        return self.bf16 and self.ok("conv3d_bf16")

    @property
    def fp8_storage(self) -> bool:
        return self.ok("fp8_storage")

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "name": self.name,
            "free_gb": self.free_gb,
            "total_gb": self.total_gb,
            "tflops_fp16": self.tflops_fp16,
            "fp16": self.fp16,
            "bf16": self.bf16,
            "video_fp16": self.video_fp16,
            "video_bf16": self.video_bf16,
            "fp8_storage": self.fp8_storage,
            "tests": {k: v.to_dict() for k, v in self.tests.items()},
        }


def _sync(torch: Any, device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def probe_device(
    torch: Any, device: str = "cuda:0", *, clock: Callable[[], float] = time.perf_counter
) -> ProbeResult:
    """Run the small tests on ``device`` (a CUDA device, or ``"cpu"`` to try the tests themselves)."""
    out = ProbeResult(device=str(device))
    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        try:
            out.name = str(torch.cuda.get_device_name(device))
            free, total = torch.cuda.mem_get_info(device)
            out.free_gb, out.total_gb = round(free / 2**30, 2), round(total / 2**30, 2)
        except Exception as exc:
            out.tests["memory"] = Outcome(False, message=f"{type(exc).__name__}: {exc}")

    def run(name: str, fn: Callable[[], None]) -> None:
        t0 = clock()
        try:
            fn()
            _sync(torch, device)
            out.tests[name] = Outcome(True, (clock() - t0) * 1000.0)
        except Exception as exc:  # a failed test is the answer
            out.tests[name] = Outcome(
                False,
                (clock() - t0) * 1000.0,
                f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}",
            )

    gen = torch.Generator(device="cpu").manual_seed(0)

    def rnd(*shape: int, dtype: Any = None) -> Any:
        x = torch.randn(*shape, generator=gen)
        x = x.to(device)
        return x if dtype is None else x.to(dtype)

    f32, f16, b16 = torch.float32, torch.float16, torch.bfloat16

    def finite(x: Any) -> None:
        if not bool(torch.isfinite(x.float()).all()):
            raise ValueError("the result has NaN or infinite values")

    def matmul(dtype: Any) -> Callable[[], None]:
        def go() -> None:
            a, b = rnd(256, 256, dtype=dtype), rnd(256, 256, dtype=dtype)
            finite(a @ b)

        return go

    def sdpa(dtype: Any) -> Callable[[], None]:
        def go() -> None:
            q, k, v = (rnd(1, 4, 64, 32, dtype=dtype) for _ in range(3))
            finite(torch.nn.functional.scaled_dot_product_attention(q, k, v))

        return go

    def conv2d(dtype: Any) -> Callable[[], None]:
        def go() -> None:
            x, w = rnd(1, 8, 32, 32, dtype=dtype), rnd(8, 8, 3, 3, dtype=dtype)
            finite(torch.nn.functional.conv2d(x, w, padding=1))

        return go

    def conv3d(dtype: Any) -> Callable[[], None]:
        def go() -> None:
            x, w = rnd(1, 4, 4, 16, 16, dtype=dtype), rnd(4, 4, 3, 3, 3, dtype=dtype)
            finite(torch.nn.functional.conv3d(x, w, padding=1))

        return go

    def agrees() -> None:
        """16-bit and 32-bit give the same answer to a few per cent on the operations of a diffusion model."""
        x, w = rnd(1, 16, 48, 48), rnd(16, 16, 3, 3) * 0.2
        q, k, v = (rnd(1, 4, 96, 32) for _ in range(3))
        ref_c = torch.nn.functional.conv2d(x, w, padding=1)
        ref_a = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        got_c = torch.nn.functional.conv2d(x.to(f16), w.to(f16), padding=1).float()
        got_a = torch.nn.functional.scaled_dot_product_attention(
            q.to(f16), k.to(f16), v.to(f16)
        ).float()
        for ref, got, what in ((ref_c, got_c, "convolution"), (ref_a, got_a, "attention")):
            finite(got)
            err = float((ref - got).abs().max() / (ref.abs().max() + 1e-6))
            if err > 0.05:
                raise ValueError(f"fp16 {what} differs from fp32 by {err:.0%}")

    def fp8() -> None:
        x = rnd(64, 64)
        back = x.to(torch.float8_e4m3fn).to(b16 if is_cuda else f32)
        finite(back)
        err = float((back.float() - x).abs().mean())
        if err > 0.2:
            raise ValueError(f"the 8-bit round trip is off by {err:.2f}")

    run("matmul_fp32", matmul(f32))
    run("matmul_fp16", matmul(f16))
    run("matmul_bf16", matmul(b16))
    run("sdpa_fp16", sdpa(f16))
    run("sdpa_bf16", sdpa(b16))
    run("conv2d_fp16", conv2d(f16))
    run("conv3d_fp16", conv3d(f16))
    run("conv3d_bf16", conv3d(b16))
    run("fp16_matches_fp32", agrees)
    run("fp8_storage", fp8)

    if is_cuda and out.tests.get("matmul_fp16", Outcome(False)).ok:
        try:  # a rough speed: ten products of two 2048 x 2048 matrices
            a, b = rnd(2048, 2048, dtype=f16), rnd(2048, 2048, dtype=f16)
            _ = a @ b
            _sync(torch, device)
            t0 = clock()
            for _ in range(10):
                _ = a @ b
            _sync(torch, device)
            dt = max(clock() - t0, 1e-9)
            out.tflops_fp16 = round(10 * 2 * 2048**3 / dt / 1e12, 1)
        except Exception:
            pass
    return out


__all__ = ["Outcome", "ProbeResult", "probe_device"]
