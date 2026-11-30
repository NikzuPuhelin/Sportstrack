"""Argument types of the command line that more than one command uses."""

from __future__ import annotations

import argparse


def size_arg(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected WIDTHxHEIGHT, e.g. 832x480") from None
    if w < 16 or h < 16:
        raise argparse.ArgumentTypeError(f"{text!r}: the picture must be at least 16x16 pixels")
    return w, h


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r}: must be at least 1")
    return value


def positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected a number") from None
    if not value > 0:  # (also rejects nan)
        raise argparse.ArgumentTypeError(f"{text!r}: must be greater than 0")
    return value


def capability_arg(text: str) -> tuple[int, int]:
    """A compute capability: ``8.6``."""
    try:
        major, minor = text.split(".")
        return int(major), int(minor)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected a compute capability such as 8.6"
        ) from None


__all__ = ["capability_arg", "positive_float", "positive_int", "size_arg"]
