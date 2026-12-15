"""Benchmark adapter. The judge imports this file and calls make_engine."""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from twoclocks.engine import BatchedEngine  # noqa: E402


def make_engine(context, variant):
    """Return a fresh engine. Uses context.target, context.device, context.eos_id, context.max_active."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant {variant!r}")
    return BatchedEngine(context, batch_decode=(variant == "optimized"))
