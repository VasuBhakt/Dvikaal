"""Benchmark adapter. The judge imports this file and calls make_engine."""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from twoclocks.baseline import BaselineEngine  # noqa: E402


def make_engine(context, variant):
    """Return a fresh engine. Uses context.target, context.device, context.eos_id, context.max_active."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant {variant!r}")
    # PLACEHOLDER: no mechanism exists yet, so both variants are the reference baseline.
    # When the optimization lands, "optimized" enables it and "ablation" disables exactly that one mechanism.
    return BaselineEngine(context)
