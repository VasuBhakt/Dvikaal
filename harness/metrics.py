"""Metrics computed from raw trial records (the same dicts that go into results/practice.json)."""
from __future__ import annotations


def nearest_rank(values, pct=95):
    """Nearest-rank percentile: the value at one-based index ceil(pct/100 * n). Integer arithmetic, no float error."""
    xs = sorted(values)
    if not xs:
        raise ValueError("no values")
    k = (pct * len(xs) + 99) // 100
    return xs[max(k, 1) - 1]


def median(values):
    xs = sorted(values)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def ttft_ms(trial):
    """Per request: first commit time minus scheduled release time."""
    return {rid: c[0] - trial["scheduled_arrival_ms"][rid] for rid, c in trial["commit_ms"].items()}


def makespan_ms(trial):
    """Final commit time minus the earliest scheduled arrival."""
    return max(c[-1] for c in trial["commit_ms"].values()) - min(trial["scheduled_arrival_ms"].values())


def max_gap_ms(commits):
    return max(b - a for a, b in zip(commits, commits[1:]))


def exact_fraction(trial, oracle):
    """Fraction of requests whose full token sequence (and count) equals the oracle's."""
    return sum(trial["token_ids"].get(rid) == toks for rid, toks in oracle.items()) / len(oracle)


def burst_metrics(trial, oracle):
    return {
        "exact_fraction": exact_fraction(trial, oracle),
        "makespan_ms": makespan_ms(trial),
        "ttft_p95_ms": nearest_rank(ttft_ms(trial).values()),
        "peak_allocated_mib": trial.get("peak_allocated_mib"),
    }


def pressure_metrics(trial, oracle, steady_ids):
    gaps = {rid: max_gap_ms(trial["commit_ms"][rid]) for rid in steady_ids}
    return {
        "exact_fraction": exact_fraction(trial, oracle),
        "makespan_ms": makespan_ms(trial),
        "ttft_p95_ms": nearest_rank(ttft_ms(trial).values()),
        "worst_gap_p95_ms": nearest_rank(gaps.values()),
        "steady_max_gap_ms": gaps,
        "peak_allocated_mib": trial.get("peak_allocated_mib"),
    }


def summarize(trials, oracle, kind, steady_ids=()):
    """Per-trial metrics plus the median of every scalar metric across trials."""
    fn = (lambda t: pressure_metrics(t, oracle, steady_ids)) if kind == "pressure" else (lambda t: burst_metrics(t, oracle))
    per_trial = [fn(t) for t in trials]
    scalars = [k for k, v in per_trial[0].items() if isinstance(v, (int, float))]
    return {"per_trial": per_trial, "median": {k: median([m[k] for m in per_trial]) for k in scalars}}
