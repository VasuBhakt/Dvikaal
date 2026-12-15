"""Validate results/practice.json against the layout required by the brief."""
from __future__ import annotations

REQUIRED_ENV = ("gpu", "torch", "transformers", "target_revision")
VARIANTS = ("baseline", "optimized", "ablation")
WORKLOADS = ("burst", "pressure")
TRIAL_KEYS = ("peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms")


def validate_practice(raw, trials=3, variants=VARIANTS):
    problems = []
    env = raw.get("environment", {})
    problems += [f"environment.{k} missing" for k in REQUIRED_ENV if k not in env]
    for w in WORKLOADS:
        for v in variants:
            block = raw.get("workloads", {}).get(w, {}).get(v)
            if block is None:
                problems.append(f"workloads.{w}.{v} missing")
                continue
            ts = block.get("trials", [])
            if len(ts) != trials:
                problems.append(f"workloads.{w}.{v}: expected {trials} trials, found {len(ts)}")
            for i, t in enumerate(ts):
                where = f"workloads.{w}.{v}.trials[{i}]"
                problems += [f"{where}.{k} missing" for k in TRIAL_KEYS if k not in t]
                if any(k not in t for k in TRIAL_KEYS):
                    continue
                ids = set(t["token_ids"])
                if ids != set(t["commit_ms"]) or ids != set(t["scheduled_arrival_ms"]):
                    problems.append(f"{where}: request-id keys differ between the three fields")
                    continue
                for rid in ids:
                    c = t["commit_ms"][rid]
                    if len(c) != len(t["token_ids"][rid]):
                        problems.append(f"{where}.{rid}: commit count != token count")
                    if any(b < a for a, b in zip(c, c[1:])):
                        problems.append(f"{where}.{rid}: commit times decrease")
    return problems
