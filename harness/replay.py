"""Practice replay driver following the participant brief.

Warm-up and fresh-engine handling live in the caller. This module replays one trace:
due arrivals are passed in scheduled order (ties by fixture order), every commit is
timestamped inside the callback, and the driver waits when no work remains.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

MAX_COMMITS_PER_STEP = 8

WARMUP_REQUESTS = [
    {"request_id": "warm-0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "warm-1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]


class ReplayError(RuntimeError):
    pass


@dataclass
class ReplayResult:
    trial: dict
    violations: list = field(default_factory=list)
    steps: int = 0
    trigger_ms: float | None = None
    wall_ms: float = 0.0
    engine: object = None


def replay(engine_factory, requests, *, pressure=False, deadline_s=90.0, clock=time.perf_counter, sleep=time.sleep):
    """Replay ``requests`` (dicts: request_id, arrival_ms, prompt_ids, output_tokens, optional steady).

    In ``pressure`` mode the non-steady requests are held back until the first instant any
    steady stream commits its fourth token; their offsets then become absolute times.
    """
    reqs = [dict(r) for r in requests]
    fixture = {r["request_id"]: i for i, r in enumerate(reqs)}
    by_id = {r["request_id"]: r for r in reqs}
    budget = {rid: int(r["output_tokens"]) for rid, r in by_id.items()}
    steady = {r["request_id"] for r in reqs if r.get("steady")} if pressure else set()
    delayed = [r for r in reqs if pressure and r["request_id"] not in steady]

    scheduled, future = {}, []
    for r in reqs:
        if pressure and r["request_id"] not in steady:
            continue
        scheduled[r["request_id"]] = float(r["arrival_ms"])
        future.append((float(r["arrival_ms"]), fixture[r["request_id"]], r["request_id"]))
    future.sort()

    tokens = {rid: [] for rid in budget}
    commits = {rid: [] for rid in budget}
    released, violations = set(), []
    state = {"trigger_ms": None, "step_commits": {}}

    engine = engine_factory()  # fresh engine state, built before the clock starts
    t0 = clock()

    def now():
        return (clock() - t0) * 1000.0

    def emit(rid, tok):
        t = now()  # timestamp first: the token is host-ready when emit is called
        if not isinstance(rid, str) or rid not in released:
            violations.append(f"emit for unknown or unreleased request {rid!r}")
            return
        if type(tok) is not int:
            violations.append(f"{rid}: token id must be a python int, got {type(tok).__name__}")
            return
        if len(tokens[rid]) >= budget[rid]:
            violations.append(f"{rid}: emitted more than its budget of {budget[rid]} tokens")
            return
        state["step_commits"][rid] = state["step_commits"].get(rid, 0) + 1
        if state["step_commits"][rid] > MAX_COMMITS_PER_STEP:
            violations.append(f"{rid}: more than {MAX_COMMITS_PER_STEP} commits in one step call")
        tokens[rid].append(tok)
        commits[rid].append(t)
        if pressure and state["trigger_ms"] is None and rid in steady and len(tokens[rid]) == 4:
            state["trigger_ms"] = t
            for r in delayed:
                sched = t + float(r["arrival_ms"])
                scheduled[r["request_id"]] = sched
                future.append((sched, fixture[r["request_id"]], r["request_id"]))
            future.sort()

    def complete():
        return all(len(tokens[rid]) >= budget[rid] for rid in budget)

    def wait_until(target_ms):
        while True:
            remaining = target_ms - now()
            if remaining <= 0:
                return
            sleep(max(remaining - 1.0, 0.0) / 1000.0)  # coarse sleep, then yield-spin for the last ms

    steps = 0
    while True:
        t_ms = now()
        if t_ms > deadline_s * 1000.0:
            raise ReplayError(f"replay exceeded the {deadline_s:.0f}s deadline")
        due = []
        while future and future[0][0] <= t_ms:
            due.append(future.pop(0))
        pending = any(len(tokens[rid]) < budget[rid] for rid in released)
        if not due and not pending:
            if complete() and not future:
                break
            if not future:
                raise ReplayError("no pending work and no scheduled arrivals, but token budgets are incomplete")
            wait_until(future[0][0])
            continue
        arrivals = []
        for sched, _, rid in due:
            released.add(rid)
            r = by_id[rid]
            arrivals.append(
                {"request_id": rid, "arrival_ms": sched, "prompt_ids": list(r["prompt_ids"]), "output_tokens": budget[rid]}
            )
        state["step_commits"] = {}
        engine.step(arrivals, emit)
        steps += 1

    wall = now()
    trial = {
        "peak_allocated_mib": None,  # filled by the harness on a GPU
        "token_ids": tokens,
        "scheduled_arrival_ms": {rid: scheduled[rid] for rid in budget},
        "commit_ms": commits,
    }
    return ReplayResult(trial, violations, steps, state["trigger_ms"], wall, engine)
