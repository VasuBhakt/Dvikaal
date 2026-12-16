#!/usr/bin/env python
"""Milestone 4: stress-test optimized exactness & latency across the full official envelope on T4.

Tests boundary prompt lengths (1..768), mixed output budgets (1..64), >8 queued requests,
simultaneous/irregular arrivals, repeated prompts, and shared prefixes on Qwen2.5-1.5B FP16.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark"))


def _slice_prompt(pool, idx, length):
    base = pool[idx % len(pool)]
    out = []
    while len(out) < length:
        out.extend(base)
        base = pool[(idx + len(out)) % len(pool)]
    return out[:length]


def build_stress_traces(inputs):
    pool = [r["prompt_ids"] for r in inputs["burst"] + inputs["pressure"]]

    # 1) Burst envelope: 24 requests, boundary lengths, repeated prompts, shared prefixes, outputs 1..64.
    b_lens = [1, 2, 127, 128, 129, 255, 256, 257, 511, 512, 513, 768, 128, 256, 512, 768, 64, 300, 1, 768, 129, 255, 512, 33]
    b_outs = [1, 2, 12, 24, 64, 3, 1, 48, 16, 64, 8, 24, 24, 1, 32, 16, 64, 5, 64, 12, 24, 48, 1, 19]
    b_arrs = [0, 0, 0, 0, 0, 10, 10, 25, 40, 40, 40, 75, 100, 100, 100, 150, 150, 200, 220, 220, 260, 300, 350, 400]
    burst_reqs = []
    for i in range(24):
        if i == 12:
            # Exact duplicate of request 3
            pids = list(burst_reqs[3]["prompt_ids"])
        elif i == 13:
            # Shared 128-token prefix with request 11 + extra tokens
            pids = list(burst_reqs[11]["prompt_ids"][:128]) + _slice_prompt(pool, i, 128)
        else:
            pids = _slice_prompt(pool, i, b_lens[i])
        burst_reqs.append({
            "request_id": f"sb_{i}",
            "arrival_ms": b_arrs[i],
            "prompt_ids": pids,
            "output_tokens": b_outs[i],
        })

    # 2) Pressure envelope: 4 steady streams (mixed lengths, 64 outputs) + 16 delayed boundary requests.
    pressure_reqs = [
        {"request_id": "sp_s0", "arrival_ms": 0, "prompt_ids": _slice_prompt(pool, 0, 128), "output_tokens": 64, "steady": True},
        {"request_id": "sp_s1", "arrival_ms": 0, "prompt_ids": _slice_prompt(pool, 1, 64), "output_tokens": 48, "steady": True},
        {"request_id": "sp_s2", "arrival_ms": 0, "prompt_ids": _slice_prompt(pool, 2, 257), "output_tokens": 32, "steady": True},
        {"request_id": "sp_s3", "arrival_ms": 0, "prompt_ids": _slice_prompt(pool, 3, 129), "output_tokens": 12, "steady": True},
    ]
    d_lens = [768, 768, 513, 255, 1, 128, 768, 512, 127, 257, 768, 640, 128, 511, 2, 768]
    d_outs = [16, 1, 24, 8, 64, 12, 16, 32, 1, 16, 16, 4, 24, 16, 3, 16]
    d_offs = [0, 0, 0, 20, 40, 40, 80, 80, 120, 160, 160, 200, 250, 300, 350, 400]
    for i in range(16):
        pressure_reqs.append({
            "request_id": f"sp_d{i}",
            "arrival_ms": d_offs[i],
            "prompt_ids": _slice_prompt(pool, 4 + i, d_lens[i]),
            "output_tokens": d_outs[i],
        })

    return burst_reqs, pressure_reqs


def _first_mismatch(got, exp):
    for i, (a, b) in enumerate(zip(got, exp)):
        if a != b:
            return i, a, b
    return len(got), None, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--variants", default="baseline,optimized")
    args = p.parse_args()

    if not args.inputs.exists():
        import prepare_inputs
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(prepare_inputs.TARGET, revision=prepare_inputs.TARGET_REVISION)
        manifest = json.loads(prepare_inputs.PUBLIC_DATA.read_text(encoding="utf-8"))
        args.inputs.write_text(json.dumps(prepare_inputs.prepare(manifest, tok), indent=2) + "\n", encoding="utf-8")

    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    burst_reqs, pressure_reqs = build_stress_traces(inputs)

    import torch
    from harness.experiment import argmax_selfcheck, engine_factory, load_target, make_context
    from harness.metrics import burst_metrics, pressure_metrics
    from harness.oracle import HFBackend, oracle_for_requests
    from harness.replay import WARMUP_REQUESTS, replay

    cuda = str(args.device).startswith("cuda")
    if cuda:
        argmax_selfcheck(args.device)
    model = load_target(args.device)
    ctx = make_context(model, args.device)
    backend = HFBackend(model, args.device)
    variants = args.variants.split(",")

    all_ok = True
    for wname, reqs, is_pressure in (("stress_burst", burst_reqs, False), ("stress_pressure", pressure_reqs, True)):
        print(f"\n[{wname}] {len(reqs)} requests — computing oracle ...")
        oracle = oracle_for_requests(backend, reqs)
        steady_ids = [r["request_id"] for r in reqs if r.get("steady")]

        for v in variants:
            factory = engine_factory(v, ctx)
            replay(factory, WARMUP_REQUESTS, pressure=False)
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            res = replay(factory, reqs, pressure=is_pressure)
            res.trial["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else None

            if res.violations:
                all_ok = False
                print(f"  {v}: VIOLATIONS: {res.violations}")
                continue

            m = pressure_metrics(res.trial, oracle, steady_ids) if is_pressure else burst_metrics(res.trial, oracle)
            gap_str = f"  worst_gap_p95={m['worst_gap_p95_ms']:.1f}ms" if is_pressure else ""
            print(
                f"  {v:<10} exact={m['exact_fraction']:.3f}  makespan={m['makespan_ms']:.0f}ms  "
                f"ttft_p95={m['ttft_p95_ms']:.0f}ms{gap_str}  wall={res.wall_ms:.0f}ms  "
                f"peak={m['peak_allocated_mib']:.0f}MiB"
            )
            if m["exact_fraction"] < 1.0:
                all_ok = False
                for rid, exp in oracle.items():
                    got = res.trial["token_ids"].get(rid, [])
                    if got != exp:
                        pos, g_tok, e_tok = _first_mismatch(got, exp)
                        print(f"    MISMATCH {rid}: pos={pos}, got={g_tok}, exp={e_tok}, len_got={len(got)}, len_exp={len(exp)}")

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
