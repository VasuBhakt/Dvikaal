"""Run baseline / optimized / ablation on the public traces and write the raw results."""
from __future__ import annotations

import gc
import json
import platform
import types
from pathlib import Path

from .metrics import summarize
from .oracle import HFBackend, oracle_for_requests
from .replay import WARMUP_REQUESTS, replay
from .schema import validate_practice

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
WORKLOADS = (("burst", False), ("pressure", True))


def load_target(device="cuda"):
    """Load the pinned target in FP16 with SDPA attention, as the judge does."""
    import torch
    from transformers import Qwen2ForCausalLM

    kwargs = dict(revision=TARGET_REVISION, attn_implementation="sdpa")
    try:
        model = Qwen2ForCausalLM.from_pretrained(TARGET, dtype=torch.float16, **kwargs)
    except TypeError:  # older transformers spell it torch_dtype
        model = Qwen2ForCausalLM.from_pretrained(TARGET, torch_dtype=torch.float16, **kwargs)
    return model.to(device).eval()


def make_context(model, device="cuda"):
    eos = model.config.eos_token_id
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    return types.SimpleNamespace(target=model, device=device, eos_id=int(eos), max_active=8)


def argmax_selfcheck(device):
    """The engine relies on argmax returning the lowest index on exact ties. Verify on this device."""
    import torch

    from twoclocks.runner import greedy_token, greedy_tokens

    row = torch.zeros(151936, dtype=torch.float16, device=device)
    row[[7, 1000, 150000]] = 3.0
    assert greedy_token(row) == 7, "argmax tie-break is not lowest-ID on this device"
    row = torch.full((151936,), -1.0, dtype=torch.float16, device=device)
    assert greedy_token(row) == 0, "argmax tie-break is not lowest-ID on this device"

    batch = torch.full((4, 151936), -1.0, dtype=torch.float16, device=device)
    batch[0, [12, 9000]] = 2.0
    batch[1, [0, 151935]] = 5.0
    batch[2, [42, 43, 44]] = 1.5
    assert greedy_tokens(batch) == [12, 0, 42, 0], "batched argmax tie-break is not lowest-ID"


def environment_info(device):
    import torch
    import transformers

    return {
        "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_revision": TARGET_REVISION,
        "python": platform.python_version(),
    }


def engine_factory(variant, context):
    if variant == "baseline":
        from twoclocks.baseline import BaselineEngine

        return lambda: BaselineEngine(context)
    import submission

    return lambda: submission.make_engine(context, variant)


def _gpu_cleanup(torch, device):
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def run_experiment(model, device, inputs, variants, trials=3, profile=True, log=print):
    import torch

    from twoclocks.runner import ModelRunner

    cuda = str(device).startswith("cuda")
    if cuda:
        argmax_selfcheck(device)
    context = make_context(model, device)
    backend = HFBackend(model, device)
    raw = {"environment": environment_info(device), "workloads": {}}
    oracles, summaries, profiles = {}, {}, {}

    for wname, pressure in WORKLOADS:
        reqs = inputs[wname]
        steady = [r["request_id"] for r in reqs if r.get("steady")]
        log(f"[{wname}] computing independent oracle for {len(reqs)} requests ...")
        oracles[wname] = oracle_for_requests(backend, reqs)
        raw["workloads"][wname], summaries[wname], profiles[wname] = {}, {}, {}

        for variant in variants:
            factory = engine_factory(variant, context)
            log(f"[{wname}] {variant}: warm-up")
            replay(factory, WARMUP_REQUESTS, pressure=False)
            trial_list = []
            for k in range(trials):
                _gpu_cleanup(torch, device)
                if cuda:
                    torch.cuda.reset_peak_memory_stats()  # after warm-up, before the timed replay
                res = replay(factory, reqs, pressure=pressure)
                peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
                if res.violations:
                    raise RuntimeError(f"{wname}/{variant} trial {k}: callback violations: {res.violations}")
                res.trial["peak_allocated_mib"] = peak
                trial_list.append(res.trial)
                log(f"[{wname}] {variant} trial {k + 1}/{trials}: {res.wall_ms:.0f} ms, {res.steps} steps")
            raw["workloads"][wname][variant] = {"trials": trial_list}
            summaries[wname][variant] = summarize(trial_list, oracles[wname], wname, steady)

            if profile:  # separate, clearly labelled pass so the measured trials stay unperturbed
                _gpu_cleanup(torch, device)
                ModelRunner.default_profile = True
                try:
                    res = replay(factory, reqs, pressure=pressure)
                    runner = getattr(res.engine, "runner", None)
                    profiles[wname][variant] = runner.profile_summary() if runner else {}
                finally:
                    ModelRunner.default_profile = False
    return raw, oracles, summaries, profiles


def format_summary(summaries):
    lines = []
    for wname, variants in summaries.items():
        lines.append(f"\n== {wname} (median of trials) ==")
        for variant, s in variants.items():
            m = s["median"]
            parts = [
                f"exact={m['exact_fraction']:.3f}",
                f"makespan={m['makespan_ms']:.0f}ms",
                f"ttft_p95={m['ttft_p95_ms']:.0f}ms",
            ]
            if "worst_gap_p95_ms" in m:
                parts.append(f"worst_gap_p95={m['worst_gap_p95_ms']:.0f}ms")
            if m.get("peak_allocated_mib") is not None:
                parts.append(f"peak={m['peak_allocated_mib']:.0f}MiB")
            lines.append(f"  {variant:<10} " + "  ".join(parts))
    return "\n".join(lines)


def write_outputs(out_path, raw, oracles, summaries, profiles):
    problems = validate_practice(raw, trials=len(next(iter(next(iter(raw["workloads"].values())).values()))["trials"]),
                                 variants=tuple(next(iter(raw["workloads"].values()))))
    if problems:
        raise RuntimeError("practice.json does not match the required layout: " + "; ".join(problems[:5]))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")  # required schema only
    side = out_path.parent
    (side / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    (side / "oracle.json").write_text(json.dumps(oracles) + "\n", encoding="utf-8")
    (side / "profile.json").write_text(json.dumps(profiles, indent=1) + "\n", encoding="utf-8")
