#!/usr/bin/env python
"""Teacher-forced T4 exactness & latency probe for batched decode (B=2, 4, 8).

Compares ModelRunner.forward_batch_decode against single-request ModelRunner.forward
on mixed-length prompts from public-inputs.json, reporting:
  - argmax mismatches
  - max absolute logit difference
  - smallest top-1 / top-2 margin on single-request logits
  - mean batched decode GPU time (ms) vs single-request decode
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark"))


def _clone_cache(cache):
    from transformers.cache_utils import DynamicCache

    cloned = DynamicCache()
    for l_idx, layer in enumerate(cache.layers):
        cloned.update(layer.keys.clone(), layer.values.clone(), l_idx)
    return cloned


def _prefill_128(runner, prompt_ids):
    pos, cache, tok = 0, None, None
    while pos < len(prompt_ids):
        chunk = prompt_ids[pos : pos + 128]
        final = pos + len(chunk) >= len(prompt_ids)
        tok, cache = runner.forward(chunk, cache, "prefill", want_next=final, ctx=pos)
        pos += len(chunk)
    return tok, cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if not args.inputs.exists():
        import prepare_inputs
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(prepare_inputs.TARGET, revision=prepare_inputs.TARGET_REVISION)
        manifest = json.loads(prepare_inputs.PUBLIC_DATA.read_text(encoding="utf-8"))
        args.inputs.write_text(json.dumps(prepare_inputs.prepare(manifest, tok), indent=2) + "\n", encoding="utf-8")

    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))

    import torch
    from harness.experiment import argmax_selfcheck, load_target
    from twoclocks.runner import ModelRunner

    if args.device.startswith("cuda"):
        argmax_selfcheck(args.device)

    model = load_target(args.device)

    # Pick 8 diverse prompts covering lengths 128, 256, 512, 768.
    burst = inputs["burst"]
    pressure = inputs["pressure"]
    pool = [
        burst[0]["prompt_ids"],      # 128
        burst[1]["prompt_ids"],      # 512
        burst[3]["prompt_ids"],      # 256
        pressure[4]["prompt_ids"],   # 768
        burst[4]["prompt_ids"],      # 128
        burst[5]["prompt_ids"],      # 512
        burst[6]["prompt_ids"],      # 256
        pressure[5]["prompt_ids"],   # 768
    ]
    print("Probe prompt lengths:", [len(x) for x in pool])

    captured = []
    handle = model.register_forward_hook(lambda _m, _inp, out: captured.append(out.logits[:, -1, :].detach()))
    try:
        # 1) Generate single-request reference caches, tokens, and logits for all 8 prompts.
        single_runner = ModelRunner(model, args.device, profile=True)
        init_toks, init_caches = [], []
        oracle_steps = [[] for _ in pool]  # per prompt: list of (tok_in, expected_tok, single_logits_row)

        for idx, prompt in enumerate(pool):
            captured.clear()
            t0, c0 = _prefill_128(single_runner, prompt)
            init_toks.append(t0)
            init_caches.append(_clone_cache(c0))
            captured.clear()

            tok, cache = t0, c0
            ctx = len(prompt)
            for _ in range(args.steps):
                next_tok, cache = single_runner.forward([tok], cache, "decode", want_next=True, ctx=ctx)
                logits_row = captured.pop(0)[0].clone()
                oracle_steps[idx].append((tok, next_tok, logits_row))
                tok = next_tok
                ctx += 1

        single_mean = single_runner.profile_summary()["by_shape"]["decode:1"]["gpu_ms_mean"]
        print(f"\nSingle decode:1 mean GPU time: {single_mean:.2f} ms")

        # 2) Warm up batched decode at B=8 once before timing.
        warm_runner = ModelRunner(model, args.device, profile=False)
        warm_caches = [_clone_cache(c) for c in init_caches]
        warm_runner.forward_batch_decode(list(init_toks), warm_caches, [len(x) for x in pool])
        captured.clear()

        # 3) Teacher-forced batched decode probe for B = 2, 4, 8.
        for bsz in (2, 4, 8):
            idxs = list(range(bsz))
            b_caches = [_clone_cache(init_caches[i]) for i in idxs]
            ctx_lens = [len(pool[i]) for i in idxs]
            batch_runner = ModelRunner(model, args.device, profile=True)

            mismatches = 0
            max_logit_diff = 0.0
            min_margin = float("inf")
            total_preds = 0

            for step in range(args.steps):
                in_toks = [oracle_steps[i][step][0] for i in idxs]
                exp_toks = [oracle_steps[i][step][1] for i in idxs]
                ref_logits = torch.stack([oracle_steps[i][step][2] for i in idxs])

                captured.clear()
                pred_toks, b_caches = batch_runner.forward_batch_decode(in_toks, b_caches, ctx_lens)
                batch_logits = captured.pop(0)

                diff = (batch_logits - ref_logits).abs().max().item()
                max_logit_diff = max(max_logit_diff, diff)

                top2 = torch.topk(ref_logits, k=2, dim=-1).values
                step_min_margin = (top2[:, 0] - top2[:, 1]).min().item()
                min_margin = min(min_margin, step_min_margin)

                for p_tok, e_tok in zip(pred_toks, exp_toks):
                    total_preds += 1
                    if p_tok != e_tok:
                        mismatches += 1

                ctx_lens = [c + 1 for c in ctx_lens]

            prof = batch_runner.profile_summary()
            batch_mean = prof["by_shape"][f"decode_batch:{bsz}"]["gpu_ms_mean"]
            print(
                f"B={bsz} (lengths {[len(pool[i]) for i in idxs]}): "
                f"mismatches={mismatches}/{total_preds}, "
                f"max_logit_diff={max_logit_diff:.5f}, "
                f"min_top1_top2_margin={min_margin:.5f}, "
                f"gpu_ms_mean={batch_mean:.2f} ms"
            )
    finally:
        handle.remove()


if __name__ == "__main__":
    main()
