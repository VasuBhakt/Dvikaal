#!/usr/bin/env python
"""Diagnose exactness differences between batched decode and single-request oracle on stress_pressure."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark"))

from stress_envelope import build_stress_traces  # noqa: E402


def main():
    import torch
    from harness.experiment import load_target, make_context
    from harness.oracle import HFBackend, oracle_for_requests
    from harness.replay import replay
    from twoclocks.engine import BatchedEngine
    from twoclocks.runner import ModelRunner

    inputs = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    _, pressure_reqs = build_stress_traces(inputs)

    model = load_target("cuda")
    ctx = make_context(model, "cuda")
    oracle = oracle_for_requests(HFBackend(model, "cuda"), pressure_reqs)

    margins = []
    mismatches = []

    class DiagRunner(ModelRunner):
        def forward_batch_decode(self, token_ids, caches, ctx_lens):
            # Capture batched logits and compare every item against B=1 from the same pre-step cache.
            if len(token_ids) <= 1:
                return super().forward_batch_decode(token_ids, caches, ctx_lens)

            captured = []
            h = self.model.register_forward_hook(lambda _m, _inp, out: captured.append(out.logits[:, -1, :].detach()))
            try:
                b_toks, b_caches = super().forward_batch_decode(token_ids, caches, ctx_lens)
                b_logits = captured[0]
            finally:
                h.remove()

            top2 = torch.topk(b_logits, k=2, dim=-1).values
            row_margins = (top2[:, 0] - top2[:, 1]).tolist()
            margins.extend(row_margins)

            # Check each row against B=1 on the exact pre-step cache (without mutating b_caches).
            for i, (tok_in, cache_i, ctx_i, b_tok, m) in enumerate(zip(token_ids, caches, ctx_lens, b_toks, row_margins)):
                x = torch.tensor([[tok_in]], dtype=torch.long, device=self.device)
                # Clone cache_i minimally by reading layers without mutating original
                from transformers.cache_utils import DynamicCache
                from twoclocks.runner import _kv_pair, greedy_token

                tmp = DynamicCache()
                for l_idx in range(len(cache_i.layers)):
                    k, v = _kv_pair(cache_i, l_idx)
                    tmp.update(k.clone(), v.clone(), l_idx)
                with torch.inference_mode():
                    s_out = self.model(input_ids=x, past_key_values=tmp, use_cache=True)
                    s_logits = s_out.logits[0, -1]
                s_tok = greedy_token(s_logits)
                if s_tok != b_tok or m < 0.10:
                    s_top2 = torch.topk(s_logits, k=2).values
                    s_margin = (s_top2[0] - s_top2[1]).item()
                    diff = (b_logits[i] - s_logits).abs().max().item()
                    entry = {
                        "batch_size": len(token_ids),
                        "ctx_len": ctx_i,
                        "b_tok": b_tok,
                        "s_tok": s_tok,
                        "b_margin": round(m, 5),
                        "s_margin": round(s_margin, 5),
                        "max_logit_diff": round(diff, 5),
                    }
                    if s_tok != b_tok:
                        mismatches.append(entry)
                    print("LOW_MARGIN/DIFF:", entry)
            return b_toks, b_caches

    res = replay(
        lambda: BatchedEngine(ctx, batch_decode=True, runner=DiagRunner(model, "cuda", verify_margin=0.0)),
        pressure_reqs,
        pressure=True,
    )
    print(f"\nTotal batched decode tokens: {len(margins)}")
    for thr in (0.02, 0.04, 0.06, 0.08, 0.10):
        cnt = sum(1 for m in margins if m < thr)
        print(f"  margin < {thr:.2f}: {cnt}/{len(margins)} ({100*cnt/max(len(margins),1):.2f}%)")
    print(f"Step-level B=1 vs B=batch mismatches: {len(mismatches)}")
    for rid, exp in oracle.items():
        got = res.trial["token_ids"][rid]
        if got != exp:
            print(f"Final mismatch {rid}: got={got}, exp={exp}")


if __name__ == "__main__":
    main()
