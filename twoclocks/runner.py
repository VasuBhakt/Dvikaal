"""Single-request model execution for the Qwen target.

Every assumption about the Hugging Face API lives in this file so the schedulers
above it stay model-agnostic. One call to ``forward`` is one model forward for
one request. Counters are always on; per-forward CUDA-event timing is opt-in so
the measured trials are not perturbed.
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict


def greedy_token(row) -> int:
    """Greedy next token from a 1-D logits tensor; the lowest ID wins a tie.

    ``torch.argmax`` documents that the first maximal index is returned. The unit
    tests and the harness self-check verify this on the device in use.
    """
    import torch

    return int(torch.argmax(row).item())  # .item() makes the token host-ready


class ModelRunner:
    default_profile = False  # the harness flips this for its separate profiling pass

    def __init__(self, model, device, profile=None, keep_all_logits=True):
        import torch

        self._torch = torch
        self.model = model
        self.device = device
        if profile is None:
            profile = ModelRunner.default_profile
        self.profile = bool(profile) and str(device).startswith("cuda")
        # Reference behaviour: full logits on every forward. Setting this False skips
        # the unused lm_head work on non-final prefill chunks (KV values are unaffected).
        self.keep_all_logits = keep_all_logits
        self.forwards = Counter()
        self.tokens = Counter()
        self._records = []

    def forward(self, ids, cache, kind, want_next=True, ctx=0):
        """Run ``ids`` for one request. Returns ``(next_token_or_None, cache)``.

        ``cache`` is None for a request's first forward; the model then creates it.
        With ``want_next`` the greedy token is computed and synced to the host.
        """
        torch = self._torch
        x = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        kwargs = dict(input_ids=x, past_key_values=cache, use_cache=True)
        if not want_next and not self.keep_all_logits:
            kwargs["logits_to_keep"] = 1
        start = end = None
        if self.profile:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            host0 = time.perf_counter()
            start.record()
        with torch.inference_mode():
            out = self.model(**kwargs)
            tok = greedy_token(out.logits[0, -1]) if want_next else None
        if self.profile:
            end.record()
            self._records.append((kind, len(ids), ctx, (time.perf_counter() - host0) * 1000.0, start, end))
        self.forwards[kind] += 1
        self.tokens[kind] += len(ids)
        return tok, out.past_key_values

    def profile_summary(self):
        """GPU time per forward from CUDA events. Call after the replay has finished."""
        summary = {"profiled": self.profile, "forwards": dict(self.forwards), "tokens": dict(self.tokens)}
        if not self._records:
            return summary
        self._torch.cuda.synchronize()
        rows = [
            {"kind": k, "tokens": n, "ctx": c, "host_ms": h, "gpu_ms": s.elapsed_time(e)}
            for k, n, c, h, s, e in self._records
        ]
        shapes = defaultdict(list)
        kinds = defaultdict(float)
        for r in rows:
            shapes[f"{r['kind']}:{r['tokens']}"].append(r["gpu_ms"])
            kinds[r["kind"]] += r["gpu_ms"]
        summary["by_shape"] = {
            k: {"count": len(v), "gpu_ms_mean": sum(v) / len(v), "gpu_ms_total": sum(v)}
            for k, v in sorted(shapes.items())
        }
        summary["gpu_ms_by_kind"] = dict(kinds)
        summary["records"] = rows
        return summary
