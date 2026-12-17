"""Single-request model execution for the Qwen target.

Every assumption about the Hugging Face API lives in this file so the schedulers
above it stay model-agnostic. One call to ``forward`` is one model forward for
one request. Counters are always on; per-forward CUDA-event timing is opt-in so
the measured trials are not perturbed.
"""
from __future__ import annotations

import contextlib
import time
from collections import Counter, defaultdict


def greedy_token(row) -> int:
    """Greedy next token from a 1-D logits tensor; the lowest ID wins a tie.

    ``torch.argmax`` documents that the first maximal index is returned. The unit
    tests and the harness self-check verify this on the device in use.
    """
    import torch

    return int(torch.argmax(row).item())  # .item() makes the token host-ready


def greedy_tokens(logits_2d) -> list[int]:
    """Greedy next tokens for a (B, vocab) logits tensor in a single host sync."""
    import torch

    return [int(t) for t in torch.argmax(logits_2d, dim=-1).tolist()]


def _kv_pair(cache, layer_idx: int):
    layer = cache.layers[layer_idx]
    return layer.keys, layer.values


class _LayerKV:
    __slots__ = ("keys", "values")

    def __init__(self, keys, values):
        self.keys = keys
        self.values = values


class _FastCache:
    """Lightweight per-request KV container avoiding DynamicCache.update() overhead between batched steps."""

    __slots__ = ("layers",)

    def __init__(self, layers):
        self.layers = layers

    def get_seq_length(self) -> int:
        return self.layers[0].keys.shape[-2] if self.layers else 0


def _as_dynamic_cache(cache):
    if cache is None or not isinstance(cache, _FastCache):
        return cache
    from transformers.cache_utils import DynamicCache

    dc = DynamicCache()
    for layer_idx, layer in enumerate(cache.layers):
        dc.update(layer.keys, layer.values, layer_idx)
    return dc


class ModelRunner:
    default_profile = False  # the harness flips this for its separate profiling pass

    def __init__(self, model, device, profile=None, keep_all_logits=True, verify_margin=0.06):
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
        self.verify_margin = float(verify_margin)
        self.forwards = Counter()
        self.tokens = Counter()
        self.margin_fallbacks = 0
        self._records = []

    def forward(self, ids, cache, kind, want_next=True, ctx=0):
        """Run ``ids`` for one request. Returns ``(next_token_or_None, cache)``.

        ``cache`` is None for a request's first forward; the model then creates it.
        With ``want_next`` the greedy token is computed and synced to the host.
        """
        torch = self._torch
        cache = _as_dynamic_cache(cache)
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
        sdpa_ctx = contextlib.nullcontext()
        if str(self.device).startswith("cuda"):
            from torch.nn.attention import SDPBackend, sdpa_kernel

            sdpa_ctx = sdpa_kernel([SDPBackend.MATH])

        with torch.inference_mode(), sdpa_ctx:
            out = self.model(**kwargs)
            tok = greedy_token(out.logits[0, -1]) if want_next else None
        if self.profile:
            end.record()
            self._records.append((kind, len(ids), ctx, (time.perf_counter() - host0) * 1000.0, start, end))
        self.forwards[kind] += 1
        self.tokens[kind] += len(ids)
        return tok, out.past_key_values

    def forward_batch_decode(self, token_ids: list[int], caches: list, ctx_lens: list[int]):
        """Advance B active decode streams in one forward pass. Returns (tokens, updated_caches)."""
        bsz = len(token_ids)
        if bsz == 0:
            return [], []
        if bsz == 1:
            tok, new_cache = self.forward([token_ids[0]], caches[0], "decode", True, ctx_lens[0])
            return [tok], [new_cache]

        torch = self._torch
        from transformers.cache_utils import DynamicCache

        max_ctx = max(ctx_lens)
        uniform_ctx = min(ctx_lens) == max_ctx
        num_layers = len(caches[0].layers)
        k0, _ = _kv_pair(caches[0], 0)
        _, num_heads, _, head_dim = k0.shape

        batched_cache = DynamicCache()
        for layer_idx in range(num_layers):
            if uniform_ctx:
                ks = [_kv_pair(c, layer_idx)[0] for c in caches]
                vs = [_kv_pair(c, layer_idx)[1] for c in caches]
                k_pad = torch.cat(ks, dim=0)
                v_pad = torch.cat(vs, dim=0)
            else:
                k_pad = torch.zeros((bsz, num_heads, max_ctx, head_dim), dtype=k0.dtype, device=self.device)
                v_pad = torch.zeros_like(k_pad)
                for i, c in enumerate(caches):
                    k_i, v_i = _kv_pair(c, layer_idx)
                    pad = max_ctx - ctx_lens[i]
                    k_pad[i, :, pad:, :] = k_i[0]
                    v_pad[i, :, pad:, :] = v_i[0]
            batched_cache.update(k_pad, v_pad, layer_idx)

        input_ids = torch.tensor([[t] for t in token_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((bsz, max_ctx + 1), dtype=torch.long, device=self.device)
        for i, ctx_i in enumerate(ctx_lens):
            attention_mask[i, max_ctx - ctx_i :] = 1
        position_ids = torch.tensor([[ctx_i] for ctx_i in ctx_lens], dtype=torch.long, device=self.device)
        cache_position = torch.tensor([max_ctx], dtype=torch.long, device=self.device)

        start = end = None
        if self.profile:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            host0 = time.perf_counter()
            start.record()

        sdpa_ctx = contextlib.nullcontext()
        if str(self.device).startswith("cuda"):
            from torch.nn.attention import SDPBackend, sdpa_kernel

            sdpa_ctx = sdpa_kernel([SDPBackend.MATH])

        with torch.inference_mode(), sdpa_ctx:
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache_position=cache_position,
                past_key_values=batched_cache,
                use_cache=True,
            )
            logits_last = out.logits[:, -1, :]
            if self.verify_margin > 0.0 and logits_last.shape[-1] >= 2:
                tok_t = torch.argmax(logits_last, dim=-1)
                top2_vals = torch.topk(logits_last, k=2, dim=-1).values
                flags_t = (top2_vals[:, 0] - top2_vals[:, 1]) < self.verify_margin
                toks_flags = torch.stack([tok_t, flags_t.long()], dim=1).tolist()
                toks = [int(t) for t, _ in toks_flags]
                verify_idxs = [i for i, (_, flag) in enumerate(toks_flags) if flag]
            else:
                toks = greedy_tokens(logits_last)
                verify_idxs = []

        if self.profile:
            end.record()
            self._records.append(("decode_batch", bsz, max_ctx, (time.perf_counter() - host0) * 1000.0, start, end))

        self.forwards["decode"] += 1
        self.tokens["decode"] += bsz

        updated = [None] * bsz
        verify_set = set(verify_idxs)
        for i in verify_idxs:
            self.margin_fallbacks += 1
            exact_tok, exact_cache = self.forward([token_ids[i]], caches[i], "decode", True, ctx_lens[i])
            toks[i] = exact_tok
            updated[i] = exact_cache

        keep_idxs = [i for i in range(bsz) if i not in verify_set]
        if keep_idxs:
            out_cache = out.past_key_values
            kv_out = [_kv_pair(out_cache, layer_idx) for layer_idx in range(num_layers)]
            for i in keep_idxs:
                pad = max_ctx - ctx_lens[i]
                updated[i] = _FastCache(
                    [
                        _LayerKV(k_out[i : i + 1, :, pad:, :], v_out[i : i + 1, :, pad:, :])
                        for k_out, v_out in kv_out
                    ]
                )

        return toks, updated

    def profile_summary(self):
        """GPU time per forward from CUDA events. Call after the replay has finished."""
        summary = {
            "profiled": self.profile,
            "forwards": dict(self.forwards),
            "tokens": dict(self.tokens),
            "margin_fallbacks": self.margin_fallbacks,
        }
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
