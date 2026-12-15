# Drafts on Two Clocks — Design & Verification Plan

This document specifies the **Milestone 2** optimization design, pre-implementation exactness probes, ablation setup, and correctness checks based on our measured Colab T4 baseline.

---

## 1. Observed Baseline Evidence (Colab NVIDIA T4)

From our two baseline runs on `Qwen/Qwen2.5-1.5B` (FP16, SDPA, `PyTorch 2.12.0+cu126`, `Transformers 5.15.1`):

| Metric (Median of 3 trials) | Burst (Run 1 / Run 2) | Streaming Pressure (Run 1 / Run 2) |
| --- | --- | --- |
| `exact_fraction` | `1.0` / `1.0` | `1.0` / `1.0` |
| `ttft_p95_ms` | `8,461` / `8,061` ms | `12,353` / `11,808` ms |
| `worst_gap_p95_ms` | — | `405.6` / `406.2` ms |
| `makespan_ms` | `11,801` / `11,277` ms | `13,754` / `13,155` ms |
| `peak_allocated_mib` | `3,071.0` MiB | `3,080.8` MiB |

### Profiling Breakdown (`results/profile.json`)
- **Burst:** `276` `decode:1` forwards (`38.15 ms` mean, `10,528.6 ms` total) vs. `30` `prefill:128` forwards (`39.10 ms` mean, `1,173.0 ms` total).
- **Pressure:** `308` `decode:1` forwards (`37.67 ms` mean, `11,603.8 ms` total) vs. `52` `prefill:128` forwards (`37.67 ms` mean, `1,959.0 ms` total).

### Bottleneck Diagnosis
On a T4, reading the ~3 GB FP16 model weights dominates single-request execution (~38 ms per forward regardless of whether 1 token or 128 tokens are processed). Decoding up to 8 active streams one-by-one costs `8 × ~38 ms ≈ 304 ms` per step, which drives both:
1. **Pressure worst inter-token gap** (~406 ms per step when 8 requests are active).
2. **Burst p95 TTFT** (~8.1–8.5 s because prefill chunks wait behind up to 8 sequential decode forwards).

---

## 2. Design Decisions & Scope

Because the scoring formula caps latency points at a 2× speedup ($20 \times \min(1, B / (2T))$), **batched decode alone** is expected to saturate both families (~2.4 s vs. ~8.1 s Burst TTFT; ~80 ms vs. ~406 ms Pressure gap) without extra scheduling complexity:

- **Keep FIFO admission and FIFO prefill order:** In Burst (`n = 12`, and any `n <= 20`), nearest-rank p95 TTFT is the *maximum* wait. FIFO minimizes worst-case wait, whereas SRPF risks starving longer early prompts and violating the Pressure 125% p95 TTFT guard.
- **Keep `chunk_size = 128`:** On a weight-read-bound T4, shrinking chunks to 64 still costs ~38 ms per forward while halving prefill progress, and any chunk size other than 128 deviates from the oracle's chunking (adding FP16 numerical drift risk). Larger chunks (256/512) are deferred to separate measured experiments only if post-batching numbers show a need.
- **Keep `keep_all_logits=False` (`logits_to_keep=1` on non-final prefill chunks):** Safe optimization since KV values are unaffected and unused non-final logits are discarded.

### Variant Comparison

| Variant | Decode Execution | Prefill Ordering | Prefill Chunk Size | `keep_all_logits` |
| --- | --- | --- | --- | --- |
| `baseline` | 1 request per forward | FIFO | `128` | `True` |
| `optimized` | **Batched** (all active `DECODE` streams in 1 forward) | FIFO | `128` | `False` |
| `ablation` | **Unbatched** (1 request per forward) | FIFO | `128` | `False` |

> **Clean Single-Mechanism Ablation:** `"optimized"` and `"ablation"` share the exact same engine, FIFO ordering, 128-token chunks, and `keep_all_logits=False`, toggling **only** `batch_decode` (`True` vs. `False`).

---

## 3. Batched Decode Mechanics (`twoclocks/runner.py`)

In each step, all requests currently in `DECODE` (up to `max_active = 8`) are advanced in **one** `model(...)` forward pass:
1. **Gather per-request caches:** Each active request owns its own unpadded `DynamicCache` of shape `[1, num_kv_heads, seq_len_i, head_dim]`.
2. **Left-pad to `max_ctx`:** Pad each request's K and V tensors on the left with zeros to `max_ctx = max(seq_len_i)` and assemble a batched `DynamicCache` via `DynamicCache().update(k, v, layer_idx)` for each layer.
3. **Explicit masks and positions:**
   - `input_ids`: `[B, 1]` containing each request's `last_token`.
   - `attention_mask`: `[B, max_ctx + 1]` with `0` for left-padding positions and `1` for `[pad_i : max_ctx + 1]`.
   - `position_ids`: `[B, 1]` containing `[[seq_len_i]]` for each request so RoPE matches unpadded positions.
   - `cache_position`: 1D tensor `torch.tensor([max_ctx], device=device)`.
4. **Single host sync for greedy argmax:** Compute `torch.argmax(out.logits[:, -1, :], dim=-1).tolist()` once per batch (one CUDA-to-host sync instead of `B` `.item()` calls).
5. **Scatter updated caches back:** Slice each request `i`'s updated K/V back to `[pad_i : max_ctx + 1]` and `.clone()` into fresh per-request `DynamicCache` instances so requests remain independent and padded buffers can be freed when requests finish.
6. **Emit synchronously:** Call `emit(request_id, int(tok))` for each request in admission order.

---

## 4. Exactness Risk & Pre-Scheduler Probe Plan

Single-request decode passes no `attention_mask`, whereas batched decode passes left-padded KV caches and an `attention_mask`, which can alter SDPA kernel selection and GEMM shapes in FP16. One flipped near-tie token forfeits all latency points on that trace.

### Gate 1 — Tiny Qwen2 FP32 Verification (Local/Colab CPU)
Extend `tests/test_hf_tiny.py` using the tiny random `Qwen2ForCausalLM` in FP32 to verify:
- Left-padding, `attention_mask`, `position_ids`, `cache_position`, and `DynamicCache().update(...)` + `.clone()` scatter-back produce logits within `~1e-5` of single-request `B=1` forwards across mixed context lengths (`B=2, 4, 8`).
- Batched `torch.argmax(logits, dim=-1)` preserves lowest-ID tie-breaking.

### Gate 2 — Teacher-Forced T4 Probe (Before Full Scheduler)
Run a standalone probe script (`benchmark/probe_batch_decode.py`) on the Colab T4 with pinned `Qwen/Qwen2.5-1.5B` (FP16) that teacher-forces oracle tokens at `B=2, 4, 8` (mixed context lengths) and reports:
- **Argmax mismatches** vs. single-request decode (target: `0`)
- **Max logit difference**
- **Smallest top-1 / top-2 margin**
- **Mean batched decode GPU time (ms)** vs. the `~38 ms` single-decode baseline

Extend `harness/experiment.py`'s `argmax_selfcheck(device)` to verify batched 2D `argmax(dim=-1)` tie-breaking as well.

### Fallback Policy (If Gate 2 Shows Unresolvable FP16 Mismatches)
1. First investigate SDPA mask representation (e.g., 4D additive causal+padding mask vs. 2D mask) to see if kernel alignment eliminates the flip.
2. If FP16 batching still flips near-ties, fall back to safe exact-preserving optimizations (`logits_to_keep=1` + within-replay prefix KV reuse, or evaluate 0.5B speculative verification as a separate branch).

---

## 5. Planned File Changes & Execution Order

1. **Step 1 (Verify Logic in FP32):** Implement `forward_batch_decode(...)` (and batched `greedy_tokens(...)`) in `twoclocks/runner.py`, update `argmax_selfcheck` in `harness/experiment.py`, and add the FP32 batched-vs-single logit test in `tests/test_hf_tiny.py`.
2. **Step 2 (T4 Exactness Probe):** Add `benchmark/probe_batch_decode.py` and run it on Colab T4 to verify 0 mismatches and measure `B=2, 4, 8` forward latency.
3. **Step 3 (Engine & Ablation):** Update `twoclocks/baseline.py` (or add `twoclocks/engine.py`) with `batch_decode: bool` and `keep_all_logits: bool`, wire `"optimized"` and `"ablation"` in `submission.py`, and add scheduler unit tests.
4. **Step 4 (Full Practice Matrix & Hardening):** Run `python benchmark/run_practice.py` on Colab T4 for `baseline`, `optimized`, and `ablation`, check `exact_fraction == 1.0`, inspect `summary.json` + `profile.json`, and run expanded edge-case tests across the full evaluation envelope.
