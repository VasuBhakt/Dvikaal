# IICPC Winter AI Hackathon 2026

## *Dvikaal*: Margin-Guarded Batched Decode for Dual-Clock LLM Inference

**Author:** Swastik Bose<br>
**Email:** [cpswastik31@gmail.com](mailto:cpswastik31@gmail.com)<br>
**University:** Jadavpur University<br>
**Track:** Algorithmic Inference & LLM Theory (*Drafts on Two Clocks*)<br>
**Repository:** [Dvikaal](https://github.com/VasuBhakt/Dvikaal)<br>

**Target Environment:**
- Google Colab `Tesla T4`
- `Qwen/Qwen2.5-1.5B` (FP16, revision `8faed761d45a263340a0528343f099c05c9a4323`)
- `PyTorch 2.12.0+cu126`
- `Transformers 5.15.1`

---

## 1. Hypothesis

When serving an LLM on a single GPU, two latency targets pull against each other. New requests wait for their first token (TTFT), while active streams stall whenever the GPU stops decoding to process a new prompt (inter-token gap).

Running CUDA-event profiling on the baseline (`results/profile.json`) on an Nvidia T4 showed something important right away: a 1-token decode pass (`40.0-41.2 ms` mean) takes nearly the same GPU time as a 128-token prefill chunk (`46.4-46.6 ms` mean). On a T4, reading the ~3 GB FP16 weights of `Qwen/Qwen2.5-1.5B` from VRAM dominates forward latency. Because the reference baseline decodes one request per forward pass, eight active streams repeat that 3 GB weight read eight separate times per step (`~320 ms` just for decode).

Based on that bottleneck, I expected the following:

- **Burst:** Batching all active `DECODE` requests into a single forward pass (`optimized`) should cut decode GPU time by roughly 3-4x, letting prefill chunks finish new prompts much sooner and dropping Burst p95 TTFT by over 2x. Keeping FIFO admission and 128-token prefill chunks (instead of letting shorter prompts jump ahead) avoids delaying early long requests and protects the p95 tail, which is the worst request in a 12-request Burst trace.
- **Streaming Pressure:** Replacing up to eight sequential decode calls per step with one batched call should cut the per-step stall on the four steady streams from `~400+ ms` down below `~200 ms`, while keeping makespan and p95 TTFT well under the 125% guardrails.
- **Ablation:** Turning off batched decode while keeping the exact same scheduler, FIFO order, 128-token chunks, and `logits_to_keep=1` (`ablation`) should return latency to baseline parity, confirming that batched decode drives the improvement.

---

## 2. Design

The judge entrypoint in `submission.py` exports `make_engine(context, variant)`, returning a fresh `BatchedEngine` (`twoclocks/engine.py`) backed by `ModelRunner` (`twoclocks/runner.py`) and per-request `RequestState` (`twoclocks/request_state.py`).

### One Full `step(arrivals, emit)` Cycle

![Dvikaal BatchedEngine step cycle](figures/fig1_architecture.png)

Each call to `step` runs through five stages:

1. **Enqueue and admit FIFO:** Incoming requests enter a queue and are admitted in arrival order up to `max_active = 8`. Extra requests wait in the queue.
2. **Batched decode:** All requests already in `DECODE` (up to 8) are gathered, left-padded to `max_ctx`, and run in one forward pass (`forward_batch_decode`) with explicit `attention_mask`, `position_ids`, and `cache_position`. On CUDA, the batched forward runs inside PyTorch's `SDPBackend.MATH` context. When only one stream is decoding, it takes the unpadded `B=1` fast path.
3. **Single-sync margin check:** In one GPU-to-CPU sync (`torch.stack([tok_t, flags_t.long()], dim=1).tolist()`), the runner takes `argmax` and flags any row where `top1 - top2 < 0.06`. Confident tokens commit immediately via `emit`. Flagged rows are re-run individually (`B=1`) on their untouched pre-step cache before committing.
4. **FIFO prefill:** The oldest active `PREFILL` request processes one chunk of up to 128 tokens, passing `logits_to_keep=1` on non-final chunks (`keep_all_logits=False`) to skip unused `lm_head` work. On its final chunk, it emits its first token and moves to `DECODE`.
5. **Cleanup and isolation:** EOS is treated as an ordinary token so every request emits its full `output_tokens` count. As soon as a request finishes, `cache` is set to `None` to free VRAM.

### Cache Ownership and Exactness

- **Isolated per-request state:** Every `RequestState` owns its own KV cache exclusively. Each `make_engine` call starts with an empty queue and empty caches, never inspects `request_id`, and never reads future arrivals.
- **Zero-copy `_FastCache` scatter:** After a batched step, unpadded per-request layer slices `(k_out[i:i+1, :, pad:, :], v_out[i:i+1, :, pad:, :])` are held in lightweight `_FastCache` objects instead of building 8 `DynamicCache` instances with 448 `.clone()` calls every step. Views are converted back to `DynamicCache` only when `B=1` or a margin fallback triggers.

---

## 3. Measurements

All experiments ran on a Google Colab `Tesla T4` (`torch 2.12.0+cu126`, `transformers 5.15.1`, `Qwen/Qwen2.5-1.5B` FP16 revision `8faed761d45a263340a0528343f099c05c9a4323`). After running `WARMUP_REQUESTS` and before each timed replay, the harness called `torch.cuda.reset_peak_memory_stats()` and recorded `torch.cuda.max_memory_allocated() / 2**20` afterward. Raw trial records and timestamps are stored in `results/practice.json` and reproduced with `python benchmark/run_practice.py`.

### Public Practice Suite (Median of 3 Trials)

| Workload | Variant | Exact Fraction | Makespan (ms) | p95 TTFT (ms) | p95 Worst Gap (ms) | Peak GPU (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | `baseline` | `1.000` | `12,775.7` | `8,984.1` | - | `3,071.0` |
| Burst | `optimized` | `1.000` | `5,035.6` | `3,529.6` | - | `3,298.2` |
| Burst | `ablation` | `1.000` | `12,632.2` | `8,925.9` | - | `3,071.0` |
| Pressure | `baseline` | `1.000` | `14,746.1` | `13,272.9` | `440.6` | `3,080.8` |
| Pressure | `optimized` | `1.000` | `6,873.7` | `5,756.2` | `172.3` | `3,401.9` |
| Pressure | `ablation` | `1.000` | `15,219.7` | `13,514.0` | `399.4` | `3,074.0` |

![Colab T4 Latency Comparison](figures/fig2_latency_comparison.png)

- **Burst:** p95 TTFT improved **2.55x** (`8,984.1 ms` to `3,529.6 ms`), and makespan dropped to **39.4%** of baseline (guard limit is 125%).
- **Pressure:** p95 worst gap improved **2.56x** (`440.6 ms` to `172.3 ms`), while p95 TTFT and makespan dropped to **43.4%** and **46.6%** of baseline, respectively (both well under 125%).

### Private-Envelope Stress Tests (`benchmark/stress_envelope.py`)

To test boundary conditions outside the public pair (prompt lengths `1..768`, output budgets `1..64`, `>8` queued requests, repeated prompts, and shared prefixes), I ran two larger traces on the same T4:

- **`stress_burst` (24 requests):** `exact = 1.000`, p95 TTFT `7,484 ms` vs. `18,557 ms` baseline (`2.48x` faster), makespan `10,467 ms` vs. `25,943 ms`, peak `3,460 MiB`.
- **`stress_pressure` (20 requests):** `exact = 1.000`, p95 worst gap `193.5 ms` vs. `446.6 ms` baseline (`2.31x` faster), p95 TTFT `5,883 ms` vs. `15,454 ms`, makespan `8,946 ms` vs. `20,347 ms`, peak `3,401 MiB`.

---

## 4. Analysis

### Linking Counters and Traces to the Speedup

![CUDA-Event GPU Breakdown](figures/fig3_profile_gpu_breakdown.png)

The separate profiling pass (`results/profile.json`) shows why latency dropped:

- **Burst:** Decode forwards dropped from `276` (`11,364.0 ms` GPU) in `baseline` to `65` (`2,960.4 ms` GPU total: `2,503.8 ms` batched plus `456.7 ms` single/fallback) in `optimized`. That is a **3.84x** drop in decode GPU time, while prefill stayed at `30` forwards (`1,393.3 ms` vs. `1,346.4 ms`). Only `6` `margin_fallbacks` triggered.
- **Pressure:** Decode forwards dropped from `308` (`12,308.1 ms` GPU) to `75` (`3,523.3 ms` GPU total: `2,923.6 ms` batched plus `599.7 ms` single/fallback), a **3.49x** drop in decode GPU time with `9` `margin_fallbacks` and `52` prefill forwards (`2,422.6 ms` vs. `2,269.8 ms`).
- **Ablation (`8,925.9 ms` Burst / `399.4 ms` Pressure):** Running `batch_decode=False` with `logits_to_keep=1` still needed `276` and `308` decode forwards and stayed right at baseline speed, showing that `logits_to_keep=1` had very little effect on its own and batched decode did the real work.

![Streaming Pressure Gap Trace on s0](figures/fig4_pressure_gap_trace.png)

Figure 4 plots all 47 consecutive inter-token gaps on steady stream `s0` from the median Pressure trial in `results/practice.json`. Once `s0` commits its 4th token at `287.0 ms` and triggers the delayed 768-token prompts, `baseline` gaps rise as high as `427.2 ms`, whereas `optimized` has a post-trigger median of `122.6 ms` (`87.8 ms` min) and peaks at `172.3 ms`.

### Observed Failure Modes and Limits

1. **FP16 near-tie flips and 1-ULP KV drift:** Before building the full scheduler, a teacher-forced T4 probe (`benchmark/probe_batch_decode.py`) measured `max_logit_diff` of `0.033-0.040` between batched and single decode and saw a `0.00000` top-1/top-2 margin at `B=8`. Later, `stress_pressure` uncovered a real mismatch when unguarded batched decode flipped 1 token (`sp_s1` at position 41, `3255` instead of `1140`, `exact = 0.950`). Running `benchmark/diagnose_mismatch.py` showed `sp_s1` had an exact `0.00000` single-decode tie (`b_margin = 0.01562`, `max_logit_diff = 0.03516`), and only `3.05%` (`12/394`) of decode tokens fell under margin `0.08`. On public Pressure under PyTorch's default SDPA kernel, stream `s0` also flipped at position 15 (`323` vs. `11`, `exact = 0.917`) due to a 1-ULP FP16 shift (`24.21875` vs. `24.23438`) accumulated over earlier batched steps. Scoping `SDPBackend.MATH` to batched decode and setting `verify_margin=0.06` fixed all flips across all four traces (`exact = 1.000`). A small theoretical limit remains: if an unseen trace drifts a batched KV cache outside `0.06` before hitting a 1-ULP tie later on, a flip could still happen.
2. **Host-side cache gather/scatter overhead vs. VRAM:** Timing `forward_batch_decode` at `B=8, ctx=256` showed `~27-40 ms` per step spent outside `model(...)` (after warmup: `8.9-15.5 ms` gather and `17.2-24.9 ms` scatter vs. `35.5-39.3 ms` forward) from 28-layer `DynamicCache().update()` and `.clone()` calls. Replacing per-step cloning with `_FastCache` slice views removed the scatter cloning tax, at a modest `+227-321 MiB` peak VRAM increase over baseline (`3,402 MiB` max on public traces, well below the T4 limit).

---

## 5. Contributions

- **Author (Swastik Bose):** Analyzed the problem and scoring rules, ran and verified all Colab T4 setup, profiling, probe, diagnostic, practice, and stress experiments, tuned the margin guard, and finalized the report and live check setup.
- **Reused code:** IICPC participant kit (`benchmark/prepare_inputs.py`, `benchmark/setup_t4.py`, `public-workloads.json`, `docs/participant-kit/`), Hugging Face Transformers (`Qwen2ForCausalLM`, `DynamicCache`), and `Pillow` (`docs/make_figures.py` for chart generation).
- **AI-assisted development:** Used an AI coding assistant to help scaffold the local test harness, implement `BatchedEngine` and `ModelRunner.forward_batch_decode` (including `_FastCache` and the margin-guarded fallback), and build the diagnostic/stress scripts. All T4 measurements were executed and verified against `harness/oracle.py`.
