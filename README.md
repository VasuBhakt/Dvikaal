# Drafts on Two Clocks

Local inference engine for `Qwen/Qwen2.5-1.5B` (FP16) on a single Google Colab NVIDIA T4 (`PyTorch 2.12.0+cu126`, `Transformers 5.15.1`), built around **margin-guarded batched decode** with exact greedy oracle parity.

## Design Overview

On an NVIDIA T4, reading the ~3 GB FP16 weights of `Qwen/Qwen2.5-1.5B` dominates single-request forward latency (~34–38 ms for both `decode:1` and `prefill:128`). Sequential single-request decoding repeats that weight read up to 8× per step, inflating both Burst TTFT and Streaming Pressure inter-token gaps.

- **Optimized (`submission.make_engine(context, "optimized")`)** — [`BatchedEngine`](twoclocks/engine.py) + [`ModelRunner.forward_batch_decode`](twoclocks/runner.py):
  - **Batched decode:** Advances all active `DECODE` requests (up to `max_active=8`) in one left-padded forward pass using `SDPBackend.MATH` on CUDA, explicit `attention_mask` / `position_ids` / `cache_position`, and lightweight `_FastCache` per-request slice views.
  - **Margin-guarded near-tie verification (`verify_margin=0.06`):** Computes `top1 - top2` on GPU in the same host sync; any row with margin `< 0.06` is re-verified with a single-request `B=1` forward on its pre-step cache to prevent FP16 rounding flips on near-ties.
  - **FIFO 128-token prefill + `logits_to_keep=1`:** Preserves FIFO admission/prefill ordering (minimizing worst-case TTFT) and skips unused `lm_head` logits on non-final prefill chunks (`keep_all_logits=False`).
- **Ablation (`submission.make_engine(context, "ablation")`)**:
  - Uses the exact same `BatchedEngine`, FIFO 128-token prefill, and `keep_all_logits=False`, with **`batch_decode=False`** to isolate the effect of batched decode.

## Reproduce `results/practice.json` (Colab T4)

Run once per Colab T4 runtime to install pinned dependencies and verify the GPU:

```bash
python benchmark/setup_t4.py
```

Reproduce `results/practice.json` (plus `summary.json`, `oracle.json`, and `profile.json`) in one command:

```bash
python benchmark/run_practice.py
```

Optional Milestone 4 private-envelope stress test (24-request Burst & 20-request Pressure across lengths `1..768` and outputs `1..64`):

```bash
python benchmark/stress_envelope.py
```

## Measured T4 Results (Median of 3 Trials)

Recorded in [`results/practice.json`](results/practice.json) and [`results/summary.json`](results/summary.json) on `Tesla T4` (`torch 2.12.0+cu126`, `transformers 5.15.1`):

| Workload | Variant | Exact | Makespan (ms) | p95 TTFT (ms) | p95 Worst Gap (ms) | Peak GPU (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Burst** | `baseline` | `1.000` | `12,776` | `8,984` | — | `3,071` |
| **Burst** | **`optimized`** | **`1.000`** | **`5,036`** | **`3,530`** | — | `3,298` |
| **Burst** | `ablation` | `1.000` | `12,632` | `8,926` | — | `3,071` |
| **Pressure** | `baseline` | `1.000` | `14,746` | `13,273` | `440.6` | `3,081` |
| **Pressure** | **`optimized`** | **`1.000`** | **`6,874`** | **`5,756`** | **`172.3`** | `3,402` |
| **Pressure** | `ablation` | `1.000` | `15,220` | `13,514` | `399.4` | `3,074` |

- **Burst p95 TTFT speedup:** **2.55×** (`8,984 ms → 3,530 ms`), makespan **39.4%** of baseline.
- **Pressure p95 worst-gap speedup:** **2.56×** (`440.6 ms → 172.3 ms`), with p95 TTFT **43.4%** and makespan **46.6%** of baseline.
- **Decode forwards (profiling pass):** reduced from `276 → 65` on Burst (`6` margin fallbacks) and `308 → 75` on Pressure (`9` margin fallbacks).

## Repository Layout

| Path | Role |
| --- | --- |
| `submission.py` | Judge adapter exporting `make_engine(context, variant)` |
| `twoclocks/` | Engine modules: `engine.py` (`BatchedEngine`), `baseline.py` (`BaselineEngine`), `runner.py` (`ModelRunner`), `request_state.py` |
| `harness/` | Practice driver (`replay.py`), independent greedy oracle (`oracle.py`), metrics (`metrics.py`), experiment runner (`experiment.py`), schema validator (`schema.py`) |
| `benchmark/` | `setup_t4.py`, `prepare_inputs.py`, `run_practice.py`, `stress_envelope.py`, `probe_batch_decode.py`, `diagnose_mismatch.py` |
| `tests/` | Unit & integration tests (`test_baseline.py`, `test_engine.py`, `test_hf_tiny.py`, `test_metrics.py`, `test_outputs.py`, `test_replay.py`) |
| `results/` | `practice.json` (required submission artifact), `summary.json`, `profile.json`, `oracle.json` |
| `docs/` | `design-plan.md` and untouched `participant-kit/` reference |
| `report.pdf` | 3–5 page technical project report |

## Tests

```bash
python -m pytest -q
```
