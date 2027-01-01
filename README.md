# Dvikaal

![Dvikaal — Drafts on Two Clocks](docs/figures/dvikaal_banner.jpg)

A local LLM inference engine for `Qwen/Qwen2.5-1.5B` (FP16) on a single NVIDIA T4 — submission for the **IICPC Winter AI Hackathon 2026** (**Algorithmic Inference & LLM Theory** track, *Drafts on Two Clocks*).

Dvikaal reduces both **time-to-first-token (Burst)** and **inter-token stalls (Streaming Pressure)** by **~2.5×** on a Colab T4 while matching the single-request greedy oracle **100% token-for-token**.

---

## Why It Works (Plain-English Summary)

On an NVIDIA T4, reading the ~3 GB FP16 model weights dominates single-request latency (~40–47 ms per forward pass, whether generating 1 token or prefilling 128 tokens). The reference baseline serves one decoding request at a time—reading the weights up to 8 times per step and stalling active streams for ~440 ms.

Dvikaal replaces sequential decoding with **margin-guarded batched decode**:
1. **Batch active streams together:** All decoding requests (up to 8) advance in one forward pass, cutting decode GPU forwards from `276 → 65` (Burst) and `308 → 75` (Pressure).
2. **Guard near-ties against FP16 drift:** Batched FP16 math can nudge logits by up to ~0.04, which can flip razor-thin ties. Dvikaal uses PyTorch's `SDPBackend.MATH` kernel for batched CUDA decode and automatically re-checks only low-margin rows (`top1 - top2 < 0.06`, ~2–3% of tokens) with an unbatched `B=1` forward on the pre-step cache.
3. **Keep exact-preserving defaults elsewhere:** Preserves FIFO admission/prefill ordering, 128-token prefill chunks, and skips unused non-final prefill logits (`logits_to_keep=1`).

---

## Reproduce `results/practice.json` (Colab T4)

Run on a Google Colab **T4 GPU** runtime (`PyTorch 2.12.0+cu126`, `Transformers 5.15.1`):

```bash
python benchmark/setup_t4.py      # once per runtime: installs pinned deps and verifies T4
python benchmark/run_practice.py  # tokenizes inputs, runs 3 variants x 3 trials, writes results/
```

Optional 24-request Burst / 20-request Pressure stress test across the full evaluation envelope (`prompt_ids` lengths `1..768`, `output_tokens` `1..64`):

```bash
python benchmark/stress_envelope.py
```

---

## Measured T4 Results (Median of 3 Trials)

Recorded on `Tesla T4` in [`results/practice.json`](results/practice.json) and [`results/summary.json`](results/summary.json):

| Workload | Variant | Exact | Makespan (ms) | p95 TTFT (ms) | p95 Worst Gap (ms) | Peak GPU (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Burst** | `baseline` | `1.000` | `12,776` | `8,984` | — | `3,071` |
| **Burst** | **`optimized`** | **`1.000`** | **`5,036`** | **`3,530`** | — | `3,298` |
| **Burst** | `ablation` | `1.000` | `12,632` | `8,926` | — | `3,071` |
| **Pressure** | `baseline` | `1.000` | `14,746` | `13,273` | `440.6` | `3,081` |
| **Pressure** | **`optimized`** | **`1.000`** | **`6,874`** | **`5,756`** | **`172.3`** | `3,402` |
| **Pressure** | `ablation` | `1.000` | `15,220` | `13,514` | `399.4` | `3,074` |

- **Burst:** **2.55×** lower p95 TTFT (`8,984 ms → 3,530 ms`), makespan **39.4%** of baseline.
- **Pressure:** **2.56×** lower p95 worst inter-token gap (`440.6 ms → 172.3 ms`), p95 TTFT **43.4%** and makespan **46.6%** of baseline.
- **Ablation (`ablation`):** Identical scheduler and `logits_to_keep=1` with batched decode disabled—performs at baseline parity, isolating batched decode as the driver of the speedup.

---

## Implementation Entry Points

- [`submission.py`](submission.py) — Judge adapter exporting `make_engine(context, variant)` (`"optimized"` and `"ablation"`).
- [`twoclocks/engine.py`](twoclocks/engine.py) — `BatchedEngine` (inherits FIFO/128-chunk scheduling from [`twoclocks/baseline.py`](twoclocks/baseline.py) and batches active decode streams).
- [`twoclocks/runner.py`](twoclocks/runner.py) — `ModelRunner.forward_batch_decode` (left-padded KV gather, `SDPBackend.MATH` batched forward, `_FastCache` slice-view scatter, and `verify_margin=0.06` near-tie re-verification).

---

## Repository Structure

| Path | Role |
| --- | --- |
| `submission.py` | Judge entrypoint (`make_engine`) |
| `twoclocks/` | Inference engine imported by `submission.py` |
| `harness/` | Local replay driver, independent greedy oracle, metrics, and schema validator |
| `benchmark/` | T4 setup, tokenizer prep, practice runner, and envelope stress tests |
| `tests/` | CPU unit tests and tiny-Qwen2 integration tests (`python -m pytest -q`) |
| `results/` | Raw T4 measurements (`practice.json`, `summary.json`, `profile.json`, `oracle.json`) |
| `docs/` | Design plan and untouched `participant-kit/` reference |
| `report.pdf` | 3–5 page technical project report |

---

## Maintainer

- **Swastik Bose** — [@VasuBhakt](https://github.com/VasuBhakt) · `cpswastik31@gmail.com`

## License

Released under the [MIT License](LICENSE).
