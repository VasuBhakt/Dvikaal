# Drafts on Two Clocks: baseline scaffold

Local inference-engine project for the IICPC Winter AI Hackathon 2026 (Algorithmic Inference & LLM Theory track).
**Status: reference baseline only.** `optimized` and `ablation` are placeholders that return the baseline engine.
Nothing here has been run on a T4 yet.

## Reproduce `results/practice.json` (one command, Colab T4)

```bash
python benchmark/setup_t4.py          # once per runtime: pinned torch 2.12.0+cu126 / transformers 5.15.1
python benchmark/run_practice.py      # tokenizes public inputs on first use, runs everything, writes results/
```

Writes `results/practice.json` (required layout), plus `summary.json` (derived metrics), `oracle.json` and
`profile.json` (per-forward CUDA-event timing from a separate pass, so measured trials are not perturbed).
Debugging on CPU is possible with `--device cpu --trials 1` only for tiny models; the real model needs the T4.

## Layout

| Path | Role |
| --- | --- |
| `submission.py` | Judge adapter: `make_engine(context, variant)` |
| `twoclocks/` | Engine code the judge imports: `baseline.py` (reference scheduler), `runner.py` (all Hugging Face calls), `request_state.py` |
| `harness/` | Practice only: `replay.py` (driver), `oracle.py` (independent greedy oracle), `metrics.py`, `experiment.py`, `schema.py` |
| `benchmark/` | Kit scripts (`prepare_inputs.py`, `setup_t4.py`) and `run_practice.py` |
| `tests/` | CPU tests with a fake language model; `test_hf_tiny.py` runs the real HF path when torch is installed |
| `public-workloads.json` | Kit practice traces |
| `docs/participant-kit/` | Untouched copy of the full IICPC participant kit: problem statement, evaluation rules (`.md` and `.pdf`), kit README, Colab notebook, original `submission.py` template, canary, scripts |

## Baseline semantics (from the brief)

FIFO admission up to 8 active. Per `step`: decode one token for each request that was already decoding (admission order),
then one 128-token prefill chunk for the oldest request still in prefill. One request per forward. The final prefill
chunk's logits give the first token. EOS is an ordinary token; every request emits exactly `output_tokens`.

## Tests

```bash
pip install pytest && python -m pytest -q
```

## Verified vs not yet verified

- Verified (CPU, fake model): scheduling order, admission cap and FIFO, driver timing/trigger/violation rules, metrics
  (nearest-rank p95), canary tie/EOS handling, results layout, exactness against the independent oracle on awkward inputs.
- **Not verified:** anything touching the real model: the Hugging Face cache/forward calls in `twoclocks/runner.py` and
  `harness/oracle.py`, FP16 numerics, GPU timing, memory. First run on the T4 must show baseline == oracle on both traces.

## Open questions to settle on the T4

- Does `torch.argmax` return the lowest index on ties on the device? (`argmax_selfcheck` asserts it at start.)
- Does the judge's reference compute full logits on every prefill chunk? The baseline here does (`keep_all_logits=True`).
- The official Qwen canary (4 reference token IDs) was not in the kit; compare against it when supplied.
