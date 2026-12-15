#!/usr/bin/env python
"""One command that regenerates results/practice.json (and summary/profile/oracle side files).

    python benchmark/run_practice.py

Needs the pinned Colab T4 environment (python benchmark/setup_t4.py). Public inputs are
tokenized automatically on first use.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--variants", default="baseline,optimized,ablation")
    p.add_argument("--no-profile", action="store_true", help="skip the separate per-forward timing pass")
    args = p.parse_args()

    if not args.inputs.exists():
        import prepare_inputs
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(prepare_inputs.TARGET, revision=prepare_inputs.TARGET_REVISION)
        manifest = json.loads(prepare_inputs.PUBLIC_DATA.read_text(encoding="utf-8"))
        args.inputs.write_text(json.dumps(prepare_inputs.prepare(manifest, tok), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.inputs}")
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))

    from harness.experiment import format_summary, load_target, run_experiment, write_outputs

    model = load_target(args.device)
    raw, oracles, summaries, profiles = run_experiment(
        model, args.device, inputs, args.variants.split(","), trials=args.trials, profile=not args.no_profile
    )
    write_outputs(args.out, raw, oracles, summaries, profiles)
    print(format_summary(summaries))
    print(f"\nraw results: {args.out}")


if __name__ == "__main__":
    main()
