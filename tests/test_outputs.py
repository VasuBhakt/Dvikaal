import json

from fakes import FakeBackend, FakeClock, FakeRunner, context, req
from harness.experiment import format_summary, write_outputs
from harness.metrics import summarize
from harness.oracle import oracle_for_requests
from harness.replay import replay
from harness.schema import validate_practice
from twoclocks.baseline import BaselineEngine

ENV = {"gpu": "Tesla T4", "torch": "x", "transformers": "y", "target_revision": "z"}


def trace(pressure):
    if pressure:
        return [req(f"s{i}", 0, 128, 14, steady=True, seed=i) for i in range(4)] + [
            req(f"p{i}", [0, 0, 40, 40][i], 768, 16, seed=9 + i) for i in range(4)
        ]
    return [req(f"b{i}", [0, 0, 80, 80][i], [128, 512, 256, 128][i], 24, seed=i) for i in range(4)]


def collect(pressure):
    trials = []
    reqs = trace(pressure)
    for _ in range(3):
        clk = FakeClock()
        runner = FakeRunner(clk)
        res = replay(lambda: BaselineEngine(context(), runner=runner), reqs, pressure=pressure,
                     clock=clk.time, sleep=clk.sleep)
        res.trial["peak_allocated_mib"] = 1234.5
        trials.append(res.trial)
    return reqs, trials


def test_schema_summary_and_write(tmp_path):
    raw = {"environment": ENV, "workloads": {}}
    oracles, summaries = {}, {}
    for name, pressure in (("burst", False), ("pressure", True)):
        reqs, trials = collect(pressure)
        oracles[name] = oracle_for_requests(FakeBackend(), reqs)
        steady = [r["request_id"] for r in reqs if r.get("steady")]
        raw["workloads"][name] = {v: {"trials": trials} for v in ("baseline", "optimized", "ablation")}
        summaries[name] = {v: summarize(trials, oracles[name], name, steady) for v in ("baseline", "optimized", "ablation")}
    assert validate_practice(raw) == []
    assert summaries["pressure"]["baseline"]["median"]["exact_fraction"] == 1.0
    assert "worst_gap_p95_ms" in summaries["pressure"]["baseline"]["median"]
    out = tmp_path / "results" / "practice.json"
    write_outputs(out, raw, oracles, summaries, {})
    loaded = json.loads(out.read_text())
    assert set(loaded) == {"environment", "workloads"}              # required layout only
    assert (tmp_path / "results" / "summary.json").exists()
    assert "pressure" in format_summary(summaries)


def test_validator_flags_bad_layouts():
    raw = {"environment": {"gpu": "T4"}, "workloads": {"burst": {"baseline": {"trials": []}}}}
    problems = validate_practice(raw)
    assert any("environment.torch" in p for p in problems)
    assert any("expected 3 trials" in p for p in problems)
    assert any("workloads.pressure.baseline missing" in p for p in problems)
