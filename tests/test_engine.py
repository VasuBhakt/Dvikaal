import pytest

import submission
from fakes import FakeBackend, FakeClock, FakeRunner, context, req
from harness.oracle import oracle_for_requests
from harness.replay import replay
from twoclocks.engine import BatchedEngine


def _run_variant(reqs, batch_decode, *, pressure=False, max_active=8, trace=True):
    clk = FakeClock()
    runner = FakeRunner(clk)
    engines = []

    def factory():
        e = BatchedEngine(context(max_active), batch_decode=batch_decode, runner=runner, trace=trace)
        engines.append(e)
        return e

    res = replay(factory, reqs, pressure=pressure, clock=clk.time, sleep=clk.sleep)
    return res, engines[0], runner


def test_optimized_matches_oracle_on_awkward_inputs():
    lens = [1, 2, 127, 128, 129, 255, 256, 257, 768, 300, 5, 640]
    outs = [1, 2, 24, 64, 3, 1, 17, 48, 9, 24, 64, 2]
    arrivals = [0, 0, 0, 7, 7, 31, 31, 90, 90, 90, 250, 400]
    reqs = [req(f"x{i}", arrivals[i], lens[i], outs[i], seed=i) for i in range(12)]
    reqs.append(dict(reqs[3], request_id="dup-prompt", arrival_ms=410))
    reqs.append(req("short-prefix", 420, 128, 5, seed=3))

    oracle = oracle_for_requests(FakeBackend(), reqs)
    res_opt, eng_opt, run_opt = _run_variant(reqs, True)
    res_abl, eng_abl, run_abl = _run_variant(reqs, False)

    assert not res_opt.violations
    assert not res_abl.violations
    assert res_opt.trial["token_ids"] == oracle
    assert res_abl.trial["token_ids"] == oracle
    assert run_opt.forwards["decode"] < run_abl.forwards["decode"]
    assert run_opt.tokens["decode"] == run_abl.tokens["decode"]
    assert eng_opt.max_active_seen <= 8


def test_optimized_pressure_and_batched_decode_order():
    reqs = [req(f"s{i}", 0, 128, 14, steady=True, seed=i) for i in range(4)]
    reqs += [req(f"p{i}", [0, 0, 40, 40, 100, 100][i], 768, 16, seed=10 + i) for i in range(6)]
    oracle = oracle_for_requests(FakeBackend(), reqs)

    res_opt, eng_opt, run_opt = _run_variant(reqs, True, pressure=True)
    res_abl, _, run_abl = _run_variant(reqs, False, pressure=True)

    assert not res_opt.violations
    assert not res_abl.violations
    assert res_opt.trial["token_ids"] == oracle
    assert res_abl.trial["token_ids"] == oracle
    assert run_opt.forwards["decode"] < run_abl.forwards["decode"]
    assert any(len(r["decode"]) >= 4 for r in eng_opt.trace)


def test_submission_make_engine_variants():
    ctx = context()
    opt = submission.make_engine(ctx, "optimized")
    abl = submission.make_engine(ctx, "ablation")
    assert isinstance(opt, BatchedEngine) and opt.batch_decode is True
    assert isinstance(abl, BatchedEngine) and abl.batch_decode is False
    with pytest.raises(ValueError):
        submission.make_engine(ctx, "unknown")


def test_fresh_state_across_replays(monkeypatch):
    clk = FakeClock()
    monkeypatch.setattr("twoclocks.baseline.ModelRunner", lambda *a, **kw: FakeRunner(clk))
    ctx = context()
    reqs1 = [req("r0", 0, 200, 5, seed=1), req("r1", 0, 50, 3, seed=2)]
    reqs2 = [req("r0", 0, 100, 4, seed=9), req("r2", 0, 150, 2, seed=7)]  # reuses "r0" with different prompt

    res1 = replay(lambda: submission.make_engine(ctx, "optimized"), reqs1, clock=clk.time, sleep=clk.sleep)
    res2 = replay(lambda: submission.make_engine(ctx, "optimized"), reqs2, clock=clk.time, sleep=clk.sleep)
    assert not res1.violations and not res2.violations
    assert res1.trial["token_ids"] == oracle_for_requests(FakeBackend(), reqs1)
    assert res2.trial["token_ids"] == oracle_for_requests(FakeBackend(), reqs2)


def test_id_invariance_and_empty_arrivals_progress():
    # Prompt tokens depend on seed only here if we copy prompt_ids explicitly.
    base = [req("a", 0, 260, 4, seed=1), req("b", 0, 130, 5, seed=2), req("c", 80, 20, 3, seed=3)]
    renamed = [dict(r, request_id=f"renamed_{2 - i}") for i, r in enumerate(base)]
    for orig, ren in zip(base, renamed):
        ren["prompt_ids"] = list(orig["prompt_ids"])

    res_a, eng_a, _ = _run_variant(base, True)
    res_b, eng_b, _ = _run_variant(renamed, True)
    assert not res_a.violations and not res_b.violations
    assert [res_a.trial["token_ids"][r["request_id"]] for r in base] == [
        res_b.trial["token_ids"][r["request_id"]] for r in renamed
    ]
    assert eng_a.steps == eng_b.steps
    assert eng_a.steps > 1  # progressed across empty-arrivals steps

