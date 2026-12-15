import json
from pathlib import Path

from fakes import FakeBackend, FakeClock, FakeRunner, context, req
from harness.oracle import greedy_oracle, oracle_for_requests
from harness.replay import replay
from twoclocks.baseline import BaselineEngine


def run(reqs, pressure=False, max_active=8, trace=True, **runner_kw):
    clk = FakeClock()
    runner = FakeRunner(clk, **runner_kw)
    engines = []

    def factory():
        e = BaselineEngine(context(max_active), runner=runner, trace=trace)
        engines.append(e)
        return e

    res = replay(factory, reqs, pressure=pressure, clock=clk.time, sleep=clk.sleep)
    return res, engines[0], runner


def test_schedule_follows_the_brief_step_by_step():
    reqs = [req("r0", 0, 300, 3), req("r1", 0, 100, 3), req("r2", 0, 50, 3)]
    res, eng, _ = run(reqs)
    t = [(r["decode"], r["prefill"]) for r in eng.trace]
    assert t[0] == ([], ("r0", 0, 128))          # one 128-token chunk, oldest request first
    assert t[1] == ([], ("r0", 128, 256))
    assert t[2] == ([], ("r0", 256, 300))        # final chunk commits r0's first token
    assert t[3] == (["r0"], ("r1", 0, 100))      # decode first, then the next prefill
    assert t[4] == (["r0", "r1"], ("r2", 0, 50)) # decodes in admission order; r2 is not decoded in its own step
    assert t[5] == (["r1", "r2"], None)          # r0 finished at step 4; only decodes remain
    assert not res.violations


def test_request_finishing_prefill_does_not_decode_in_the_same_step():
    res, eng, _ = run([req("a", 0, 10, 2)])
    assert eng.trace[0] == {"step": 0, "decode": [], "prefill": ("a", 0, 10)}
    assert eng.trace[1]["decode"] == ["a"]


def test_output_budget_of_one_needs_no_decode():
    res, eng, runner = run([req("a", 0, 10, 1)])
    assert len(res.trial["token_ids"]["a"]) == 1
    assert runner.forwards.get("decode", 0) == 0


def test_admission_cap_and_fifo_queue():
    reqs = [req(f"q{i}", 0, 10, 6) for i in range(12)]
    res, eng, _ = run(reqs, max_active=8)
    assert eng.max_active_seen == 8
    assert eng.max_waiting_seen == 12
    first_prefill_step = {}
    for r in eng.trace:
        if r["prefill"] and r["prefill"][0] not in first_prefill_step:
            first_prefill_step[r["prefill"][0]] = r["step"]
    order = sorted(first_prefill_step, key=first_prefill_step.get)
    assert order == [f"q{i}" for i in range(12)]   # FIFO
    assert not res.violations


def test_exact_against_independent_oracle_on_awkward_inputs():
    lens = [1, 2, 127, 128, 129, 255, 256, 257, 768, 300, 5, 640]
    outs = [1, 2, 24, 64, 3, 1, 17, 48, 9, 24, 64, 2]
    arrivals = [0, 0, 0, 7, 7, 31, 31, 90, 90, 90, 250, 400]
    reqs = [req(f"x{i}", arrivals[i], lens[i], outs[i], seed=i) for i in range(12)]
    reqs.append(dict(reqs[3], request_id="dup-prompt", arrival_ms=410))     # repeated prompt
    reqs.append(req("short-prefix", 420, 128, 5, seed=3))
    res, _, _ = run(reqs)
    oracle = oracle_for_requests(FakeBackend(), reqs)
    assert res.trial["token_ids"] == oracle
    assert not res.violations


def test_exact_in_pressure_mode_and_budget_is_exact_after_eos():
    reqs = [req(f"s{i}", 0, 128, 14, steady=True, seed=i) for i in range(4)]
    reqs += [req(f"p{i}", [0, 0, 40, 40, 100, 100][i], 768, 16, seed=10 + i) for i in range(6)]
    res, _, _ = run(reqs, pressure=True)
    oracle = oracle_for_requests(FakeBackend(), reqs)
    assert res.trial["token_ids"] == oracle
    assert all(len(v) == r["output_tokens"] for v, r in zip(res.trial["token_ids"].values(), reqs))


class CanaryRunner:
    """Feeds the synthetic logits rows of adapter-canary.json; argmax with lowest-ID ties."""

    def __init__(self, rows):
        self.rows, self.forwards, self.tokens = rows, {}, {}

    def forward(self, ids, cache, kind, want_next=True, ctx=0):
        n = 0 if cache is None else cache
        if not want_next:
            return None, n
        row = self.rows[n]
        return row.index(max(row)), n + 1


def test_adapter_canary_ties_and_eos():
    spec = json.loads((Path(__file__).parent / "data" / "adapter-canary.json").read_text())
    clk = FakeClock()
    r = spec["request"]
    r = dict(r)
    r["steady"] = False
    res = replay(
        lambda: BaselineEngine(context(), runner=CanaryRunner(spec["next_token_logits"])),
        [r],
        clock=clk.time,
        sleep=clk.sleep,
    )
    assert res.trial["token_ids"]["adapter-canary"] == spec["expected_token_ids"] == [5, 2, 0, 7]
    assert not res.violations


def test_oracle_chunking_does_not_change_a_chunk_invariant_model():
    lm_backend = FakeBackend()
    prompt = [(3 * i) % 11 for i in range(300)]
    assert greedy_oracle(lm_backend, prompt, 12, chunk=128) == greedy_oracle(lm_backend, prompt, 12, chunk=1000)
