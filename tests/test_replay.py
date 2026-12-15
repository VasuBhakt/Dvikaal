import pytest

from fakes import FakeClock, req
from harness.replay import ReplayError, replay


class ScriptedEngine:
    """Each step: take arrivals, emit one token per unfinished request, burn 10 ms."""

    def __init__(self, clock, per_step=1, cost_ms=10.0):
        self.clock, self.per_step, self.cost = clock, per_step, cost_ms
        self.live, self.calls = {}, []

    def step(self, arrivals, emit):
        self.calls.append((self.clock.time() * 1000.0, [a["request_id"] for a in arrivals]))
        for a in arrivals:
            self.live[a["request_id"]] = [a["output_tokens"], 0]
        for rid, st in list(self.live.items()):
            for _ in range(min(self.per_step, st[0] - st[1])):
                st[1] += 1
                emit(rid, st[1])
            if st[1] >= st[0]:
                del self.live[rid]
        self.clock.advance_ms(self.cost)


def run(reqs, pressure=False, engine=None, **kw):
    clk = FakeClock()
    eng = engine or ScriptedEngine(clk)
    holder = {}
    res = replay(lambda: holder.setdefault("e", eng), reqs, pressure=pressure, clock=clk.time, sleep=clk.sleep, **kw)
    return res, eng


def test_arrivals_released_in_order_and_not_early():
    reqs = [req("a", 0, 4, 2), req("c", 100, 4, 2), req("b", 25, 4, 2), req("d", 25, 4, 2)]
    res, eng = run(reqs)
    first_seen = {rid: t for t, ids in eng.calls for rid in ids}
    for r in reqs:
        assert first_seen[r["request_id"]] >= r["arrival_ms"] - 1e-6   # never read the future
    assert first_seen["c"] >= 100
    same_call = [ids for _, ids in eng.calls if "b" in ids][0]
    assert same_call.index("b") < same_call.index("d")                  # fixture order breaks ties
    assert not res.violations
    assert res.trial["scheduled_arrival_ms"]["b"] == 25.0


def test_idle_driver_waits_for_next_release():
    res, eng = run([req("a", 500, 3, 2)])
    assert eng.calls[0][0] >= 500
    assert res.trial["commit_ms"]["a"][0] >= 500


def test_pressure_trigger_and_delayed_schedule():
    reqs = [req(f"s{i}", 0, 4, 8, steady=True) for i in range(4)] + [req("p0", 0, 9, 3), req("p1", 40, 9, 3)]
    res, eng = run(reqs, pressure=True)
    steady_ids = [f"s{i}" for i in range(4)]
    trigger = min(res.trial["commit_ms"][s][3] for s in steady_ids)      # earliest 4th commit
    assert res.trigger_ms == pytest.approx(trigger)
    assert res.trial["scheduled_arrival_ms"]["p0"] == pytest.approx(trigger + 0)
    assert res.trial["scheduled_arrival_ms"]["p1"] == pytest.approx(trigger + 40)
    seen = {rid: t for t, ids in eng.calls for rid in ids}
    assert seen["p0"] >= trigger and seen["p1"] >= trigger + 40 - 1e-6
    assert not res.violations


def test_steady_label_is_not_given_to_the_engine():
    seen = []

    class Spy(ScriptedEngine):
        def step(self, arrivals, emit):
            seen.extend(arrivals)
            super().step(arrivals, emit)

    clk = FakeClock()
    reqs = [req(f"s{i}", 0, 4, 6, steady=True) for i in range(4)] + [req("p0", 0, 9, 2)]
    replay(lambda: Spy(clk), reqs, pressure=True, clock=clk.time, sleep=clk.sleep)
    assert seen and all(set(a) == {"request_id", "arrival_ms", "prompt_ids", "output_tokens"} for a in seen)


def test_violations_are_detected():
    clk = FakeClock()
    res, _ = run([req("a", 0, 4, 20)], engine=ScriptedEngine(clk, per_step=9))
    clk2 = FakeClock()

    class Bad:
        def step(self, arrivals, emit):
            for a in arrivals:
                emit(a["request_id"], 1.0)          # not an int
                emit("ghost", 1)                    # unknown id
                for _ in range(a["output_tokens"]):
                    emit(a["request_id"], 3)
                emit(a["request_id"], 3)            # over budget

    r2 = replay(lambda: Bad(), [req("a", 0, 4, 2)], clock=clk2.time, sleep=clk2.sleep)
    assert any("more than 8 commits" in v for v in res.violations)
    joined = " ".join(r2.violations)
    assert "python int" in joined and "unknown" in joined and "budget" in joined


def test_deadline_aborts_a_stuck_engine():
    clk = FakeClock()

    class Stuck:
        def step(self, arrivals, emit):
            clk.advance_ms(1000)

    with pytest.raises(ReplayError):
        replay(lambda: Stuck(), [req("a", 0, 4, 2)], deadline_s=5, clock=clk.time, sleep=clk.sleep)
