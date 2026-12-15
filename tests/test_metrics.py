from harness.metrics import exact_fraction, makespan_ms, max_gap_ms, nearest_rank, pressure_metrics, ttft_ms


def test_nearest_rank_matches_brief():
    assert nearest_rank(range(1, 13)) == 12            # 12 requests -> the 12th value (the max)
    assert nearest_rank([5, 1, 9, 3]) == 9             # four steady maxima -> the fourth value
    assert nearest_rank([7]) == 7
    assert nearest_rank(range(1, 21)) == 19            # ceil(0.95 * 20) = 19 exactly, no float error
    assert nearest_rank(range(1, 22)) == 20            # ceil(19.95) = 20
    assert nearest_rank(range(1, 25)) == 23            # ceil(22.8) = 23


def trial():
    return {
        "token_ids": {"a": [1, 2, 3], "b": [4, 5]},
        "scheduled_arrival_ms": {"a": 0.0, "b": 10.0},
        "commit_ms": {"a": [20.0, 30.0, 70.0], "b": [25.0, 40.0]},
    }


def test_ttft_makespan_gap():
    t = trial()
    assert ttft_ms(t) == {"a": 20.0, "b": 15.0}
    assert makespan_ms(t) == 70.0 - 0.0
    assert max_gap_ms(t["commit_ms"]["a"]) == 40.0


def test_exact_fraction_requires_full_sequence():
    t = trial()
    assert exact_fraction(t, {"a": [1, 2, 3], "b": [4, 5]}) == 1.0
    assert exact_fraction(t, {"a": [1, 2, 3], "b": [4, 6]}) == 0.5
    assert exact_fraction(t, {"a": [1, 2], "b": [4, 5]}) == 0.5   # wrong count is not exact


def test_pressure_gap_is_max_of_stream_maxima():
    t = trial()
    m = pressure_metrics(t, {"a": [1, 2, 3], "b": [4, 5]}, ["a", "b"])
    assert m["steady_max_gap_ms"] == {"a": 40.0, "b": 15.0}
    assert m["worst_gap_p95_ms"] == 40.0   # p95 of two values is the larger one
