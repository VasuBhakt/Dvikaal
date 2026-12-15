"""Exercises the real Hugging Face code path on a tiny random Qwen2 (CPU, fp32). Skipped without torch/transformers."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from fakes import context, req  # noqa: E402
from harness.oracle import HFBackend, oracle_for_requests  # noqa: E402
from harness.replay import replay  # noqa: E402
from twoclocks.baseline import BaselineEngine  # noqa: E402
from twoclocks.runner import ModelRunner, greedy_token  # noqa: E402


@pytest.fixture(scope="module")
def model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_greedy_token_lowest_id_on_ties():
    row = torch.zeros(1000, dtype=torch.float16)
    row[[7, 500, 999]] = 3.0
    assert greedy_token(row) == 7


def test_engine_matches_oracle_and_full_recompute(model):
    reqs = [req(f"h{i}", [0, 0, 5, 5, 9][i], [1, 130, 257, 40, 300][i], [3, 6, 4, 1, 5][i], seed=i) for i in range(5)]
    for r in reqs:
        r["prompt_ids"] = [t % 97 for t in r["prompt_ids"]]
    res = replay(lambda: BaselineEngine(context(), runner=ModelRunner(model, "cpu")), reqs)
    oracle = oracle_for_requests(HFBackend(model, "cpu"), reqs)
    assert not res.violations
    assert res.trial["token_ids"] == oracle
    # third, cache-free check: re-run the whole sequence every token
    for r in reqs:
        seq = list(r["prompt_ids"])
        for expected in oracle[r["request_id"]]:
            with torch.inference_mode():
                logits = model(input_ids=torch.tensor([seq])).logits[0, -1]
            tok = int((logits == logits.max()).nonzero()[0])
            assert tok == expected
            seq.append(expected)
