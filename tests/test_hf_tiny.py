"""Exercises the real Hugging Face code path on a tiny random Qwen2 (CPU, fp32). Skipped without torch/transformers."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from fakes import context, req  # noqa: E402
from harness.oracle import HFBackend, oracle_for_requests  # noqa: E402
from harness.replay import replay  # noqa: E402
from twoclocks.baseline import BaselineEngine  # noqa: E402
from twoclocks.runner import ModelRunner, greedy_token, greedy_tokens  # noqa: E402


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


def test_greedy_tokens_lowest_id_on_ties():
    batch = torch.full((3, 1000), -2.0, dtype=torch.float16)
    batch[0, [15, 800]] = 1.0
    batch[1, [0, 999]] = 4.0
    assert greedy_tokens(batch) == [15, 0, 0]


def test_batched_decode_matches_single_fp32(model):
    """Verify left-padding, attention_mask, position_ids, and DynamicCache scatter against B=1."""
    torch.manual_seed(1)
    prompts = [
        torch.randint(0, 97, (7,)).tolist(),
        torch.randint(0, 97, (19,)).tolist(),
        torch.randint(0, 97, (3,)).tolist(),
        torch.randint(0, 97, (45,)).tolist(),
    ]
    captured = []
    handle = model.register_forward_hook(lambda _m, _inp, out: captured.append(out.logits[:, -1, :].detach().clone()))
    try:
        runner_b = ModelRunner(model, "cpu", verify_margin=0.0)
        runner_s = ModelRunner(model, "cpu", verify_margin=0.0)

        b_caches, s_caches = [], []
        b_toks, s_toks = [], []
        ctx_lens = [len(p) for p in prompts]

        for p in prompts:
            tok_b, cache_b = runner_b.forward(p, None, "prefill", want_next=True, ctx=0)
            tok_s, cache_s = runner_s.forward(p, None, "prefill", want_next=True, ctx=0)
            b_toks.append(tok_b)
            s_toks.append(tok_s)
            b_caches.append(cache_b)
            s_caches.append(cache_s)
        captured.clear()

        max_diff = 0.0
        for step in range(4):
            # Drop the shortest request on step 2 to test dynamic batch shrinkage + cache isolation.
            if step == 2:
                active = [0, 1, 3]
                b_toks = [b_toks[i] for i in active]
                b_caches = [b_caches[i] for i in active]
                ctx_lens = [ctx_lens[i] for i in active]
                s_toks = [s_toks[i] for i in active]
                s_caches = [s_caches[i] for i in active]

            b_toks, b_caches = runner_b.forward_batch_decode(b_toks, b_caches, ctx_lens)
            batch_logits = captured.pop(0)

            next_s_toks, next_s_caches = [], []
            single_logits = []
            for i in range(len(s_toks)):
                t, c = runner_s.forward([s_toks[i]], s_caches[i], "decode", want_next=True, ctx=ctx_lens[i])
                next_s_toks.append(t)
                next_s_caches.append(c)
                single_logits.append(captured.pop(0)[0])
            s_toks, s_caches = next_s_toks, next_s_caches
            ctx_lens = [c + 1 for c in ctx_lens]

            for i, c in enumerate(b_caches):
                assert c.get_seq_length() == ctx_lens[i]
            assert b_toks == s_toks
            step_diff = (batch_logits - torch.stack(single_logits)).abs().max().item()
            max_diff = max(max_diff, step_diff)

        assert max_diff < 1e-4, f"FP32 batched vs single logit diff too large: {max_diff}"
    finally:
        handle.remove()


def test_submission_variants_match_oracle_tiny_hf(model):
    import submission

    reqs = [req(f"e{i}", [0, 0, 4, 4, 8][i], [1, 130, 257, 40, 300][i], [3, 6, 4, 1, 5][i], seed=i) for i in range(5)]
    for r in reqs:
        r["prompt_ids"] = [t % 97 for t in r["prompt_ids"]]
    oracle = oracle_for_requests(HFBackend(model, "cpu"), reqs)
    ctx = context()
    ctx.target = model

    for variant in ("optimized", "ablation"):
        res = replay(lambda v=variant: submission.make_engine(ctx, v), reqs)
        assert not res.violations
        assert res.trial["token_ids"] == oracle


def test_margin_fallback_triggers_and_matches_oracle(model):
    from twoclocks.engine import BatchedEngine

    reqs = [req(f"m{i}", 0, [10, 25, 40][i], 4, seed=i) for i in range(3)]
    for r in reqs:
        r["prompt_ids"] = [t % 97 for t in r["prompt_ids"]]
    oracle = oracle_for_requests(HFBackend(model, "cpu"), reqs)

    runner = ModelRunner(model, "cpu", keep_all_logits=False, verify_margin=10.0)
    res = replay(lambda: BatchedEngine(context(), batch_decode=True, runner=runner), reqs)
    assert not res.violations
    assert res.trial["token_ids"] == oracle
    assert runner.margin_fallbacks > 0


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
