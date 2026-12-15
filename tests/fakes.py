"""Test doubles: a fake clock, a deterministic fake language model, and runner/backend wrappers."""
import types
import zlib


class FakeClock:
    def __init__(self):
        self.t = 0.0  # seconds

    def time(self):
        return self.t

    def advance_ms(self, ms):
        self.t += ms / 1000.0

    def sleep(self, s):
        self.t += max(s, 0.0005)  # always make progress


class FakeLM:
    """Causal 'language model': the next token depends only on the full prefix. Small vocab => frequent ties."""

    VOCAB = 11

    def greedy(self, prefix):
        h = zlib.crc32(repr(tuple(prefix)).encode())
        logits = [(h >> (3 * i)) % 4 for i in range(self.VOCAB)]  # values 0..3, so ties are common
        best = max(logits)
        return logits.index(best)  # first maximal index: lowest ID wins


class FakeRunner:
    """Same interface as twoclocks.runner.ModelRunner, backed by FakeLM, advancing a FakeClock."""

    def __init__(self, clock, lm=None, prefill_ms_per_token=0.05, decode_ms=2.0):
        self.clock, self.lm = clock, lm or FakeLM()
        self.pm, self.dm = prefill_ms_per_token, decode_ms
        self.forwards, self.tokens = {}, {}

    def forward(self, ids, cache, kind, want_next=True, ctx=0):
        cache = list(cache or [])
        cache.extend(ids)
        self.clock.advance_ms(self.dm if kind == "decode" else 1.0 + self.pm * len(ids))
        self.forwards[kind] = self.forwards.get(kind, 0) + 1
        self.tokens[kind] = self.tokens.get(kind, 0) + len(ids)
        return (self.lm.greedy(cache) if want_next else None), cache

    def forward_batch_decode(self, token_ids, caches, ctx_lens):
        if not token_ids:
            return [], []
        self.clock.advance_ms(self.dm)
        self.forwards["decode"] = self.forwards.get("decode", 0) + 1
        self.tokens["decode"] = self.tokens.get("decode", 0) + len(token_ids)
        toks, new_caches = [], []
        for tok, c in zip(token_ids, caches):
            nc = list(c or [])
            nc.append(tok)
            toks.append(self.lm.greedy(nc))
            new_caches.append(nc)
        return toks, new_caches


class FakeBackend:
    """Oracle backend over FakeLM (independent of FakeRunner's cache handling)."""

    def __init__(self, lm=None):
        self.lm = lm or FakeLM()

    def start(self):
        return {"tokens": []}

    def step(self, ids, state):
        state["tokens"] = state["tokens"] + list(ids)
        return self.lm.greedy(state["tokens"])


def context(max_active=8):
    return types.SimpleNamespace(max_active=max_active, target=None, device="cpu", eos_id=0)


def req(rid, arrival, prompt_len, out, steady=False, seed=0):
    prompt = [(seed + 3 * i + len(rid)) % 11 for i in range(prompt_len)]
    return {"request_id": rid, "arrival_ms": arrival, "prompt_ids": prompt, "output_tokens": out, "steady": steady}
