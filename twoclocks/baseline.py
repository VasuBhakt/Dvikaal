"""Reference engine: the target-only baseline described in the participant brief.

Per call to ``step``:
  1. queue the new arrivals, then admit FIFO while fewer than ``max_active`` are active;
  2. decode one token for every request that was already decoding, in admission order;
  3. run ONE prefill chunk (default 128 tokens) for the oldest request still in prefill;
     the final chunk's logits give that request's first token.
Every forward holds exactly one request. EOS is an ordinary token: each request
emits exactly ``output_tokens`` tokens.
"""
from __future__ import annotations

from collections import deque

from .request_state import DECODE, DONE, PREFILL, QUEUED, RequestState
from .runner import ModelRunner


class BaselineEngine:
    def __init__(self, context, *, chunk_size=128, runner=None, profile=None, trace=False, keep_all_logits=True):
        self.max_active = int(context.max_active)
        self.chunk_size = int(chunk_size)
        self.runner = (
            runner
            if runner is not None
            else ModelRunner(context.target, context.device, profile=profile, keep_all_logits=keep_all_logits)
        )
        self.waiting = deque()
        self.active = []  # admission order
        self._seen = set()
        self._seq = 0
        # counters for the report
        self.steps = 0
        self.max_active_seen = 0
        self.max_waiting_seen = 0
        self.trace = [] if trace else None  # one record per step: decodes + the prefill chunk

    # ---- public API used by the driver -------------------------------------------------
    def has_work(self) -> bool:
        return bool(self.waiting or self.active)

    def step(self, arrivals, emit):
        for a in arrivals:
            self._enqueue(a)
        self._admit()
        record = {"step": self.steps, "decode": [], "prefill": None} if self.trace is not None else None

        decoding = [r for r in self.active if r.phase == DECODE]  # already decoding at step start
        self._run_decodes(decoding, emit, record)

        oldest = next((r for r in self.active if r.phase == PREFILL), None)
        if oldest is not None:
            start = oldest.prefill_pos
            self._prefill_chunk(oldest, emit)
            if record is not None:
                record["prefill"] = (oldest.request_id, start, oldest.prefill_pos)

        self.active = [r for r in self.active if r.phase != DONE]
        self.steps += 1
        if record is not None:
            self.trace.append(record)

    def stats(self):
        return {
            "steps": self.steps,
            "max_active_seen": self.max_active_seen,
            "max_waiting_seen": self.max_waiting_seen,
            "forwards": dict(getattr(self.runner, "forwards", {})),
            "tokens": dict(getattr(self.runner, "tokens", {})),
            "margin_fallbacks": getattr(self.runner, "margin_fallbacks", 0),
        }

    # ---- internals ---------------------------------------------------------------------
    def _enqueue(self, a):
        rid = str(a["request_id"])
        if rid in self._seen:
            raise ValueError(f"duplicate request id {rid!r}")
        prompt = [int(t) for t in a["prompt_ids"]]
        if not prompt:
            raise ValueError(f"request {rid!r} has an empty prompt")
        self._seen.add(rid)
        self.waiting.append(
            RequestState(rid, prompt, int(a["output_tokens"]), float(a["arrival_ms"]), self._seq)
        )
        self._seq += 1
        self.max_waiting_seen = max(self.max_waiting_seen, len(self.waiting))

    def _admit(self):
        while self.waiting and len(self.active) < self.max_active:
            r = self.waiting.popleft()
            r.phase = PREFILL
            self.active.append(r)
        self.max_active_seen = max(self.max_active_seen, len(self.active))

    def _commit(self, r, tok, emit):
        r.last_token = tok
        r.emitted += 1
        emit(r.request_id, tok)  # token is already host-ready (python int)
        if r.emitted >= r.output_tokens:
            r.phase = DONE
            r.cache = None  # release this request's KV

    def _run_decodes(self, decoding, emit, record):
        for r in decoding:
            self._decode_one(r, emit)
            if record is not None:
                record["decode"].append(r.request_id)

    def _decode_one(self, r, emit):
        tok, r.cache = self.runner.forward([r.last_token], r.cache, "decode", True, r.context_len)
        self._commit(r, tok, emit)

    def _prefill_chunk(self, r, emit):
        chunk = r.prompt_ids[r.prefill_pos : r.prefill_pos + self.chunk_size]
        final = r.prefill_pos + len(chunk) >= r.prompt_len
        tok, r.cache = self.runner.forward(chunk, r.cache, "prefill", final, r.prefill_pos)
        r.prefill_pos += len(chunk)
        if final:
            r.phase = DECODE
            self._commit(r, tok, emit)
