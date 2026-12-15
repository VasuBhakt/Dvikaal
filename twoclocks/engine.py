"""Optimized engine: batched decode with FIFO 128-token prefill and logits_to_keep."""
from __future__ import annotations

from .baseline import BaselineEngine


class BatchedEngine(BaselineEngine):
    """Extends BaselineEngine by batching all active DECODE streams into one forward pass.

    Setting ``batch_decode=False`` yields the ablation variant: identical FIFO scheduling,
    128-token prefill chunks, and ``keep_all_logits=False``, with decode unbatched.
    """

    def __init__(self, context, *, batch_decode=True, chunk_size=128, runner=None, profile=None, trace=False):
        super().__init__(
            context,
            chunk_size=chunk_size,
            runner=runner,
            profile=profile,
            trace=trace,
            keep_all_logits=False,
        )
        self.batch_decode = bool(batch_decode)

    def _run_decodes(self, decoding, emit, record):
        if not self.batch_decode or len(decoding) <= 1:
            return super()._run_decodes(decoding, emit, record)

        toks, caches = self.runner.forward_batch_decode(
            [r.last_token for r in decoding],
            [r.cache for r in decoding],
            [r.context_len for r in decoding],
        )
        for r, tok, cache in zip(decoding, toks, caches):
            r.cache = cache
            self._commit(r, tok, emit)
            if record is not None:
                record["decode"].append(r.request_id)
