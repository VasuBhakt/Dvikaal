"""Per-request state. Each request owns its KV cache exclusively."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

QUEUED, PREFILL, DECODE, DONE = "queued", "prefill", "decode", "done"


@dataclass
class RequestState:
    request_id: str
    prompt_ids: list
    output_tokens: int
    arrival_ms: float
    seq: int                       # order of arrival at the engine (FIFO key)
    phase: str = QUEUED
    cache: Any = None              # Hugging Face cache object; None until the first forward
    prefill_pos: int = 0           # prompt tokens already processed
    emitted: int = 0               # tokens committed so far
    last_token: Optional[int] = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def remaining_prefill(self) -> int:
        return len(self.prompt_ids) - self.prefill_pos

    @property
    def context_len(self) -> int:
        """Tokens currently held in this request's KV cache."""
        return self.prefill_pos + max(self.emitted - 1, 0)
