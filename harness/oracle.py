"""Independent greedy oracle: each request runs alone, 128-token prefill chunks, one-token decodes.

Deliberately shares no code with twoclocks/ (its own HF calls and its own explicit lowest-ID
tie-break), so a bug in the engine or in its model wrapper shows up as a mismatch.
"""
from __future__ import annotations

CHUNK = 128


class HFBackend:
    """Minimal Hugging Face wrapper: step(ids, state) -> greedy token after those ids."""

    def __init__(self, model, device):
        import torch

        self._torch = torch
        self.model = model
        self.device = device

    def start(self):
        return {"cache": None}

    def step(self, ids, state):
        torch = self._torch
        x = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model(input_ids=x, past_key_values=state["cache"], use_cache=True)
            state["cache"] = out.past_key_values
            row = out.logits[0, -1]
            best = row.max()
            return int((row == best).nonzero()[0].item())  # nonzero() is ascending: lowest ID wins


def greedy_oracle(backend, prompt_ids, output_tokens, chunk=CHUNK):
    state = backend.start()
    pos, tok = 0, None
    while pos < len(prompt_ids):
        piece = prompt_ids[pos : pos + chunk]
        pos += len(piece)
        tok = backend.step(piece, state)  # after the final chunk this is the first output token
    out = [tok]
    while len(out) < output_tokens:
        out.append(backend.step([out[-1]], state))
    return out


def oracle_for_requests(backend, requests, chunk=CHUNK):
    memo, result = {}, {}
    for r in requests:
        key = (tuple(r["prompt_ids"]), int(r["output_tokens"]))
        if key not in memo:
            memo[key] = greedy_oracle(backend, list(r["prompt_ids"]), key[1], chunk)
        result[r["request_id"]] = memo[key]
    return result
