from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b
from math import ceil

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.engine.generation.request import RequestState
from smol_infer.kernels import use_kernel
from smol_infer.kernels.sampling import DRAW_BITS, TOP_P_BITS
from smol_infer.telemetry import profiled


@dataclass(frozen=True, slots=True)
class SamplingInputs:
    """Device parameters with one value per sampled row, each shaped ``[rows, 1]``.

    Rows are ordered by request, then by output position.
    """

    temperature: Tensor
    # Fixed-point fractions of a row's total weight.
    draw: Tensor
    # ``None`` if no row restricts its tokens, which is cheaper.
    top_p: Tensor | None
    tokens_per_request: int = 1

    def at(self, index: int) -> SamplingInputs:
        """Select each request's row for its output ``index`` positions ahead."""
        step = self.tokens_per_request
        return SamplingInputs(
            self.temperature[index::step],
            self.draw[index::step],
            None if self.top_p is None else self.top_p[index::step],
        )


def random_draw(seed: int, position: int) -> int:
    """Uniform integer below ``2**DRAW_BITS``, fixed by seed and output position."""
    digest = blake2b(f"{seed}:{position}".encode(), digest_size=4).digest()
    return int.from_bytes(digest) >> (32 - DRAW_BITS)


def upload_sampling_inputs(
    states: Sequence[RequestState], device: torch.device, num_tokens: int = 1
) -> SamplingInputs | None:
    """Upload parameters for the next ``num_tokens`` outputs of each state.

    Returns ``None`` when every row is greedy, which needs no parameters.
    """
    params = [state.sampling for state in states for _ in range(num_tokens)]
    if all(p.temperature == 0 for p in params):
        return None
    temperature = upload([p.temperature for p in params], device, torch.float32)
    fractions = [
        [
            random_draw(state.sampling.seed, len(state.output_token_ids) + index)
            for state in states
            for index in range(num_tokens)
        ]
    ]
    if any(p.temperature > 0 and p.top_p < 1 for p in params):
        fractions.append([ceil(p.top_p * 2**TOP_P_BITS) for p in params])
    draw, *top_p = upload(fractions, device).unsqueeze(-1)
    return SamplingInputs(
        temperature=temperature.unsqueeze(-1),
        draw=draw,
        top_p=top_p[0] if top_p else None,
        tokens_per_request=num_tokens,
    )


@profiled("sample_tokens")
def sample_tokens(logits: Tensor, inputs: SamplingInputs | None) -> Tensor:
    """Choose one token per row of ``[rows, vocab]`` logits, as ``[rows]`` IDs.

    A row's token depends only on its own logits and parameters. Rows with
    temperature zero take the argmax.
    """
    greedy = logits.argmax(dim=-1)
    if inputs is None:
        return greedy
    logits = logits.float()
    # A zero maximum keeps tiny temperatures from overflowing to infinity. Greedy
    # rows use any valid temperature, since their result is discarded at the end.
    logits = logits - logits.gather(-1, greedy.unsqueeze(-1))
    is_sampled = inputs.temperature > 0
    probs = (logits / inputs.temperature.where(is_sampled, 1)).softmax(dim=-1)
    draw_tokens = use_kernel("draw_tokens", probs.device.type, dtype=probs.dtype)
    sampled = draw_tokens(probs, inputs.draw, inputs.top_p)
    return torch.where(is_sampled.squeeze(-1), sampled, greedy)
