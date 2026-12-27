from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b
from math import ceil

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.engine.generation.request import RequestState
from smol_infer.telemetry import profiled

# Probabilities become integer weights of about 2**31 in total. Integer sums are
# exact in any order, whereas a parallel float cumsum on an accelerator is neither
# deterministic nor monotonic. Every product below fits in 63 bits.
WEIGHT_SCALE = 2**31
DRAW_BITS = 31
TOP_P_BITS = 30


@dataclass(frozen=True, slots=True)
class SamplingInputs:
    """Device parameters with one value per sampled row, each shaped ``[rows, 1]``.

    Rows are ordered by request, then by output position.
    """

    temperature: Tensor
    # Fixed-point fractions of a row's total weight.
    draw: Tensor
    top_p: Tensor
    # Known on the host, so skipping the sort needs no synchronization.
    has_top_p: bool
    tokens_per_request: int = 1

    def at(self, index: int) -> SamplingInputs:
        """Select each request's row for its output ``index`` positions ahead."""
        step = self.tokens_per_request
        return SamplingInputs(
            self.temperature[index::step],
            self.draw[index::step],
            self.top_p[index::step],
            self.has_top_p,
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
    draw, top_p = upload(
        [
            [
                random_draw(state.sampling.seed, len(state.output_token_ids) + index)
                for state in states
                for index in range(num_tokens)
            ],
            [ceil(p.top_p * 2**TOP_P_BITS) for p in params],
        ],
        device,
    ).unsqueeze(-1)
    return SamplingInputs(
        temperature=temperature.unsqueeze(-1),
        draw=draw,
        top_p=top_p,
        has_top_p=any(p.temperature > 0 and p.top_p < 1 for p in params),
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
    # rows divide by zero here, and their result is discarded at the end.
    logits = logits - logits.gather(-1, greedy.unsqueeze(-1))
    probs = (logits / inputs.temperature).softmax(dim=-1)
    if inputs.has_top_p:
        sorted_probs, order = probs.sort(dim=-1, descending=True, stable=True)
        sorted_weights = (sorted_probs * WEIGHT_SCALE).long()
        cumulative = sorted_weights.cumsum(dim=-1)
        limit = (cumulative[:, -1:] * inputs.top_p) >> TOP_P_BITS
        # Keep the token that crosses the limit, so at least one remains.
        sorted_weights.masked_fill_(cumulative - sorted_weights >= limit, 0)
        # Draw in vocabulary order: rounding that swaps two near-tied tokens in
        # the sorted order would otherwise change which one a draw selects.
        weights = torch.empty_like(sorted_weights).scatter_(-1, order, sorted_weights)
    else:
        weights = (probs * WEIGHT_SCALE).long()
    cumulative = weights.cumsum(dim=-1)
    target = (cumulative[:, -1:] * inputs.draw) >> DRAW_BITS
    # The first cumulative weight above the target never has zero weight.
    sampled = torch.searchsorted(cumulative, target, right=True).squeeze(-1)
    return torch.where(inputs.temperature.squeeze(-1) > 0, sampled, greedy)
