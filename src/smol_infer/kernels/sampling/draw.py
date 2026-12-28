from __future__ import annotations

import torch
from torch import Tensor

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

# Probabilities become integer weights of about 2**31 in total. Integer sums are
# exact in any order, whereas a parallel float cumsum on an accelerator is neither
# deterministic nor monotonic. Every product below fits in 63 bits.
WEIGHT_SCALE = 2**31
DRAW_BITS = 31
TOP_P_BITS = 30


@register_kernel(name="draw_tokens", variant="torch")
@profiled("draw_tokens.torch")
def draw_tokens(probs: Tensor, draw: Tensor, top_p: Tensor | None) -> Tensor:
    """Draw one token per row of float32 ``[rows, vocab]`` probabilities.

    ``draw`` and ``top_p`` are int64 ``[rows, 1]`` fixed-point fractions of a
    row's total weight, with ``DRAW_BITS`` and ``TOP_P_BITS`` bits. Only the most
    likely tokens whose weight reaches ``top_p`` can be drawn, where lower IDs win
    ties. ``None`` allows all tokens. Returns ``[rows]`` IDs.
    """
    if top_p is None:
        weights = (probs * WEIGHT_SCALE).long()
    else:
        sorted_probs, order = probs.sort(dim=-1, descending=True, stable=True)
        sorted_weights = (sorted_probs * WEIGHT_SCALE).long()
        cumulative = sorted_weights.cumsum(dim=-1)
        limit = (cumulative[:, -1:] * top_p) >> TOP_P_BITS
        # Keep the token that crosses the limit, so at least one remains.
        sorted_weights.masked_fill_(cumulative - sorted_weights >= limit, 0)
        # Draw in vocabulary order: rounding that swaps two near-tied tokens in
        # the sorted order would otherwise change which one a draw selects.
        weights = torch.empty_like(sorted_weights).scatter_(-1, order, sorted_weights)
    cumulative = weights.cumsum(dim=-1)
    target = (cumulative[:, -1:] * draw) >> DRAW_BITS
    # The first cumulative weight above the target never has zero weight.
    return torch.searchsorted(cumulative, target, right=True).squeeze(-1)
