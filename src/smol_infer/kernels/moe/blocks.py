from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True, eq=False)
class ExpertBlocks:
    """Pairs of a token and one of its experts, in blocks that share an expert.

    Pairs are numbered ``token * top_k + rank``. Block ``b`` holds the pairs
    ``order[first[b] : first[b] + count[b]]``, at most ``size``, which all use
    ``expert[b]``. The number of blocks depends only on that of pairs, so that no
    shape needs a host sync. Spare blocks have a count of zero.

    With a ``size`` of one, block ``b`` is pair ``b`` and the other fields are None.
    """

    size: int
    expert: Tensor
    order: Tensor | None = None
    first: Tensor | None = None
    count: Tensor | None = None


def group_by_expert(top_k_index: Tensor, num_experts: int, size: int) -> ExpertBlocks:
    """Divide the pairs of ``[tokens, top_k]`` expert choices into blocks."""
    experts = top_k_index.flatten()
    if size == 1:
        return ExpertBlocks(1, experts)
    device, pairs = experts.device, experts.numel()
    # Every expert in use can leave one block incomplete.
    num_blocks = (pairs + min(pairs, num_experts) * (size - 1)) // size

    ordered, order = experts.sort(stable=True)
    # Expert e has the sorted pairs from bounds[e] to bounds[e + 1].
    bounds = torch.searchsorted(ordered, torch.arange(num_experts + 1, device=device))
    starts, ends = bounds[:-1], bounds[1:]
    blocks_per_expert = (ends - starts + size - 1) // size
    block_ends = blocks_per_expert.cumsum(0)

    block = torch.arange(num_blocks, device=device)
    # Spare blocks fall behind the last expert. Clamped to it, they start at or
    # after its end, which leaves them without pairs.
    expert = torch.searchsorted(block_ends, block, right=True)
    expert = expert.clamp_(max=num_experts - 1)
    index_in_expert = block - (block_ends - blocks_per_expert)[expert]
    first = starts[expert] + index_in_expert * size
    count = (ends[expert] - first).clamp_(0, size)
    return ExpertBlocks(size, expert, order, first, count)
