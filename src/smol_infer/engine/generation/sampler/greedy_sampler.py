from __future__ import annotations

from torch import Tensor


class GreedySampler:
    """Deterministic argmax sampler used by default for generation."""

    def sample(self, logits: Tensor) -> Tensor:
        return logits.argmax(dim=-1)
