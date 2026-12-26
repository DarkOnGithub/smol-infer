from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


class TokenEmbedding(nn.Embedding):
    """Token embeddings that can also serve as the output head.

    :class:`QuantizedEmbedding` has the same interface, so that models with tied
    weights work with either.
    """

    def project(self, hidden_states: Tensor) -> Tensor:
        """Return ``[..., vocab]`` logits."""
        return F.linear(hidden_states, self.weight)
