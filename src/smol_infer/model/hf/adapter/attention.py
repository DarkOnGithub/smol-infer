"""Full attention: Hugging Face's cache updates and attention interface."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from torch import Tensor, nn
from transformers import AttentionInterface
from transformers.cache_utils import CacheLayerMixin, DynamicLayer

from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.model.hf.adapter.layer import EngineLayer

ATTENTION_NAME = "smol_infer_paged"


class PagedLayer(CacheLayerMixin, EngineLayer):
    """Write keys and values to blocks; the attention function reads them there."""

    is_sliding = False

    def __init__(
        self,
        probed: DynamicLayer,
        modules: Iterable[nn.Module],
        window: int | None = None,
    ) -> None:
        """Take shapes from a used cache layer and serve the block's ``modules``.

        With a ``window``, tokens see only that many, including themselves.
        """
        super().__init__()
        self.spec = CacheSpec(
            tensors=tuple(
                # HF layout is [batch, heads, time, dim].
                TensorSpec(name, (tensor.shape[1], tensor.shape[3]), tensor.dtype)
                for name, tensor in (("key", probed.keys), ("value", probed.values))
            ),
            retention=(
                CacheRetention.FULL if window is None else CacheRetention.SLIDING
            ),
            metadata={} if window is None else {"window": window},
        )
        for module in modules:
            module.smol_infer_layer = self

    def update(
        self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any
    ) -> tuple[Tensor, Tensor]:
        self.context.write_kv(
            self, key_states[0].transpose(0, 1), value_states[0].transpose(0, 1)
        )
        return key_states, value_states

    def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:
        pass

    # Positions are passed in and the attention kernel applies causality, so HF
    # needs no lengths: a pack has no single one.
    def get_seq_length(self) -> int:
        return 0

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return query_length, 0

    def get_max_length(self) -> int:
        return -1


def _paged_attention(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    scaling: float | None = None,
    **kwargs: Any,
) -> tuple[Tensor, None]:
    layer: PagedLayer = module.smol_infer_layer
    attended = layer.context.run_attention(layer, query[0].transpose(0, 1), scaling)
    return attended.unsqueeze(0), None


# No mask function is registered, so HF skips building masks for this name.
AttentionInterface.register(ATTENTION_NAME, _paged_attention)
