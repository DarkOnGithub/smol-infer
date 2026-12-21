"""Read-only cache view consumed by a model forward."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from smol_infer.components.mixins.attention_mixin import AttentionMixin
from smol_infer.engine.cache.metadata import CacheMetadata


@dataclass(frozen=True, slots=True)
class LayerCacheContext:
    """Model-facing bindings for one attention layer's cache storage."""

    group_index: int
    tensors: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class CacheContext:
    """Read-only cache inputs for one model forward.

    Reservations are ordered like requests in the model input. Layer bindings
    expose the allocated tensors and group index without exposing the manager
    or its allocation and request-lifecycle operations.
    """

    metadata: tuple[CacheMetadata, ...]
    layer_caches: Mapping[int, LayerCacheContext]

    def get_layer_cache(self, layer: AttentionMixin) -> LayerCacheContext:
        return self.layer_caches[id(layer)]
