"""Read-only cache view consumed by a model forward."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any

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
    _shared: dict[tuple[Hashable, int, int], tuple[object, Any]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def get_layer_cache(self, layer: AttentionMixin) -> LayerCacheContext:
        return self.layer_caches[id(layer)]

    def shared[T](
        self,
        name: Hashable,
        group_index: int,
        rows: object,
        build: Callable[[], T],
    ) -> T:
        """Return ``build()``, computed once per forward for a group and its rows.

        Layers of one cache group read identical indices, so the first layer
        uploads them and the others reuse the device tensors. ``rows`` is the
        metadata object, or tuple of them, that ``build`` reads; it is matched by
        identity, which avoids hashing every slot mapping.
        """
        key = (name, group_index, id(rows))
        entry = self._shared.get(key)
        if entry is None:
            # Holding ``rows`` keeps its id from being reused within the forward.
            entry = self._shared[key] = (rows, build())
        return entry[1]
