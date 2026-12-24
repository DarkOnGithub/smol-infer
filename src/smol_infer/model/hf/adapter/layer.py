from __future__ import annotations

from smol_infer.components.mixins.attention_mixin import AttentionMixin, CacheSpec
from smol_infer.engine.cache.context import CacheContext


class EngineLayer(AttentionMixin):
    """Cache storage of one Hugging Face layer, bound to the current forward.

    Subclasses also implement the Hugging Face cache layer they replace.
    """

    context: CacheContext
    spec: CacheSpec

    def get_cache_specs(self) -> CacheSpec:
        return self.spec
