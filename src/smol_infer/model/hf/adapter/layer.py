from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from smol_infer.components.mixins.attention_mixin import AttentionMixin, CacheSpec
from smol_infer.engine.cache.context import CacheContext


class EngineLayer(AttentionMixin):
    """Cache storage of one Hugging Face layer, bound to a context while it runs.

    Subclasses also implement the Hugging Face cache layer they replace.
    """

    context: CacheContext
    spec: CacheSpec

    def get_cache_specs(self) -> CacheSpec:
        return self.spec


@contextmanager
def bind_context(
    layers: Iterable[EngineLayer], context: CacheContext
) -> Iterator[None]:
    """Give ``layers`` the context of one forward, which runs in this block.

    The layers live as long as the model. Holding on to a context would keep its
    engine's whole cache allocated after the engine is gone.
    """
    for layer in layers:
        layer.context = context
    try:
        yield
    finally:
        for layer in layers:
            del layer.context
