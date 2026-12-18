from dataclasses import dataclass

from smol_infer.engine.cache.cache_manager import CacheContext


@dataclass
class ForwardContext:
    """Per-forward inputs supplied by the scheduler.

    Cached execution carries a read-only :class:`CacheContext`; allocation and
    request lifecycle remain with the scheduler and ``CacheManager``. For one
    request::

        metadata = manager.reserve(request, input_ids.numel())
        cache = manager.create_cache_context((metadata,))
        context = ForwardContext(cache=cache)
        hidden = model(input_ids, positions, forward_context=context)
        request.advance(metadata.num_new_tokens)

    Positions are absolute within each request, including its cached prefix.
    Release request caches only after device work has completed.
    """

    cache: CacheContext | None = None
