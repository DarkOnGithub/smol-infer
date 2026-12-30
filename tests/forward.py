from torch import Tensor

from smol_infer.config.cache_config import CacheConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.model import BaseModel, ForwardContext


def single_forward(model: BaseModel, tokens: Tensor, positions: Tensor) -> Tensor:
    """Run one whole request in one chunk on a fresh cache.

    This is the reference for chunked and batched execution. It is itself
    compared with Hugging Face in the parity tests.
    """
    return model(tokens, positions, forward_context=_fresh_context(model, tokens))


def single_mtp_forward(
    model: BaseModel, tokens: Tensor, positions: Tensor, previous_hidden: Tensor
) -> Tensor:
    """Run the model's MTP head like :func:`single_forward`."""
    context = _fresh_context(model, tokens)
    return model.forward_mtp(
        tokens, positions, previous_hidden, forward_context=context
    )


def _fresh_context(model: BaseModel, tokens: Tensor) -> ForwardContext:
    manager = CacheManager(
        model.cache_layers(),
        CacheConfig(num_blocks=tokens.numel(), block_size=1, max_requests=1),
        device=tokens.device,
    )
    metadata = manager.reserve(manager.create_request_cache(), tokens.numel())
    return ForwardContext(cache=manager.create_cache_context((metadata,)))
