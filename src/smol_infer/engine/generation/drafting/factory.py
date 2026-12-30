from __future__ import annotations

from smol_infer.engine.generation.drafting.assistant import AssistantDrafter
from smol_infer.engine.generation.drafting.base import Drafter
from smol_infer.engine.generation.drafting.block import BlockDrafter
from smol_infer.engine.generation.drafting.mtp import MTPDrafter
from smol_infer.model.base_model import BaseModel


def create_drafter(model: BaseModel, num_tokens: int) -> Drafter:
    """Create the drafter for the head that ``model`` was loaded with.

    Heads that draft whole blocks only accept their own ``num_tokens``.
    """
    if getattr(model.mtp, "reads_target_cache", False):
        return AssistantDrafter(num_tokens)
    if hasattr(model.mtp, "block_size"):
        return BlockDrafter(num_tokens)
    return MTPDrafter(num_tokens)
