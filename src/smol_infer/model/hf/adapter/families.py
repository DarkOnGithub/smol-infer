"""Model families whose cache use the adapter cannot find by probing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from torch import Tensor
from transformers import PreTrainedModel
from transformers.cache_utils import CacheLayerMixin

from smol_infer.model.hf.adapter.layer import EngineLayer


@dataclass(frozen=True, slots=True)
class AdaptedDecoder:
    """The cache of a decoder whose modules now run on the engine.

    ``cache_layers`` is what Hugging Face's code indexes, which can be more than one
    per module. ``engine_layers`` own the storage. A cache layer with both keys and
    recurrent states needs several, because each has a single retention.

    ``split_hidden`` takes the input of the output head from the decoder's hidden
    states, if those also hold what a drafting head needs.
    """

    cache_layers: list[CacheLayerMixin]
    engine_layers: list[EngineLayer]
    split_hidden: Callable[[Tensor], Tensor] | None = None


# Model folders with an ``adapter.adapt`` function, by the ``model_type`` of the
# decoder's config.
_FAMILIES = {
    "gemma4_text": "gemma4",
    "inkling2_loop_text": "inkling2",
    "qwen4_moe_text": "qwen4",
    "qwen4_text": "qwen4",
}


def find_family(
    decoder: PreTrainedModel,
) -> Callable[[PreTrainedModel], AdaptedDecoder] | None:
    """Return the function that adapts ``decoder``, or None to probe its cache."""
    name = _FAMILIES.get(decoder.config.model_type)
    if name is None:
        return None
    return import_module(f"smol_infer.model.hf.{name}.adapter").adapt


def find_mtp_family(
    decoder: PreTrainedModel,
) -> Callable[[Any], AdaptedDecoder] | None:
    """Return the function that adapts the MTP head of ``decoder``, if it needs one."""
    name = _FAMILIES.get(decoder.config.model_type)
    if name is None:
        return None
    module = import_module(f"smol_infer.model.hf.{name}.adapter")
    return getattr(module, "adapt_mtp", None)
