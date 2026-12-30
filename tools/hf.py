"""Run smol-infer models against their Hugging Face reference."""

from copy import deepcopy
from itertools import chain

import torch
import transformers
from torch import nn
from transformers import AutoConfig, PreTrainedModel

from smol_infer.config.engine_config import EngineConfig
from smol_infer.model import (
    BaseModel,
    TransformersModel,
    is_registered,
    resolve_model,
)


def build_from_hf[ModelT: BaseModel](
    model_type: type[ModelT], reference: nn.Module
) -> ModelT:
    """Build our model on top of a loaded HF model's weights, without copying.

    Both models use the same storage, so ours takes the reference's device and
    dtype, and in-place weight writes affect both. Requires matching parameter
    names; reference-only weights, such as a vision tower, are ignored.
    """
    with torch.device("meta"):
        model = model_type(config=EngineConfig(reference.config), prefix="")
    result = model.load_state_dict(reference.state_dict(), strict=False, assign=True)
    if result.missing_keys:
        raise KeyError(f"Reference model has no weights for {result.missing_keys}")
    return model.requires_grad_(False).eval()


def adapt_from_hf(reference: PreTrainedModel) -> TransformersModel:
    """Adapt a copy of a loaded HF model that shares its weights.

    The adapter takes over the model it is given, so ``reference`` stays usable.
    """
    shared = {id(x): x for x in chain(reference.parameters(), reference.buffers())}
    return TransformersModel(deepcopy(reference, shared))


def load_with_reference(
    model_id: str, device: str, dtype: str = "auto"
) -> tuple[PreTrainedModel, dict[str, BaseModel]]:
    """Load a checkpoint's HF model and our versions of it on shared weights.

    ``model_id`` is a hub ID or local path. The versions are ``adapter``, and
    ``native`` for registered architectures. ``auto`` keeps the checkpoint's
    dtype.
    """
    config = AutoConfig.from_pretrained(model_id)
    reference_type = getattr(transformers, config.architectures[0])
    reference = reference_type.from_pretrained(model_id, dtype=dtype)
    reference = reference.to(device).eval()
    models: dict[str, BaseModel] = {"adapter": adapt_from_hf(reference)}
    if is_registered(config):
        models["native"] = build_from_hf(resolve_model(config).model_type, reference)
    return reference, models
