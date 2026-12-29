"""Build Hugging Face models from GGUF files, with our quantized layers in them."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, PreTrainedConfig, PreTrainedModel
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

from smol_infer.components.quantized import tied_head
from smol_infer.model.gguf import GGUFFile, load_gguf_weights
from smol_infer.model.hf.adapter.gemma4 import use_expert_kernel
from smol_infer.model.hf.gguf_sources import gguf_architecture, hf_gguf_sources


def _rebuild_buffers(model: nn.Module, device: torch.device) -> None:
    """Recompute what GGUF files leave out: rotary frequencies, embedding scales."""
    for name, module in list(model.named_modules()):
        config: Any = getattr(module, "config", None)
        scale: Any = getattr(module, "scalar_embed_scale", None)
        if scale is not None:
            module.embed_scale = torch.tensor(scale, device=device)
        if "RotaryEmbedding" in type(module).__name__ and config is not None:
            model.set_submodule(name, type(module)(config).to(device))
    missing = [name for name, buffer in model.named_buffers() if buffer.is_meta]
    if missing:
        raise ValueError(f"GGUF files cannot restore the buffers {', '.join(missing)}")


def load_hf_gguf(
    config: PreTrainedConfig,
    file: GGUFFile,
    device: torch.device,
    dtype: torch.dtype,
    quantized_linear: str | None = None,
) -> PreTrainedModel:
    """Build the text model of ``config`` with weights from a GGUF file.

    Quantized matrices use our layers and stay packed. Other parts of a multimodal
    model are left out, since GGUF stores them in separate files.

    Raises:
        ValueError: If Transformers cannot translate the model type, the file does not
            match it, or a quantized tensor does not fit our layers.
    """
    config = config.get_text_config()
    architecture = gguf_architecture(config.model_type)
    file.check_architecture(architecture)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    sources = hf_gguf_sources(model, file, architecture)
    # The file decides whether the head is tied, as converters can store it twice.
    # The setter for output embeddings does not accept None, hence ``lm_head``.
    tied = "output.weight" not in file.tensors
    if tied:
        model.lm_head = None
    else:
        shape = model.lm_head.weight.shape
        model.lm_head.weight = nn.Parameter(torch.empty(shape, device="meta"))
    load_gguf_weights(model, file, sources, device, dtype, quantized_linear)
    if tied:
        model.lm_head = tied_head(model.get_input_embeddings())
    _rebuild_buffers(model, device)
    for module in model.modules():
        if isinstance(module, Gemma4TextExperts):
            use_expert_kernel(module)
    return model.eval()
