from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

import torch
import transformers
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import Tensor
from transformers import AutoConfig, PreTrainedConfig, PreTrainedModel

from smol_infer.config.engine_config import EngineConfig
from smol_infer.model.base_model import BaseModel
from smol_infer.model.gguf import GGUFFile, find_gguf, load_gguf_weights
from smol_infer.model.hf import TransformersModel
from smol_infer.model.hf.adapter.gemma4_assistant import load_assistant
from smol_infer.model.hf.gguf import load_hf_gguf
from smol_infer.model.hf.inkling2_weights import load_inkling2, load_inkling2_head
from smol_infer.model.hf.mtp import load_mtp
from smol_infer.model.hf.qwen4_weights import load_qwen4, load_qwen4_mtp
from smol_infer.model.registry import is_registered, resolve_model

logger = logging.getLogger(__name__)

type Implementation = Literal["auto", "native", "transformers"]

# Checkpoints that Transformers can only load unpacked, or entirely onto the GPU.
_HF_LOADERS = {"inkling2_loop": load_inkling2, "qwen4_moe": load_qwen4}
_HF_MTP_LOADERS = {"inkling2_loop": load_inkling2_head, "qwen4_moe": load_qwen4_mtp}


def load_model(
    model_id: str,
    device: str | torch.device,
    dtype: torch.dtype,
    implementation: Implementation = "auto",
    gguf: str | Path | None = None,
    quantized_linear: str | None = None,
    mtp: bool | str = False,
) -> BaseModel:
    """Load a Hugging Face checkpoint, from the hub or a local path.

    ``auto`` prefers our implementation of the architecture and otherwise runs
    the Hugging Face one through :class:`TransformersModel`.

    ``gguf`` takes the weights from a GGUF file instead, given as a local path or
    ``owner/repo/file.gguf`` on the hub. ``model_id`` then only supplies the config.
    Quantized weights stay quantized, and ``dtype`` applies to everything else.
    Through Hugging Face, this supports architectures that Transformers
    can translate from GGUF, if they only need ordinary linear and embedding layers.
    ``quantized_linear`` names the kernel variant that multiplies them. On CUDA,
    ``triton_int8`` speeds up long prompts by rounding activations to int8.

    ``mtp`` also loads the drafting head, for :func:`create_drafter`. Through Hugging
    Face, a multi-token prediction head must have a single layer, with full attention
    or that of Qwen 4, and cannot come from a GGUF file. Many leave it out anyway.
    Inkling 2 has a head of its own. For Gemma 4 this loads the assistant model:
    ``model_id`` plus ``-assistant``, or the hub ID or local path given as ``mtp``.
    """
    config = AutoConfig.from_pretrained(model_id)
    native = implementation == "native" or (
        implementation == "auto" and is_registered(config)
    )
    logger.debug(
        "loading %s with the %s implementation",
        model_id,
        "native" if native else "Transformers",
    )
    if native:
        model = _build_empty(config, bool(mtp))
        if gguf is None:
            return _load_native(model, model_id, torch.device(device), dtype)
        file = GGUFFile(find_gguf(gguf))
        sources = model.gguf_sources(file)
        load_gguf_weights(
            model, file, sources, torch.device(device), dtype, quantized_linear
        )
        return model.eval()
    if gguf is not None:
        is_gemma = config.model_type in ("gemma4", "gemma4_text")
        if mtp and not is_gemma:
            raise ValueError("loading an MTP head from GGUF needs a native model")
        file = GGUFFile(find_gguf(gguf))
        hf_model = load_hf_gguf(
            config, file, torch.device(device), dtype, quantized_linear
        )
        if not mtp:
            return TransformersModel(hf_model)
        # Assistants are models of their own, small enough to stay unquantized.
        assistant_id = mtp if isinstance(mtp, str) else None
        assistant = load_assistant(model_id, device, dtype, assistant_id)
        return TransformersModel(hf_model, assistant)
    if load := _HF_LOADERS.get(config.model_type):
        load_head = _HF_MTP_LOADERS.get(config.model_type)
        if mtp and load_head is None:
            raise ValueError(f"no MTP head is supported for {config.model_type}")
        hf_model = load(model_id, config, torch.device(device), dtype)
        head: Any = load_head(model_id, hf_model) if mtp and load_head else None
        return TransformersModel(hf_model, head)
    model_type = getattr(transformers, config.architectures[0])
    model = model_type.from_pretrained(model_id, dtype=dtype)
    _drop_other_modalities(model)
    model = model.to(device)
    if not mtp:
        return TransformersModel(model)
    if config.model_type in ("gemma4", "gemma4_text"):
        assistant_id = mtp if isinstance(mtp, str) else None
        assistant = load_assistant(model_id, device, dtype, assistant_id)
        return TransformersModel(model, assistant)
    return TransformersModel(model, load_mtp(model))


def _drop_other_modalities(model: PreTrainedModel) -> None:
    """Free the image and audio parts of a multimodal model, which only gets text."""
    decoder = model.get_decoder()
    wrapper = model.base_model
    if wrapper is decoder:
        return
    for name, module in list(wrapper.named_children()):
        if module is not decoder:
            setattr(wrapper, name, None)


def _build_empty(config: PreTrainedConfig, mtp: bool) -> BaseModel:
    info = resolve_model(config)
    with torch.device("meta"):
        model = info.model_type(config=EngineConfig(config), prefix="")
        if mtp:
            model.add_mtp()
    return model


def _load_native(
    model: BaseModel, model_id: str, device: torch.device, dtype: torch.dtype
) -> BaseModel:
    path = Path(model_id)
    if not path.is_dir():
        path = Path(snapshot_download(model_id, allow_patterns="*.safetensors"))
    wanted = model.state_dict().keys()
    weights: dict[str, Tensor] = {}
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device=str(device)) as checkpoint:
            for name in wanted & set(checkpoint.keys()):
                weights[name] = checkpoint.get_tensor(name).to(dtype)
    model.load_state_dict(weights, assign=True)
    return model.requires_grad_(False).eval()
