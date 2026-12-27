from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import transformers
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import Tensor
from transformers import AutoConfig, PreTrainedConfig

from smol_infer.config.engine_config import EngineConfig
from smol_infer.model.base_model import BaseModel
from smol_infer.model.gguf import GGUFFile, find_gguf, load_gguf_weights
from smol_infer.model.hf import TransformersModel
from smol_infer.model.hf.gguf import load_hf_gguf
from smol_infer.model.hf.mtp import load_mtp
from smol_infer.model.registry import is_registered, resolve_model

type Implementation = Literal["auto", "native", "transformers"]


def load_model(
    model_id: str,
    device: str | torch.device,
    dtype: torch.dtype,
    implementation: Implementation = "auto",
    gguf: str | Path | None = None,
    quantized_linear: str | None = None,
    mtp: bool = False,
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

    ``mtp`` also loads the multi-token prediction head, for :class:`MTPDrafter`.
    Through Hugging Face, it must have a single full-attention layer and cannot come
    from a GGUF file. Many GGUF files leave it out anyway.
    """
    config = AutoConfig.from_pretrained(model_id)
    native = implementation == "native" or (
        implementation == "auto" and is_registered(config)
    )
    if native:
        model = _build_empty(config, mtp)
        if gguf is None:
            return _load_native(model, model_id, torch.device(device), dtype)
        file = GGUFFile(find_gguf(gguf))
        sources = model.gguf_sources(file)
        load_gguf_weights(
            model, file, sources, torch.device(device), dtype, quantized_linear
        )
        return model.eval()
    if gguf is not None:
        if mtp:
            raise ValueError("loading an MTP head from GGUF needs a native model")
        file = GGUFFile(find_gguf(gguf))
        hf_model = load_hf_gguf(
            config, file, torch.device(device), dtype, quantized_linear
        )
        return TransformersModel(hf_model)
    model_type = getattr(transformers, config.architectures[0])
    model = model_type.from_pretrained(model_id, dtype=dtype).to(device)
    return TransformersModel(model, load_mtp(model) if mtp else None)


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
