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
from smol_infer.model.registry import is_registered, resolve_model

type Implementation = Literal["auto", "native", "transformers"]


def load_model(
    model_id: str,
    device: str | torch.device,
    dtype: torch.dtype,
    implementation: Implementation = "auto",
    gguf: str | Path | None = None,
    quantized_linear: str | None = None,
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
    """
    config = AutoConfig.from_pretrained(model_id)
    native = implementation == "native" or (
        implementation == "auto" and is_registered(config)
    )
    if gguf is not None:
        file = GGUFFile(find_gguf(gguf))
        load = _load_gguf if native else _load_transformers_gguf
        return load(file, config, torch.device(device), dtype, quantized_linear)
    if native:
        return _load_native(model_id, config, torch.device(device), dtype)
    model_type = getattr(transformers, config.architectures[0])
    model = model_type.from_pretrained(model_id, dtype=dtype).to(device)
    return TransformersModel(model)


def _build_empty(config: PreTrainedConfig) -> BaseModel:
    info = resolve_model(config)
    with torch.device("meta"):
        return info.model_type(config=EngineConfig(config), prefix="")


def _load_gguf(
    file: GGUFFile,
    config: PreTrainedConfig,
    device: torch.device,
    dtype: torch.dtype,
    quantized_linear: str | None,
) -> BaseModel:
    model = _build_empty(config)
    sources = model.gguf_sources(file)
    load_gguf_weights(model, file, sources, device, dtype, quantized_linear)
    return model.eval()


def _load_transformers_gguf(
    file: GGUFFile,
    config: PreTrainedConfig,
    device: torch.device,
    dtype: torch.dtype,
    quantized_linear: str | None,
) -> BaseModel:
    model = load_hf_gguf(config, file, device, dtype, quantized_linear)
    return TransformersModel(model)


def _load_native(
    model_id: str, config: PreTrainedConfig, device: torch.device, dtype: torch.dtype
) -> BaseModel:
    model = _build_empty(config)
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
