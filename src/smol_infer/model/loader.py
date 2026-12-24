from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import transformers
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import Tensor
from transformers import AutoConfig

from smol_infer.config.engine_config import EngineConfig
from smol_infer.model.base_model import BaseModel
from smol_infer.model.hf import TransformersModel
from smol_infer.model.registry import is_registered, resolve_model

type Implementation = Literal["auto", "native", "transformers"]


def load_model(
    model_id: str,
    device: str | torch.device,
    dtype: torch.dtype,
    implementation: Implementation = "auto",
) -> BaseModel:
    """Load a Hugging Face checkpoint, from the hub or a local path.

    ``auto`` prefers our implementation of the architecture and otherwise runs
    the Hugging Face one through :class:`TransformersModel`.
    """
    config = AutoConfig.from_pretrained(model_id)
    if implementation == "native" or (
        implementation == "auto" and is_registered(config)
    ):
        return _load_native(model_id, config, torch.device(device), dtype)
    model_type = getattr(transformers, config.architectures[0])
    model = model_type.from_pretrained(model_id, dtype=dtype).to(device)
    return TransformersModel(model)


def _load_native(
    model_id: str, config: object, device: torch.device, dtype: torch.dtype
) -> BaseModel:
    info = resolve_model(config)
    with torch.device("meta"):
        model = info.model_type(config=EngineConfig(config), prefix="")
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
