"""Load published Inkling 2 Loop checkpoints without unpacking their experts."""

from __future__ import annotations

import json
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor
from transformers import Inkling2LoopForCausalLM, PreTrainedConfig, PreTrainedModel
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import convert_and_load_state_dict_in_model
from transformers.modeling_utils import LoadStateDictConfig

from smol_infer.model.hf.adapter.inkling2_dspark import Inkling2DraftHead
from smol_infer.model.hf.adapter.inkling2_loop import install_experts

_VISION_PREFIX = "model.visual."
_INDEX = "model.safetensors.index.json"
_HEAD_FILE = "mtp.safetensors"


def load_inkling2(
    model_id: str, config: PreTrainedConfig, device: torch.device, dtype: torch.dtype
) -> PreTrainedModel:
    """Build the text model of ``config`` from a checkpoint in the published layout.

    ``model_id`` is a hub ID or local path. Quantized experts stay packed, and dense
    ones become ordinary parameters. Everything else is converted to ``dtype``,
    except for the modules that Transformers keeps in float32. Its loader would
    unpack all experts, to more than twice the size of the checkpoint.

    Raises:
        ValueError: If text tensors are missing, left over, or of the wrong shape.
    """
    # The adapter changes the config of the model it takes over.
    config = deepcopy(config.get_text_config())
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM._from_config(config, dtype=dtype)
    with ExitStack() as files:
        tensors: dict[str, Any] = {}
        for path in _find_shards(model_id):
            file = files.enter_context(safe_open(str(path), framework="pt"))
            names = file.keys()
            # Slices read nothing until they are indexed.
            tensors.update({name: file.get_slice(name) for name in names})
        for name in [name for name in tensors if name.startswith(_VISION_PREFIX)]:
            del tensors[name]
        for index in range(config.num_hidden_layers):
            _load_quantized_experts(model, index, tensors, device)
        _load_others(model, tensors, device, dtype)
    return model.eval()


def load_inkling2_head(model_id: str, model: PreTrainedModel) -> Inkling2DraftHead:
    """Load the drafting head in the checkpoint of ``model``.

    Raises:
        ValueError: If the checkpoint has none.
    """
    # Transformers' config classes do not know this entry.
    published, _ = PreTrainedConfig.get_config_dict(model_id)
    if not published.get("mtp_config"):
        raise ValueError(f"{model_id} has no drafting head")
    embeddings = model.get_input_embeddings().weight
    with torch.device("meta"):
        head = Inkling2DraftHead(published["mtp_config"], len(embeddings))
    path = Path(model_id) / _HEAD_FILE
    if not Path(model_id).is_dir():
        path = Path(hf_hub_download(model_id, _HEAD_FILE))
    weights = load_file(path, device=str(embeddings.device))
    # Raises for missing, unknown, and wrongly shaped tensors.
    head.load_state_dict(
        {name: tensor.to(embeddings.dtype) for name, tensor in weights.items()},
        assign=True,
    )
    return head.eval()


def _find_shards(model_id: str) -> list[Path]:
    """Return the model's files, but not those of its MTP head."""
    folder = Path(model_id)
    if not folder.is_dir():
        patterns = ["model*.safetensors", _INDEX]
        folder = Path(snapshot_download(model_id, allow_patterns=patterns))
    index = folder / _INDEX
    if not index.exists():
        return [folder / "model.safetensors"]
    names = json.loads(index.read_text())["weight_map"].values()
    return [folder / name for name in sorted(set(names))]


def _load_quantized_experts(
    model: PreTrainedModel, index: int, tensors: dict[str, Any], device: torch.device
) -> None:
    """Move a layer's experts out of ``tensors`` if they are quantized."""
    prefix = f"model.llm.layers.{index}."
    if f"{prefix}mlp.experts.w13_weight_scale" not in tensors:
        return

    def read(name: str) -> Tensor | None:
        tensor = tensors.pop(prefix + name, None)
        return None if tensor is None else tensor[...].to(device)

    install_experts(model.get_decoder(), index, read)


def _load_others(
    model: PreTrainedModel,
    tensors: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Let Transformers rename, convert, and place all remaining tensors."""
    info, _ = convert_and_load_state_dict_in_model(
        model,
        tensors,
        LoadStateDictConfig(
            device_map={"": device},
            dtype=dtype,
            dtype_plan=model._get_dtype_plan(dtype),
            weight_mapping=get_model_conversion_mapping(model),
        ),
    )
    # It only collects problems. ``from_pretrained`` would log them and fill gaps
    # with random weights.
    problems = {
        "missing": info.missing_keys,
        "unexpected": info.unexpected_keys,
        "mismatched": info.mismatched_keys,
        "failed": info.conversion_errors,
        # Checkpoints do not store these, and the meta device left them empty.
        "uninitialized": [name for name, x in model.named_buffers() if x.is_meta],
    }
    found = [
        f"{kind}: {', '.join(sorted(map(str, names)))}"
        for kind, names in problems.items()
        if names
    ]
    if found:
        raise ValueError(f"Cannot load the checkpoint. {'; '.join(found)}")
