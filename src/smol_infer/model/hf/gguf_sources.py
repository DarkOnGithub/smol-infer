"""Derive tensor maps for Hugging Face models from Transformers' own GGUF support.

Transformers knows how to undo llama.cpp's converter for each architecture, but
its loaders do not produce our packed format. We only reuse the translation.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from copy import deepcopy
from functools import partial
from typing import Any

import numpy as np
import torch
from gguf import MODEL_ARCH_NAMES, get_tensor_name_map
from torch import Tensor
from transformers import PreTrainedModel
from transformers.core_model_loading import (
    ConversionOps,
    WeightConverter,
    WeightRenaming,
    rename_source_key,
)
from transformers.integrations.gguf import GGUF_ARCHS, get_gguf_conversion_mapping
from transformers.modeling_gguf_pytorch_utils import (
    GGUF_SUPPORTED_ARCHITECTURES,
    TENSOR_PROCESSORS,
    TensorProcessor,
)

from smol_infer.model.gguf import GGUFFile, GGUFSource
from smol_infer.model.gguf.blocks import DENSE_TYPES

type Conversion = Callable[[Tensor], Tensor]


def _normalize(name: str) -> str:
    """Unify the spelling of names such as ``qwen3_5_text`` and ``qwen35``."""
    return re.sub(r"[-_.]", "", name.removesuffix("_text"))


def _supported_architectures() -> dict[str, str]:
    """Map normalized model types to llama.cpp's names of their architectures."""
    supported = {_normalize(x) for x in (*GGUF_SUPPORTED_ARCHITECTURES, *GGUF_ARCHS)}
    names = {_normalize(x): x for x in (*MODEL_ARCH_NAMES.values(), *GGUF_ARCHS)}
    architectures = {x: name for x, name in names.items() if x in supported}
    # llama.cpp has no separate architecture for Mistral.
    return architectures | {"mistral": "llama"}


_ARCHITECTURES = _supported_architectures()

# Tensors that the ``gguf`` package has no name for, by architecture.
_EXTRA_NAMES = {
    "gemma4": {
        r"model\.layers\.(\d+)\.router\.scale": r"blk.\1.ffn_gate_inp.scale",
        r"model\.layers\.(\d+)\.router\.per_expert_scale": (
            r"blk.\1.ffn_down_exps.scale"
        ),
    }
}


def gguf_architecture(model_type: str) -> str:
    """Return llama.cpp's name for the architecture of an HF text model.

    Raises:
        ValueError: If Transformers cannot translate it.
    """
    architecture = _ARCHITECTURES.get(_normalize(model_type))
    if architecture is None:
        supported = ", ".join(sorted(_ARCHITECTURES))
        raise ValueError(
            f"Cannot load {model_type!r} models from GGUF; "
            f"supported model types: {supported}"
        )
    return architecture


def _find_order(
    convert: Conversion, shape: tuple[int, ...], axis: int
) -> Tensor | None:
    """Return the order that ``convert`` gives to an axis, or None if unchanged.

    Converts a matrix whose entries are their own index along ``axis``.
    """
    index = torch.arange(shape[axis], dtype=torch.float32)
    result = convert((index.unsqueeze(1) if axis == 0 else index).expand(shape))
    if result.shape == shape:
        order = result.select(1 - axis, 0)
        # Quantized codes can move but not change, so reject all but permutations.
        if (result == order.unsqueeze(1 - axis)).all() and order.sort()[0].equal(index):
            return None if order.equal(index) else order.long()
    raise ValueError("not a reordering of rows and columns")


def _converted_source(file: GGUFFile, name: str, convert: Conversion) -> GGUFSource:
    """Express ``convert`` in a form that quantized matrices support too."""
    tensor = file.tensors[name]
    if tensor.type_id in DENSE_TYPES:
        return GGUFSource(name, transform=convert)
    try:
        rows, columns = (_find_order(convert, tensor.shape, axis) for axis in (0, 1))
    except ValueError as error:
        raise ValueError(f"Cannot convert quantized {name}: {error}") from error
    return GGUFSource(name, rows=rows, columns=columns)


def _apply_operations(operations: list[ConversionOps], value: Tensor) -> Tensor:
    for operation in operations:
        result: dict[str, Any] = operation.convert(
            {"value": value}, source_patterns=["value"], target_patterns=["value"]
        )
        value = result["value"]
    return value


def _mapping_sources(
    model: PreTrainedModel, file: GGUFFile, architecture: str
) -> dict[str, GGUFSource]:
    """Translate the weight conversions that newer architectures declare."""
    # Matching modifies the entries, some of which Transformers shares.
    mapping = deepcopy(get_gguf_conversion_mapping(architecture, model.config))
    renamings = [x for x in mapping if isinstance(x, WeightRenaming)]
    converters = [x for x in mapping if isinstance(x, WeightConverter)]
    by_pattern = {pattern: x for x in converters for pattern in x.source_patterns}
    sources = {}
    for name in file.tensors:
        parameter, pattern = rename_source_key(name, renamings, converters)
        if pattern is None:
            sources[parameter] = GGUFSource(name)
            continue
        converter = by_pattern[pattern]
        # A source is one tensor. Loading reports parameters that merge several.
        if len(converter.source_patterns) == 1:
            convert = partial(_apply_operations, converter.operations)
            sources[parameter] = _converted_source(file, name, convert)
    return sources


def _extra_name(architecture: str, parameter: str) -> str | None:
    for pattern, replacement in _EXTRA_NAMES.get(architecture, {}).items():
        if match := re.fullmatch(pattern, parameter):
            return match.expand(replacement)
    return None


def _process(processor: TensorProcessor, name: str, weights: Any) -> Any:
    # GPT-2's processor also stores its output head in ``parsed_parameters``.
    return processor.process(
        weights=weights, name=name, parsed_parameters={"tensors": {}}
    ).weights


def _apply_processor(processor: TensorProcessor, name: str, value: Tensor) -> Tensor:
    result = _process(processor, name, value.float().cpu().numpy())
    return torch.from_numpy(result).to(value.device)


def _processor_sources(
    model: PreTrainedModel, file: GGUFFile, architecture: str
) -> dict[str, GGUFSource]:
    """Translate the tensor processors that other architectures use."""
    config = model.config
    key = next(x for x, name in MODEL_ARCH_NAMES.items() if name == architecture)
    names = get_tensor_name_map(key, config.num_hidden_layers)
    processor_type = TENSOR_PROCESSORS.get(architecture, TensorProcessor)
    processor = processor_type(config=config.to_dict())
    sources = {}
    # Includes the head of tied models, which some files store separately.
    for parameter in model.state_dict():
        name = names.get_name(parameter, try_suffixes=(".weight", ".bias"))
        if name is None:
            name = _extra_name(architecture, parameter)
        if name is None:
            continue
        if name not in file.tensors and f"{name}.weight" in file.tensors:
            # Files add this to parameters that are not called weights.
            name = f"{name}.weight"
        sources[parameter] = GGUFSource(name)
        if name in file.tensors:
            # Processors return the tensors that they do not convert as they are.
            probe = np.broadcast_to(np.int8(0), file.tensors[name].shape)
            if _process(processor, name, probe) is not probe:
                convert = partial(_apply_processor, processor, name)
                sources[parameter] = _converted_source(file, name, convert)
    return sources


def hf_gguf_sources(
    model: PreTrainedModel, file: GGUFFile, architecture: str
) -> dict[str, GGUFSource]:
    """Return the GGUF source of each parameter that Transformers can translate.

    ``architecture`` comes from :func:`gguf_architecture`. The result can name
    tensors that the file lacks, and parameters that the model lacks.

    Raises:
        ValueError: If a quantized matrix needs more than a new order.
    """
    if architecture in GGUF_ARCHS:
        return _mapping_sources(model, file, architecture)
    return _processor_sources(model, file, architecture)
