"""Write Inkling 2's quantized experts and drafting head for reduced checkpoints."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Collection
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from smol_infer.model.hf.inkling2.dspark import Inkling2DraftHead

# As published, where every expert has the same.
_DENOMINATOR = 2688.0
# Halfway between the values of E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, and 6.
_E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_EXPERTS = re.compile(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.w(13|2)_weight")
_FLOAT32 = re.compile(r"\.attn_res\.|\.middle_cycle_|\.mlp\.gate\.bias$")
_HEAD = "model.llm.unembed.weight"


def quantize_nvfp4(weight: Tensor) -> dict[str, Tensor]:
    """Round ``[experts, rows, columns]`` weights, by the suffix of each tensor's name.

    See ``pack_experts`` in our adapter for the format.
    """
    blocks = weight.float().unflatten(-1, (-1, 16))
    amax = weight.float().abs().amax((1, 2))
    factor = (amax / _DENOMINATOR)[:, None, None]
    # The largest code is 6, and the largest scale thus 448, E4M3's maximum. Its
    # smallest positive value avoids dividing by zero.
    scale = blocks.abs().amax(-1) / 6 / factor
    scale = scale.clamp(2**-9, 448).to(torch.float8_e4m3fn)
    values = (blocks / (scale.float() * factor)[..., None]).flatten(-2)
    boundaries = torch.tensor(_E2M1_BOUNDARIES)
    codes = torch.bucketize(values.abs(), boundaries).to(torch.uint8)
    codes |= (values < 0).to(torch.uint8) << 3
    return {
        "": codes[..., ::2] | (codes[..., 1::2] << 4),
        "_scale": scale,
        "_amax": amax,
        "_outer_scale_denominator": torch.tensor([_DENOMINATOR]),
    }


def quantize_mxfp8(weight: Tensor) -> dict[str, Tensor]:
    """Round to E4M3 with a power of two per 32 columns, as :func:`quantize_nvfp4`."""
    blocks = weight.float().unflatten(-1, (-1, 32))
    amax = blocks.abs().amax(-1).clamp_min(1e-30)
    exponent = (amax / 448).log2().ceil()
    values = (blocks / exponent.exp2()[..., None]).clamp(-448, 448)
    return {
        "": values.flatten(-2).to(torch.float8_e4m3fn),
        "_scale": (exponent + 127).to(torch.uint8),
    }


def _parameter_group(compute: str, output: str, names: list[str]) -> dict[str, Any]:
    return {
        "compute_dtype": compute,
        "output_dtype": output,
        "required_activation_quantization": None,
        "tensors": sorted(names),
        "weight_block_shape": [],
        "weight_transform": "cast",
    }


def _quantization_config(
    names: Collection[str], formats: dict[str, str], head_names: Collection[str]
) -> dict[str, Any]:
    """Return ``hf_quant_config.json``, which tells vLLM each tensor's format."""
    others = [name for name in names if not _EXPERTS.match(name) and name != _HEAD]
    float32 = [name for name in others if _FLOAT32.search(name)]
    bfloat16 = [name for name in others if not _FLOAT32.search(name)]
    nvfp4, mxfp8 = (
        [name for name, kind in formats.items() if kind == wanted]
        for wanted in ("nvfp4", "mxfp8")
    )
    groups = [
        _parameter_group("float32", "float32", float32),
        _parameter_group("bfloat16", "bfloat16", bfloat16),
        _parameter_group("nvfp4", "uint8", nvfp4)
        | {
            "required_activation_quantization": {
                "amax_type": "per_token",
                "block_size": 16,
                "format": "nvfp4_e2m1",
                "rounding": "nearest",
                "scale_dtype": "float8_e4m3fn",
                "scale_selection_rule": "fouroversix_mae",
            },
            "weight_block_shape": [1, 16],
            "weight_scale_format": "amax_denominator",
            "weight_transform": "nvfp4_nearest",
        },
        _parameter_group("mxfp8", "float8_e4m3fn", mxfp8)
        | {
            "required_activation_quantization": {
                "block_size": 32,
                "format": "mxfp8_e4m3",
                "rounding": "nearest",
                "scale_dtype": "ue8m0",
            },
            "weight_block_shape": [32, 32],
            "weight_transform": "mxfp8_nearest",
        },
        _parameter_group("bfloat16", "bfloat16", [_HEAD])
        | {"fwd_output_dtype": "float32"},
    ]
    head_groups = [_parameter_group("bfloat16", "bfloat16", list(head_names))]
    return {
        "quant_method": "inkling2",
        "model": {"parameter_groups": groups},
        "mtp": {"parameter_groups": head_groups},
    }


def quantize_experts(path: Path, num_mxfp8_layers: int = 2) -> None:
    """Replace the dense experts in ``path``, and write ``hf_quant_config.json``.

    The last layers get MXFP8 and all others NVFP4, like the published checkpoint.
    """
    file = path / "model.safetensors"
    tensors = load_file(file)
    matches = {name: _EXPERTS.fullmatch(name) for name in tensors}
    layers = {name: int(match[1]) for name, match in matches.items() if match}
    first_mxfp8 = max(layers.values()) + 1 - num_mxfp8_layers
    formats: dict[str, str] = {}
    for name, layer in layers.items():
        formats[name] = "mxfp8" if layer >= first_mxfp8 else "nvfp4"
        quantize = quantize_mxfp8 if formats[name] == "mxfp8" else quantize_nvfp4
        parts = quantize(tensors.pop(name))
        tensors.update({name + suffix: part for suffix, part in parts.items()})
    # The remaining tensors can still map the old file, so do not overwrite it.
    new_file = file.with_suffix(".new")
    save_file(tensors, new_file, metadata={"format": "pt"})
    os.replace(new_file, file)

    head_names = load_file(path / "mtp.safetensors").keys()
    config = _quantization_config(tensors.keys(), formats, head_names)
    (path / "hf_quant_config.json").write_text(json.dumps(config, indent=2))


def write_draft_head(
    path: Path, config: dict[str, Any], vocab_size: int, dtype: torch.dtype
) -> None:
    """Write a random ``mtp.safetensors`` for this ``mtp_config``."""
    head = Inkling2DraftHead(config, vocab_size)
    with torch.no_grad():
        for parameter in head.parameters():
            # Norms start as ones, and the weights of mixes and masks as zeros.
            if parameter.ndim == 1 or parameter is head.fuse_weight:
                parameter.add_(torch.randn_like(parameter) / 5)
    save_file(
        {name: x.to(dtype) for name, x in head.state_dict().items()},
        path / "mtp.safetensors",
        metadata={"format": "pt"},
    )
