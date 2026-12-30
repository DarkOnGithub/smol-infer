"""Write small random checkpoints with the structure of models too large to run.

``python -m tools.reduced gemma4-moe /tmp/gemma4-moe`` takes the real config from the
hub, shrinks its sizes, and saves random weights in the published format, which
other engines can load as well. No weights are downloaded.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import transformers
from huggingface_hub import (
    get_safetensors_metadata,
    hf_hub_download,
    snapshot_download,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig

from tools.inkling2 import quantize_experts, write_draft_head

VOCAB = 1024


@dataclass(frozen=True)
class Reduction:
    """A published model and the values to replace in its ``config.json``.

    Edits the published file rather than a parsed config, which has already derived
    other values from the original sizes.
    """

    model_id: str
    layer_types: list[str]
    text: dict[str, Any]
    vision: dict[str, Any] = field(default_factory=dict)
    # Of a drafting head in the same checkpoint. Heads without this are left out.
    mtp: dict[str, Any] = field(default_factory=dict)


_SLIDING, _FULL = "sliding_attention", "full_attention"
_GEMMA = {
    "vocab_size": VOCAB,
    "vocab_size_per_layer_input": VOCAB,
    "hidden_size": 256,
    "intermediate_size": 512,
    "sliding_window": 32,
}
REDUCTIONS = {
    "gemma4-e2b": Reduction(
        "google/gemma-4-E2B-it",
        # The last two layers share the keys and values of the two before.
        [_SLIDING, _FULL] * 3,
        {**_GEMMA, "hidden_size_per_layer_input": 32, "num_kv_shared_layers": 2},
    ),
    "gemma4-moe": Reduction(
        "google/gemma-4-26B-A4B-it",
        [_SLIDING, _SLIDING, _FULL, _SLIDING, _FULL],
        {
            **_GEMMA,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "moe_intermediate_size": 64,
            "num_experts": 16,
            "top_k_experts": 4,
        },
    ),
    "gemma4-dense": Reduction(
        "google/gemma-4-31B-it",
        [_SLIDING, _SLIDING, _FULL, _SLIDING, _FULL],
        {
            **_GEMMA,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
        },
    ),
    "inkling2-mini": Reduction(
        "thinkingmachines/Inkling-2-Mini",
        # Two layers before the loop, four inside, and two after.
        ["hybrid_sliding", "hybrid"] * 4,
        {
            "local_layer_ids": [0, 2, 4, 6],
            "loop_config": {
                "core_start": 2,
                "core_end": 6,
                "num_passes": 3,
                "gate_rank": 16,
                "is_varloop": False,
            },
            "vocab_size": VOCAB,
            "unpadded_vocab_size": VOCAB - 24,
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "head_dim": 64,
            "swa_head_dim": 64,
            "sliding_window_size": 128,
            "rel_extent": 128,
            "n_layers_per_attn_res_block": 2,
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "intermediate_size": 128,
        },
        {"text_hidden_size": 256},
        {
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": 512,
            "sliding_window_size": 128,
            "markov_rank": 32,
            # One layer before the loop, one in each later pass, and the output.
            "target_layer_ids": [1, 7, 13, 16],
        },
    ),
    "qwen4-moe": Reduction(
        "Qwen/Qwen4-35B-A3B",
        ["linear_attention", "linear_attention", _FULL, "linear_attention", _FULL],
        {
            "vocab_size": VOCAB,
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "hc_lowrank": 32,
            "ple_embed_dim": 256,
            "ngram_vocab_size_base": 1000,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "bos_token_id": 1,
            "eos_token_id": 1,
            "mtp_num_hidden_layers": 0,
        },
    ),
}


def reduced_config(name: str) -> dict[str, Any]:
    """Return the published ``config.json`` of ``name`` with its sizes reduced."""
    reduction = REDUCTIONS[name]
    path = hf_hub_download(reduction.model_id, "config.json")
    config = json.loads(Path(path).read_text())
    config.pop("quantization_config", None)
    if reduction.mtp:
        config["mtp_config"] |= reduction.mtp
    else:
        config.pop("mtp_config", None)
    config["text_config"] |= {
        "num_hidden_layers": len(reduction.layer_types),
        "layer_types": reduction.layer_types,
        **reduction.text,
    }
    vision = config.setdefault("vision_config", {})
    vision |= reduction.vision
    # Unused, but part of the architectures that other engines load.
    for key in ("depth", "num_hidden_layers"):
        if key in vision:
            vision[key] = 1
    if "deepstack_visual_indexes" in vision:
        vision["deepstack_visual_indexes"] = []
    if config.get("audio_config"):
        config["audio_config"] = None
    return config


def _restore_layout(model_id: str, path: Path) -> None:
    """Store tensors in the layout and dtypes of the published checkpoint.

    Transformers saves the modules that it runs in float32 as such, which vLLM
    rejects. It also splits experts that Qwen 4 publishes as stacks.
    """

    def without_index(name: str) -> str:
        return re.sub(r"\.\d+\.", ".N.", name)

    published = {
        without_index(name): tensor.dtype
        for file in get_safetensors_metadata(model_id).files_metadata.values()
        for name, tensor in file.tensors.items()
    }
    # Reduced checkpoints are a single file.
    file = path / "model.safetensors"
    tensors = load_file(file)
    if any(name.endswith(".mlp.experts.gate_up_proj") for name in published):
        _stack_experts(tensors)
    for name, tensor in tensors.items():
        is_half = published.get(without_index(name)) == "BF16"
        if is_half and tensor.dtype == torch.float32:
            tensors[name] = tensor.bfloat16()
    save_file(tensors, file, metadata={"format": "pt"})


def _stack_experts(tensors: dict[str, torch.Tensor]) -> None:
    suffix = ".0.gate_proj.weight"
    paths = [
        name.removesuffix(suffix)
        for name in tensors
        if name.endswith(f".mlp.experts{suffix}")
    ]
    for path in paths:
        count = sum(
            name.startswith(f"{path}.") and name.endswith(".gate_proj.weight")
            for name in tensors
        )
        gate, up, down = (
            torch.stack(
                [
                    tensors.pop(f"{path}.{index}.{projection}_proj.weight")
                    for index in range(count)
                ]
            )
            for projection in ("gate", "up", "down")
        )
        tensors[f"{path}.gate_up_proj"] = torch.cat((gate, up), dim=1)
        tensors[f"{path}.down_proj"] = down


def write_checkpoint(
    name: str, path: Path, dtype: torch.dtype, dense_experts: bool = False
) -> None:
    published = reduced_config(name)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(published, indent=2))
    config = AutoConfig.from_pretrained(path)
    torch.manual_seed(0)
    model_type = getattr(transformers, config.architectures[0])
    model = model_type._from_config(config, dtype=dtype).eval()
    for parameter in model.parameters():
        # Zeros and ones would hide whether an engine uses a weight at all.
        if parameter.numel() > 1 and (parameter == parameter.flatten()[0]).all():
            parameter.data += 0.2 * torch.randn_like(parameter)
    count = sum(parameter.numel() for parameter in model.parameters())
    model.save_pretrained(path)
    if dtype == torch.bfloat16:
        _restore_layout(REDUCTIONS[name].model_id, path)
    if name == "inkling2-mini":
        vocab_size = published["text_config"]["vocab_size"]
        write_draft_head(path, published["mtp_config"], vocab_size, dtype)
        if not dense_experts:
            quantize_experts(path)
            published["quantization_config"] = {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
            }
        # Tells engines that the file of the drafting head is not the model's.
        file = "model.safetensors"
        with safe_open(path / file, framework="pt") as checkpoint:
            weight_map = dict.fromkeys(checkpoint.keys(), file)
        index = {"metadata": {}, "weight_map": weight_map}
        (path / f"{file}.index.json").write_text(json.dumps(index))
    # Engines read these to set up multimodal models, even for text requests.
    patterns = ["*processor*.json", "tokenizer*", "special_tokens*", "*.jinja"]
    files = snapshot_download(REDUCTIONS[name].model_id, allow_patterns=patterns)
    # The folder can also hold files of the full model, such as its config and index.
    for file in {match for pattern in patterns for match in Path(files).glob(pattern)}:
        if file.is_file():
            shutil.copyfile(file, path / file.name)
    # Saving wrote the parsed config, which only Transformers reads.
    (path / "config.json").write_text(json.dumps(published, indent=2))
    print(f"{name}: {count / 1e6:.1f}M parameters in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=REDUCTIONS)
    parser.add_argument("path", type=Path)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--dense-experts",
        action="store_true",
        help="keep Inkling's experts in --dtype, which vLLM cannot load",
    )
    args = parser.parse_args()
    write_checkpoint(
        args.name, args.path, getattr(torch, args.dtype), args.dense_experts
    )


if __name__ == "__main__":
    main()
