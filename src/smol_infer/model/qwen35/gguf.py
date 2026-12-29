"""Map Qwen3.5 parameters to llama.cpp's ``qwen35`` GGUF tensors."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from smol_infer.config.utils import get_int_config
from smol_infer.model.gguf import GGUFFile, GGUFSource


def _undo_shift(weight: Tensor) -> Tensor:
    """The converter stores norm scales as ``1 + weight``."""
    return weight - 1


def _undo_decay(decay: Tensor) -> Tensor:
    """The converter stores ``-exp(A_log)``."""
    return (-decay).log()


def _value_order(config: Any, width: int) -> Tensor:
    """Return the GGUF index of each of our value-head entries.

    We keep the value heads of one key head together. The converter interleaves
    them across key heads instead, so that ggml can broadcast the keys.
    """
    heads = torch.arange(get_int_config(config, "linear_num_value_heads"))
    heads = heads.view(-1, get_int_config(config, "linear_num_key_heads")).T.flatten()
    return (heads.unsqueeze(1) * width + torch.arange(width)).flatten()


def _delta_net_sources(
    config: Any, block: str, file: GGUFFile
) -> dict[str, GGUFSource]:
    key_heads = get_int_config(config, "linear_num_key_heads")
    keys = 2 * key_heads * get_int_config(config, "linear_key_head_dim")
    values = _value_order(config, get_int_config(config, "linear_value_head_dim"))
    heads = _value_order(config, 1)
    qkv = torch.cat((torch.arange(keys), keys + values))

    # Newer converters join projections that share an input along their rows.
    def joined(name: str, separate: str, rows: Tensor, start: int) -> GGUFSource:
        if f"{block}.{name}.weight" in file.tensors:
            return GGUFSource(f"{block}.{name}.weight", rows=start + rows)
        return GGUFSource(f"{block}.{separate}.weight", rows=rows)

    return {
        "in_proj_qkv.weight": joined("attn_qkv_gate", "attn_qkv", qkv, 0),
        "in_proj_z.weight": joined("attn_qkv_gate", "attn_gate", values, len(qkv)),
        "in_proj_b.weight": joined("ssm_beta_alpha", "ssm_beta", heads, 0),
        "in_proj_a.weight": joined("ssm_beta_alpha", "ssm_alpha", heads, len(heads)),
        "conv1d.weight": GGUFSource(
            f"{block}.ssm_conv1d.weight", rows=qkv, transform=lambda x: x.unsqueeze(1)
        ),
        "dt_bias": GGUFSource(f"{block}.ssm_dt.bias", rows=heads),
        "A_log": GGUFSource(f"{block}.ssm_a", rows=heads, transform=_undo_decay),
        "norm.weight": GGUFSource(f"{block}.ssm_norm.weight"),
        "out_proj.weight": GGUFSource(f"{block}.ssm_out.weight", columns=values),
    }


def _attention_sources(block: str) -> dict[str, GGUFSource]:
    return {
        "q_proj.weight": GGUFSource(f"{block}.attn_q.weight"),
        "k_proj.weight": GGUFSource(f"{block}.attn_k.weight"),
        "v_proj.weight": GGUFSource(f"{block}.attn_v.weight"),
        "o_proj.weight": GGUFSource(f"{block}.attn_output.weight"),
        "q_norm.weight": GGUFSource(
            f"{block}.attn_q_norm.weight", transform=_undo_shift
        ),
        "k_norm.weight": GGUFSource(
            f"{block}.attn_k_norm.weight", transform=_undo_shift
        ),
    }


def _layer_sources(
    block: str, mixer_name: str, mixer: dict[str, GGUFSource]
) -> dict[str, GGUFSource]:
    return {f"{mixer_name}.{name}": source for name, source in mixer.items()} | {
        "input_layernorm.weight": GGUFSource(
            f"{block}.attn_norm.weight", transform=_undo_shift
        ),
        "post_attention_layernorm.weight": GGUFSource(
            f"{block}.post_attention_norm.weight", transform=_undo_shift
        ),
        "mlp.gate_proj.weight": GGUFSource(f"{block}.ffn_gate.weight"),
        "mlp.up_proj.weight": GGUFSource(f"{block}.ffn_up.weight"),
        "mlp.down_proj.weight": GGUFSource(f"{block}.ffn_down.weight"),
    }


def qwen35_mtp_gguf_sources(config: Any, root: str) -> dict[str, GGUFSource]:
    """Return the sources of the MTP head, stored as the block after the last.

    Many files leave it out.
    """
    block = f"blk.{len(config.layer_types)}"
    layer = _layer_sources(block, "self_attn", _attention_sources(block))
    sources = {f"{root}.layers.0.{name}": source for name, source in layer.items()}
    sources[f"{root}.fc.weight"] = GGUFSource(f"{block}.nextn.eh_proj.weight")
    for ours, theirs in (
        ("pre_fc_norm_embedding", "enorm"),
        ("pre_fc_norm_hidden", "hnorm"),
        ("norm", "shared_head_norm"),
    ):
        sources[f"{root}.{ours}.weight"] = GGUFSource(
            f"{block}.nextn.{theirs}.weight", transform=_undo_shift
        )
    return sources


def qwen35_gguf_sources(
    config: Any, file: GGUFFile, root: str
) -> dict[str, GGUFSource]:
    """Return the source of every parameter, whose names we share with HF.

    ``config`` is the text config, and ``root`` the path of the decoder.

    Raises:
        ValueError: If the file holds another architecture.
    """
    file.check_architecture("qwen35")
    sources = {
        f"{root}.embed_tokens.weight": GGUFSource("token_embd.weight"),
        f"{root}.norm.weight": GGUFSource("output_norm.weight", transform=_undo_shift),
        "lm_head.weight": GGUFSource("output.weight"),
    }
    for index, layer_type in enumerate(config.layer_types):
        block = f"blk.{index}"
        if layer_type == "linear_attention":
            mixer_name, mixer = "linear_attn", _delta_net_sources(config, block, file)
        else:
            mixer_name, mixer = "self_attn", _attention_sources(block)
        parts = _layer_sources(block, mixer_name, mixer)
        sources |= {f"{root}.layers.{index}.{x}": y for x, y in parts.items()}
    return sources
