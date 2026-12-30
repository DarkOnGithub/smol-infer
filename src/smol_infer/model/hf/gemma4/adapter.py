"""Gemma 4 text models: windows, shared keys and values, and expert layers."""

from __future__ import annotations

from functools import partial
from types import MethodType

import torch
from torch import Tensor
from transformers import PreTrainedModel
from transformers.cache_utils import DynamicLayer
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextAttention,
    Gemma4TextExperts,
)

from smol_infer.kernels import use_kernel
from smol_infer.model.hf.adapter.attention import PagedLayer
from smol_infer.model.hf.adapter.families import AdaptedDecoder


def adapt(decoder: PreTrainedModel) -> AdaptedDecoder:
    """Prepare a ``Gemma4TextModel``.

    The last layers of E2B and E4B compute no keys or values. They read the cache of
    the last layer of their type that does, so they need no storage of their own.

    The rest of the decoder treats each token by itself, given its position. That
    includes the per-layer embeddings, and the slicing before the sharing layers,
    which keeps every token unless ``logits_to_keep`` says otherwise.
    """
    if decoder.config.use_bidirectional_attention == "all":
        raise ValueError("Gemma 4 with bidirectional attention cannot generate")
    # Each group starts with the module that writes the cache they all read.
    groups: list[list[Gemma4TextAttention]] = []
    latest: dict[str, list[Gemma4TextAttention]] = {}
    for block in decoder.layers:
        attention = block.self_attn
        if attention.is_kv_shared_layer:
            latest[attention.layer_type].append(attention)
        else:
            latest[attention.layer_type] = [attention]
            groups.append(latest[attention.layer_type])
            # Norms without a scale do not know their size.
            replace_norm(attention.v_norm, torch.ones_like(attention.q_norm.weight))
        if block.enable_moe_block:
            replace_norm(block.router.norm, torch.ones_like(block.router.scale))
            use_expert_kernel(block.experts)
    for module in decoder.modules():
        if isinstance(module, Gemma4RMSNorm) and module.with_scale:
            replace_norm(module, module.weight)

    layers = [
        PagedLayer(_shape_probe(group[0]), group, group[0].sliding_window)
        for group in groups
    ]
    return AdaptedDecoder(cache_layers=[*layers], engine_layers=[*layers])


def _shape_probe(attention: Gemma4TextAttention) -> DynamicLayer:
    """Return a cache layer with the shapes of ``attention``, but no tokens."""
    # Head sizes and counts differ between full and sliding attention.
    kv_heads = attention.config.num_attention_heads // attention.num_key_value_groups
    probe = DynamicLayer()
    probe.keys = probe.values = torch.empty(
        (1, kv_heads, 0, attention.head_dim),
        dtype=attention.q_norm.weight.dtype,
        device="meta",
    )
    return probe


def replace_norm(module: Gemma4RMSNorm, weight: Tensor) -> None:
    module.forward = partial(_rms_norm, weight, module.variance_epsilon)


def _rms_norm(weight: Tensor, eps: float, hidden_states: Tensor) -> Tensor:
    kernel = use_kernel(
        "rms_norm", hidden_states.device.type, dtype=hidden_states.dtype
    )
    return kernel(hidden_states, weight, eps)


def use_expert_kernel(experts: Gemma4TextExperts) -> None:
    """Run ``experts`` through our kernel, which also accepts quantized weights."""
    experts.forward = MethodType(_run_experts, experts)


def _run_experts(
    module: Gemma4TextExperts,
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
) -> Tensor:
    kernel = use_kernel(
        "moe_experts", hidden_states.device.type, dtype=hidden_states.dtype
    )
    return kernel(
        hidden_states,
        top_k_index,
        top_k_weights,
        module.gate_up_proj,
        module.down_proj,
        lambda gate, up: module.act_fn(gate) * up,
    )
