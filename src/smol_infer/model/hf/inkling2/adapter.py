"""Inkling 2 Loop text models: looped layers, short convolutions, biased attention."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from types import MethodType
from typing import Any

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel
from transformers.cache_utils import Cache, DynamicLayer
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopExperts,
    Inkling2LoopFullAttention,
    Inkling2LoopGatedOutputProjection,
    Inkling2LoopL2Clip,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopMessageGate,
    Inkling2LoopRMSNorm,
    Inkling2LoopScaledL2Clip,
    Inkling2LoopShortConvolution,
    Inkling2LoopSlidingAttention,
    Inkling2LoopSoftcappedSwiGLU,
)

# These register their kernels.
import smol_infer.kernels.convolution
import smol_infer.kernels.gating  # noqa: F401
from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.engine.cache.context import States
from smol_infer.kernels import use_kernel
from smol_infer.kernels.quantized import BlockFloatWeight, pack_block_float
from smol_infer.model.hf.adapter.attention import PagedLayer
from smol_infer.model.hf.adapter.families import AdaptedDecoder
from smol_infer.model.hf.adapter.layer import EngineLayer

type _Attention = Inkling2LoopFullAttention | Inkling2LoopSlidingAttention
type _Convolution = Inkling2LoopDynamicShortConvolution | Inkling2LoopShortConvolution


def adapt(decoder: PreTrainedModel) -> AdaptedDecoder:
    """Prepare an ``Inkling2LoopTextModel``.

    The looped layers run several times per forward. Each pass has its own keys,
    values, and convolution states, which HF looks for after those of the model's
    layers, in order. HF would copy the first pass's cache layers if they were
    missing, so all are created here.
    """
    config = decoder.config
    looped = range(config.loop_layer_index_start, config.loop_layer_index_end)
    indices = [
        *range(config.num_hidden_layers),
        *[index for _ in range(config.loop_num_passes - 1) for index in looped],
    ]
    passes = [_LayerPass(decoder.layers[index]) for index in indices]
    for module in decoder.modules():
        _replace_forward(module)
    return AdaptedDecoder(
        cache_layers=[*passes],
        engine_layers=[
            layer for each in passes for layer in (each, *each.convolutions)
        ],
    )


def _replace_forward(module: nn.Module) -> None:
    if isinstance(module, Inkling2LoopFullAttention | Inkling2LoopSlidingAttention):
        module.forward = MethodType(_attend, module)
        # The norm after the values has no scale, and does not know its size.
        values = module.v_proj
        ones = torch.ones(
            module.head_dim,
            dtype=values.linear.weight.dtype,
            device=values.linear.weight.device,
        )
        values.norm.forward = partial(_rms_norm, ones, values.norm.variance_epsilon)
    elif isinstance(module, Inkling2LoopShortConvolution):
        # Folding the residual and the output scale into the taps leaves a plain
        # convolution.
        taps = module.conv1d.weight.squeeze(1).to(torch.float32, copy=True)
        taps[:, -1] += 1
        taps /= math.sqrt(module.conv_kernel_size + 1)
        module.forward = partial(_convolve, module, taps)
    elif isinstance(module, Inkling2LoopDynamicShortConvolution):
        module.forward = MethodType(_convolve_dynamic, module)
    elif isinstance(module, Inkling2LoopBlockAttentionResidual):
        module.forward = MethodType(_mix_blocks, module)
    elif isinstance(module, Inkling2LoopMessageAttentionResidual):
        module.forward = MethodType(_read_messages, module)
    elif isinstance(module, Inkling2LoopRMSNorm):
        module.forward = partial(_rms_norm, module.weight, module.variance_epsilon)
    elif isinstance(module, Inkling2LoopExperts):
        module.forward = MethodType(_run_experts, module)
    elif isinstance(module, Inkling2LoopSoftcappedSwiGLU):
        module.forward = MethodType(_softcapped_swiglu, module)
    elif isinstance(module, Inkling2LoopGatedOutputProjection):
        module.forward = MethodType(_project_gated, module)
    elif isinstance(module, Inkling2LoopMessageGate):
        weight = module.down_proj.weight
        ones = weight.new_ones(weight.shape[1] // 2)
        module.forward = partial(_gate_message, module, ones)
    elif isinstance(module, Inkling2LoopL2Clip):
        module.forward = partial(_clip_norm, module.threshold)
    elif isinstance(module, Inkling2LoopScaledL2Clip):
        module.forward = MethodType(_clip_scaled, module)
    elif isinstance(module, Inkling2LoopLogScaledL2Clip):
        module.forward = MethodType(_clip_log_scaled, module)


class _ConvolutionLayer(EngineLayer):
    """The inputs a short convolution still needs from each request's past."""

    def __init__(self, module: _Convolution, channels: int, dtype: torch.dtype) -> None:
        # Inputs arrive in the model's dtype, so storing them in it is exact.
        shape = (module.conv_kernel_size - 1, channels)
        self.spec = CacheSpec(
            tensors=(TensorSpec("inputs", shape, dtype),),
            retention=CacheRetention.RECURRENT,
        )

    def run(self, convolve: Callable[..., Tensor], *inputs: Tensor) -> Tensor:
        """Call ``convolve`` with each request's past in front of its new inputs.

        ``inputs`` are packed. The first is the one to convolve, and becomes
        ``[rows, taps - 1 + time, channels]``. The others become ``[rows, time, ...]``.
        """

        def step(states: States, new: Tensor, *others: Tensor) -> tuple[Tensor, States]:
            history = torch.cat((states[0], new), dim=1)
            return convolve(history, *others), (history[:, new.shape[1] :],)

        def decode(
            states: States,
            read_slots: Tensor,
            write_slots: Tensor,
            lengths: Tensor,
            new: Tensor,
            *others: Tensor,
        ) -> Tensor:
            storage = states[0]
            history = torch.cat((storage.index_select(0, read_slots), new), dim=1)
            if new.shape[1] == 1:
                past = history[:, 1:]
            else:
                # The past after ``lengths`` new inputs starts at that index.
                steps = torch.arange(storage.shape[1], device=new.device)
                kept = (lengths[:, None] + steps)[..., None]
                past = history.take_along_dim(kept, dim=1)
            storage.index_copy_(0, write_slots, past)
            return convolve(history, *others)

        return self.context.run_recurrent(self, step, *inputs, decode=decode)


class _LayerPass(PagedLayer):
    """What one pass through a decoder layer keeps: keys, values, and four pasts."""

    def __init__(self, block: nn.Module) -> None:
        attention: _Attention = block.self_attn
        dtype = attention.k_proj.linear.weight.dtype
        heads, head_dim = attention.num_key_value_heads, attention.head_dim
        shapes = DynamicLayer()
        shapes.keys = shapes.values = torch.empty(
            (1, heads, 0, head_dim), dtype=dtype, device="meta"
        )
        super().__init__(shapes, (), attention.sliding_window)
        self.is_sliding = attention.is_sliding
        hidden_size = attention.config.hidden_size
        # In the order of the modules' ``conv_idx``.
        self.convolutions = [
            _ConvolutionLayer(module, channels, dtype)
            for module, channels in (
                (attention.k_proj.sconv, heads * head_dim),
                (attention.v_proj.sconv, heads * head_dim),
                (block.post_attention_convolution, hidden_size),
                (block.post_mlp_convolution, hidden_size),
            )
        ]

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        # HF computes all distances between queries and this many keys. That is
        # quadratic, wrong for packs, and unused, because the kernel finds them.
        return 0, 0


def _attend(
    module: _Attention,
    hidden_states: Tensor,
    key_hidden_states: Tensor | None = None,
    value_hidden_states: Tensor | None = None,
    *,
    cache: Cache,
    position_ids: Tensor,
    cache_offset: int = 0,
    **kwargs: Any,
) -> tuple[Tensor, None]:
    if key_hidden_states is None:
        key_hidden_states = hidden_states
    if value_hidden_states is None:
        value_hidden_states = hidden_states
    query = module.q_proj(hidden_states, position_ids)[0].transpose(0, 1)
    key = module.k_proj(key_hidden_states, cache=cache, cache_offset=cache_offset)
    value = module.v_proj(value_hidden_states, cache=cache, cache_offset=cache_offset)

    # Per token and head, a bias for each distance to a key.
    relative = module.relative_position_bias
    profile = relative.linear(hidden_states).unflatten(-1, (relative.num_heads, -1))
    bias = (relative.norm(profile, position_ids) @ relative.proj)[0]
    sink = module.sink_proj(hidden_states)[0]

    layer = cache.layers[module.layer_idx + cache_offset]
    layer.update(key, value)
    attended = layer.context.run_biased_attention(
        layer, query, bias, sink, module.scaling
    )
    return module.o_proj(attended.flatten(1).unsqueeze(0), hidden_states), None


def _convolution_layer(
    module: _Convolution, cache: Cache, cache_offset: int
) -> _ConvolutionLayer:
    return cache.layers[module.layer_idx + cache_offset].convolutions[module.conv_idx]


def _convolve(
    module: Inkling2LoopShortConvolution,
    taps: Tensor,
    hidden_states: Tensor,
    dynamic_input: Tensor | None = None,
    *,
    cache: Cache,
    cache_offset: int = 0,
    **kwargs: Any,
) -> Tensor:
    kernel = use_kernel(
        "causal_convolution", hidden_states.device.type, dtype=hidden_states.dtype
    )
    layer = _convolution_layer(module, cache, cache_offset)
    output = layer.run(lambda history: kernel(history, taps), hidden_states[0])
    return output.unsqueeze(0)


def _convolve_dynamic(
    module: Inkling2LoopDynamicShortConvolution,
    hidden_states: Tensor,
    dynamic_input: Tensor,
    *,
    cache: Cache,
    cache_offset: int = 0,
    **kwargs: Any,
) -> Tensor:
    """Convolve with taps that each token computes, one set per head.

    Unlike in the static convolution, taps are ordered by distance.
    """
    taps = module.weight_proj(dynamic_input[0])
    taps = taps.unflatten(-1, (module.num_heads, module.conv_kernel_size))
    # [taps, heads, channels per head]
    static_taps = module.static_weight.float().unflatten(-1, (module.num_heads, -1))
    past = module.conv_kernel_size - 1

    def convolve(history: Tensor, taps: Tensor) -> Tensor:
        inputs = history.float().unflatten(-1, (module.num_heads, -1))
        time = taps.shape[1]
        output = inputs[:, past:].clone()  # The residual.
        for distance, own_taps in enumerate(taps.float().unsqueeze(-2).unbind(-1)):
            window = inputs.narrow(1, past - distance, time)
            output.addcmul_(window, own_taps + static_taps[distance])
        output /= math.sqrt(2 * module.conv_kernel_size + 1)
        return output.flatten(-2).to(history.dtype)

    layer = _convolution_layer(module, cache, cache_offset)
    return layer.run(convolve, hidden_states[0], taps).unsqueeze(0)


def _attend_to_blocks(
    query: Tensor, block_states: Tensor, partial_block_states: Tensor, eps: float
) -> Tensor:
    """Attend from ``[queries, dim]`` to each token's few block states.

    Returns float32 ``[1, tokens, queries, dim]``.
    """
    kernel = use_kernel(
        "attend_to_states", query.device.type, dtype=partial_block_states.dtype
    )
    return kernel(query, block_states[0], partial_block_states[0], eps).unsqueeze(0)


def _mix_blocks(
    module: Inkling2LoopBlockAttentionResidual,
    block_states: Tensor,
    partial_block_states: Tensor,
) -> tuple[Tensor, ...]:
    query = module.query.view(-1, module.query.shape[-1])
    mixed = _attend_to_blocks(
        query, block_states, partial_block_states, module.norm.variance_epsilon
    )
    return mixed.unbind(-2)


def _read_messages(
    module: Inkling2LoopMessageAttentionResidual,
    block_states: Tensor,
    partial_block_states: Tensor,
    loop_layer_idx: int,
) -> Tensor:
    return _attend_to_blocks(
        module.query[loop_layer_idx],
        block_states,
        partial_block_states,
        module.norm.variance_epsilon,
    )


def _rms_norm(weight: Tensor, eps: float, hidden_states: Tensor) -> Tensor:
    kernel = use_kernel(
        "rms_norm", hidden_states.device.type, dtype=hidden_states.dtype
    )
    return kernel(hidden_states, weight, eps)


def _clip_norm(
    threshold: float,
    hidden_states: Tensor,
    scale: Tensor | None = None,
    token_scale: Tensor | None = None,
) -> Tensor:
    kernel = use_kernel(
        "clip_norm", hidden_states.device.type, dtype=hidden_states.dtype
    )
    return kernel(hidden_states[0], threshold, scale, token_scale).unsqueeze(0)


def _clip_scaled(
    module: Inkling2LoopScaledL2Clip,
    hidden_states: Tensor,
    position_ids: Tensor | None = None,
) -> Tensor:
    return _clip_norm(module.threshold, hidden_states, module.scale)


def _clip_log_scaled(
    module: Inkling2LoopLogScaledL2Clip, hidden_states: Tensor, position_ids: Tensor
) -> Tensor:
    log_scale = module.log_scale
    excess = (position_ids[0] + 1).float() / log_scale.log_scaling_n_floor
    token_scale = 1.0 + log_scale.log_scaling_alpha * excess.clamp(min=1.0).log()
    return _clip_norm(
        module.l2_clip.threshold, hidden_states, module.scale, token_scale
    )


def _project_gated(
    module: Inkling2LoopGatedOutputProjection,
    attn_output: Tensor,
    hidden_states: Tensor,
) -> Tensor:
    kernel = use_kernel(
        "sigmoid_gate", attn_output.device.type, dtype=attn_output.dtype
    )
    gate = module.gate_proj(hidden_states)
    return module.linear(kernel(attn_output[0], gate[0]).unsqueeze(0))


def _gate_message(
    module: Inkling2LoopMessageGate,
    ones: Tensor,
    hidden_states: Tensor,
    message: Tensor,
) -> Tensor:
    eps = module.norm.variance_epsilon
    states = torch.cat(
        [_rms_norm(ones, eps, hidden_states), _rms_norm(ones, eps, message)], dim=-1
    )
    gate = module.down_proj(states.to(module.down_proj.weight.dtype))
    gate = gate.to(module.forget_gate_proj.weight.dtype)
    kernel = use_kernel("blend_message", gate.device.type, dtype=hidden_states.dtype)
    return kernel(
        hidden_states[0],
        message[0],
        module.forget_gate_proj(gate)[0],
        module.message_gate_proj(gate)[0],
    ).unsqueeze(0)


def _softcapped_swiglu(
    module: Inkling2LoopSoftcappedSwiGLU, gate: Tensor, up: Tensor
) -> Tensor:
    kernel = use_kernel("softcapped_swiglu", gate.device.type, dtype=gate.dtype)
    return kernel(gate, up, module.gate_softcap.softcap, module.up_softcap.softcap)


def _run_experts(
    module: Inkling2LoopExperts,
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
        module.act_fn,
    )


def pack_experts(
    weight: Tensor,
    scale: Tensor,
    amax: Tensor | None = None,
    denominator: Tensor | None = None,
    *,
    interleaved: bool = False,
) -> BlockFloatWeight:
    """Pack one ``experts.w13_weight`` or ``experts.w2_weight`` of a checkpoint.

    The other tensors have its name with ``_scale``, ``_amax``, and
    ``_outer_scale_denominator`` appended. Weights with the last two are NVFP4:
    E2M1 codes, an E4M3 scale per 16 columns, and the factor ``amax /
    denominator`` per expert. The others are MXFP8: E4M3 codes with a power of two
    per 32 columns, stored as its biased exponent.

    ``w13_weight`` alternates between rows of the gate and up projections, which
    ``interleaved`` sorts into the gate's and then the up projection's.
    """
    is_nvfp4 = amax is not None and denominator is not None
    scale_dtype = torch.float8_e4m3fn if is_nvfp4 else torch.float8_e8m0fnu
    codes, scale = weight.view(torch.uint8), scale.view(torch.uint8)
    if interleaved:
        codes, scale = (
            torch.cat((x[:, ::2], x[:, 1::2]), dim=1) for x in (codes, scale)
        )
    return pack_block_float(
        codes,
        scale.contiguous().view(scale_dtype),
        bits=4 if is_nvfp4 else 8,
        scale_columns=16 if is_nvfp4 else 32,
        factor=amax.float() / denominator.float() if is_nvfp4 else None,
    )


def install_experts(
    decoder: PreTrainedModel, layer_index: int, read: Callable[[str], Tensor | None]
) -> None:
    """Give a layer the quantized experts of the original checkpoint.

    ``read`` returns the layer's tensor of a name such as ``mlp.experts.w2_weight``,
    or None if the checkpoint has none. The layer's dense expert parameters are
    dropped, so they never need memory if the model was built on the meta device.
    The layer also gets our kernel, because HF's code only takes dense experts.
    """
    experts = decoder.layers[layer_index].mlp.experts
    suffixes = ("", "_scale", "_amax", "_outer_scale_denominator")
    for source, target in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
        weight, scale, amax, denominator = (
            read(f"mlp.experts.{source}{suffix}") for suffix in suffixes
        )
        if weight is None or scale is None:
            raise ValueError(f"layer {layer_index} lacks {source} or its scales")
        packed = pack_experts(
            weight, scale, amax, denominator, interleaved=target == "gate_up_proj"
        )
        shape = tuple(getattr(experts, target).shape)
        if packed.shape != shape:
            raise ValueError(f"{source} has shape {packed.shape}, expected {shape}")
        # A plain attribute, because modules only accept tensors as parameters.
        delattr(experts, target)
        setattr(experts, target, packed)
    experts.forward = MethodType(_run_experts, experts)
