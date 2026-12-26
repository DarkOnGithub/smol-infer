from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from smol_infer.components.base_component import BaseComponent
from smol_infer.components.mixins.attention_mixin import (
    AttentionMixin,
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.components.registry import register_component, use_component
from smol_infer.components.rotary import Rotary, apply_rotary
from smol_infer.config.engine_config import EngineConfig
from smol_infer.config.utils import get_config_value, get_int_config
from smol_infer.engine.cache.context import CacheContext, States
from smol_infer.kernels import use_kernel


@register_component("qwen35_gated_delta_net")
class Qwen35GatedDeltaNet(BaseComponent, AttentionMixin):
    """Causal convolution and recurrent gated-delta attention block."""

    def __init__(self, config: EngineConfig, prefix: str) -> None:
        super().__init__(config, prefix)
        text_config = config.model_config
        hidden_size = get_int_config(text_config, "hidden_size")
        num_key_heads = get_int_config(text_config, "linear_num_key_heads")
        num_value_heads = get_int_config(text_config, "linear_num_value_heads")
        key_head_dim = get_int_config(text_config, "linear_key_head_dim")
        value_head_dim = get_int_config(text_config, "linear_value_head_dim")
        conv_kernel_dim = get_int_config(text_config, "linear_conv_kernel_dim", 4)
        norm_eps = float(get_config_value(text_config, "rms_norm_eps", 1e-6))

        if min(num_key_heads, num_value_heads, key_head_dim, value_head_dim) <= 0:
            raise ValueError("Qwen3.5 linear-attention dimensions must be positive")
        if num_value_heads % num_key_heads:
            raise ValueError(
                "linear_num_value_heads must be a multiple of linear_num_key_heads"
            )
        if conv_kernel_dim <= 0:
            raise ValueError("linear_conv_kernel_dim must be positive")

        self.num_key_heads = num_key_heads
        self.num_value_heads = num_value_heads
        self.key_head_dim = key_head_dim
        self.value_head_dim = value_head_dim
        self.conv_kernel_dim = conv_kernel_dim
        qkv_size = 2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim
        self.in_proj_qkv = nn.Linear(hidden_size, qkv_size, bias=False)
        self.in_proj_z = nn.Linear(
            hidden_size, num_value_heads * value_head_dim, bias=False
        )
        self.in_proj_b = nn.Linear(hidden_size, num_value_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_value_heads, bias=False)
        self.conv1d = nn.Conv1d(
            qkv_size,
            qkv_size,
            kernel_size=conv_kernel_dim,
            groups=qkv_size,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(num_value_heads))
        initial_a = torch.empty(num_value_heads).uniform_(0.01, 16.0)
        self.A_log = nn.Parameter(initial_a.log())
        self.norm = use_component(
            "gated_rms_norm",
            config=config,
            prefix=self.child_prefix("norm"),
            normalized_size=value_head_dim,
            eps=norm_eps,
        )
        self.out_proj = nn.Linear(
            num_value_heads * value_head_dim, hidden_size, bias=False
        )

    def get_cache_specs(self) -> CacheSpec:
        return CacheSpec(
            tensors=(
                TensorSpec(
                    "conv_state",
                    (self.in_proj_qkv.out_features, self.conv_kernel_dim - 1),
                    # Projections may be quantized, but the convolution never is.
                    self.conv1d.weight.dtype,
                ),
                TensorSpec(
                    "recurrent_state",
                    (self.num_value_heads, self.key_head_dim, self.value_head_dim),
                    torch.float32,
                ),
            ),
            retention=CacheRetention.RECURRENT,
        )

    def forward(
        self, hidden_states: Tensor, rotary: Rotary, cache: CacheContext
    ) -> Tensor:
        del rotary  # Order comes from the recurrence.
        recurrent = cache.run_recurrent(
            self,
            self._scan,
            self.in_proj_qkv(hidden_states),
            self.in_proj_a(hidden_states),
            self.in_proj_b(hidden_states),
            decode=self._decode,
        )
        gate = self.in_proj_z(hidden_states).view_as(recurrent)
        return self.out_proj(self.norm(recurrent, gate).flatten(-2))

    def _split_heads(self, qkv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        key_size = self.num_key_heads * self.key_head_dim
        value_size = self.num_value_heads * self.value_head_dim
        q, k, v = qkv.split((key_size, key_size, value_size), dim=-1)
        return (
            q.unflatten(-1, (self.num_key_heads, self.key_head_dim)),
            k.unflatten(-1, (self.num_key_heads, self.key_head_dim)),
            v.unflatten(-1, (self.num_value_heads, self.value_head_dim)),
        )

    def _decode(
        self,
        states: States,
        read_slots: Tensor,
        write_slots: Tensor,
        qkv: Tensor,
        a: Tensor,
        b: Tensor,
    ) -> Tensor:
        """Mix one ``[rows, ...]`` token into each row's cached states."""
        conv_states, recurrent_states = states
        conv_input = torch.cat(
            (conv_states.index_select(0, read_slots), qkv.unsqueeze(-1)), dim=-1
        )
        conv_states.index_copy_(0, write_slots, conv_input[..., 1:])
        q, k, v = self._split_heads(F.silu(self.conv1d(conv_input).squeeze(-1)))
        decode = use_kernel("gated_delta_decode", v.device.type, dtype=v.dtype)
        return decode(
            recurrent_states,
            read_slots,
            write_slots,
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
        )

    def _scan(
        self, states: States, qkv: Tensor, a: Tensor, b: Tensor
    ) -> tuple[Tensor, States]:
        """Mix ``[rows, time, ...]`` inputs over time, continuing from ``states``."""
        conv_state, recurrent_state = states
        conv_input = torch.cat((conv_state, qkv.transpose(1, 2)), dim=-1)
        q, k, v = self._split_heads(F.silu(self.conv1d(conv_input).transpose(1, 2)))
        a = a.float() + self.dt_bias.float()
        log_decay = -self.A_log.float().exp() * F.softplus(a)
        beta = b.float().sigmoid()

        delta_rule = use_kernel("gated_delta_rule", v.device.type, dtype=v.dtype)
        output, recurrent_state = delta_rule(
            q,
            k,
            v,
            log_decay,
            beta,
            initial_state=recurrent_state,
            output_final_state=True,
        )
        # The next chunk's convolution starts with this chunk's last inputs.
        return output, (conv_input[..., qkv.shape[1] :], recurrent_state)


@register_component("qwen35_dense_mlp")
class Qwen35DenseMLP(BaseComponent):
    """Dense gated MLP used by each Qwen3.5 decoder layer."""

    def __init__(self, config: EngineConfig, prefix: str) -> None:
        super().__init__(config, prefix)
        text_config = config.model_config
        hidden_size = get_int_config(text_config, "hidden_size")
        intermediate_size = get_int_config(text_config, "intermediate_size")
        bias = bool(get_config_value(text_config, "mlp_bias", False))
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


@register_component("qwen35_full_attention")
class Qwen35FullAttention(BaseComponent, AttentionMixin):
    """GQA full-attention layer with Qwen3.5 query/key normalization and RoPE."""

    def __init__(self, config: EngineConfig, prefix: str) -> None:
        super().__init__(config, prefix)
        text_config = config.model_config
        hidden_size = get_int_config(text_config, "hidden_size")
        self.num_heads = get_int_config(text_config, "num_attention_heads")
        self.num_key_value_heads = get_int_config(
            text_config, "num_key_value_heads", self.num_heads
        )
        if self.num_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("Qwen3.5 attention head counts must be positive")
        self.head_dim = get_int_config(
            text_config, "head_dim", hidden_size // self.num_heads
        )
        if self.head_dim <= 0:
            raise ValueError("Qwen3.5 attention head dimension must be positive")
        if self.num_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

        q_size = self.num_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        attention_bias = bool(get_config_value(text_config, "attention_bias", False))
        self.q_proj = nn.Linear(hidden_size, 2 * q_size, bias=attention_bias)
        self.k_proj = nn.Linear(hidden_size, kv_size, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, kv_size, bias=attention_bias)
        self.o_proj = nn.Linear(q_size, hidden_size, bias=attention_bias)
        norm_eps = float(get_config_value(text_config, "rms_norm_eps", 1e-6))
        self.q_norm = use_component(
            "zero_centered_rms_norm",
            config=config,
            prefix=self.child_prefix("q_norm"),
            normalized_size=self.head_dim,
            eps=norm_eps,
        )
        self.k_norm = use_component(
            "zero_centered_rms_norm",
            config=config,
            prefix=self.child_prefix("k_norm"),
            normalized_size=self.head_dim,
            eps=norm_eps,
        )

    def get_cache_specs(self) -> CacheSpec:
        shape = (self.num_key_value_heads, self.head_dim)
        dtype = self.k_norm.weight.dtype  # Projections may be quantized.
        return CacheSpec(
            tensors=(
                TensorSpec("key", shape, dtype),
                TensorSpec("value", shape, dtype),
            ),
            retention=CacheRetention.FULL,
        )

    def forward(
        self, hidden_states: Tensor, rotary: Rotary, cache: CacheContext
    ) -> Tensor:
        # Each head's query is followed by its own output gate.
        query, gate = (
            self.q_proj(hidden_states)
            .unflatten(-1, (self.num_heads, 2 * self.head_dim))
            .chunk(2, dim=-1)
        )
        kv_shape = (self.num_key_value_heads, self.head_dim)
        key = self.k_proj(hidden_states).unflatten(-1, kv_shape)
        value = self.v_proj(hidden_states).unflatten(-1, kv_shape)
        attended = cache.attend(
            self,
            apply_rotary(self.q_norm(query), rotary),
            apply_rotary(self.k_norm(key), rotary),
            value,
        )
        return self.o_proj((attended * torch.sigmoid(gate)).flatten(-2))


@register_component("qwen35_decoder_layer")
class Qwen35DecoderLayer(BaseComponent):
    """Public dense Qwen3.5 hybrid-attention decoder layer."""

    def __init__(self, config: EngineConfig, prefix: str, layer_type: str) -> None:
        super().__init__(config, prefix)
        text_config = config.model_config
        hidden_size = get_int_config(text_config, "hidden_size")
        norm_eps = float(get_config_value(text_config, "rms_norm_eps", 1e-6))
        self.input_layernorm = use_component(
            "zero_centered_rms_norm",
            config=config,
            prefix=self.child_prefix("input_layernorm"),
            normalized_size=hidden_size,
            eps=norm_eps,
        )
        if layer_type in ("linear_attention", "linear"):
            self.linear_attn = use_component(
                "qwen35_gated_delta_net",
                config=config,
                prefix=self.child_prefix("linear_attn"),
            )
            self.is_linear = True
        elif layer_type in ("full_attention", "full"):
            self.self_attn = use_component(
                "qwen35_full_attention",
                config=config,
                prefix=self.child_prefix("self_attn"),
            )
            self.is_linear = False
        else:
            raise ValueError(f"Unsupported Qwen3.5 layer type {layer_type!r}")
        self.post_attention_layernorm = use_component(
            "zero_centered_rms_norm",
            config=config,
            prefix=self.child_prefix("post_attention_layernorm"),
            normalized_size=hidden_size,
            eps=norm_eps,
        )
        self.mlp = use_component(
            "qwen35_dense_mlp",
            config=config,
            prefix=self.child_prefix("mlp"),
        )

    def forward(
        self, hidden_states: Tensor, rotary: Rotary, cache: CacheContext
    ) -> Tensor:
        mixer = self.linear_attn if self.is_linear else self.self_attn
        hidden_states = hidden_states + mixer(
            self.input_layernorm(hidden_states), rotary, cache
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
