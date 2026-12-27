from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from smol_infer.components.mixins.attention_mixin import (
    AttentionMixin,
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.engine.cache.context import CacheContext, States
from smol_infer.kernels import use_kernel


class GatedDeltaMixer:
    """Mix projected tokens over time: a causal convolution, then the delta rule.

    This is the stateful part of Qwen3.5's linear attention, for our block and the
    Hugging Face one alike. ``module`` owns the weights ``conv1d``, ``A_log``, and
    ``dt_bias``, which are looked up on use, so it can still be moved or loaded.
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        num_key_heads: int,
        key_head_dim: int,
        num_value_heads: int,
        value_head_dim: int,
    ) -> None:
        self.module = module
        self.num_key_heads = num_key_heads
        self.key_head_dim = key_head_dim
        self.num_value_heads = num_value_heads
        self.value_head_dim = value_head_dim

    def get_cache_specs(self) -> CacheSpec:
        conv = self.module.conv1d
        return CacheSpec(
            tensors=(
                TensorSpec(
                    "conv_state",
                    (conv.in_channels, conv.kernel_size[0] - 1),
                    # Projections may be quantized, but the convolution never is.
                    conv.weight.dtype,
                ),
                TensorSpec(
                    "recurrent_state",
                    (self.num_value_heads, self.key_head_dim, self.value_head_dim),
                    torch.float32,
                ),
            ),
            retention=CacheRetention.RECURRENT,
        )

    def run(
        self,
        cache: CacheContext,
        layer: AttentionMixin,
        qkv: Tensor,
        a: Tensor,
        b: Tensor,
    ) -> Tensor:
        """Return ``[tokens, value_heads, value_head_dim]`` for packed projections.

        ``layer`` is what the cache was allocated for, with this mixer's specs.
        """
        return cache.run_recurrent(layer, self._scan, qkv, a, b, decode=self._decode)

    def _convolve(self, conv_input: Tensor) -> Tensor:
        # Not the module's own forward, because Hugging Face's pads its input.
        weight = self.module.conv1d.weight
        return F.silu(F.conv1d(conv_input, weight, groups=weight.shape[0]))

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
        lengths: Tensor,
        qkv: Tensor,
        a: Tensor,
        b: Tensor,
    ) -> Tensor:
        """Mix a few ``[rows, time, ...]`` tokens into each row's cached states."""
        conv_states, recurrent_states = states
        conv_input = torch.cat(
            (conv_states.index_select(0, read_slots), qkv.transpose(1, 2)), dim=-1
        )
        # The next convolution starts with the last inputs before each length.
        last = lengths[:, None] + torch.arange(
            conv_states.shape[-1], device=lengths.device
        )
        conv_states.index_copy_(
            0,
            write_slots,
            conv_input.gather(2, last[:, None].expand(-1, conv_input.shape[1], -1)),
        )
        # The kernel needs the features of each token to be contiguous.
        mixed = self._convolve(conv_input).transpose(1, 2).contiguous()
        q, k, v = self._split_heads(mixed)
        decode = use_kernel("gated_delta_decode", v.device.type, dtype=v.dtype)
        return decode(
            recurrent_states,
            read_slots,
            write_slots,
            lengths,
            q,
            k,
            v,
            a,
            b,
            self.module.A_log,
            self.module.dt_bias,
        )

    def _scan(
        self, states: States, qkv: Tensor, a: Tensor, b: Tensor
    ) -> tuple[Tensor, States]:
        """Mix ``[rows, time, ...]`` inputs over time, continuing from ``states``."""
        conv_state, recurrent_state = states
        conv_input = torch.cat((conv_state, qkv.transpose(1, 2)), dim=-1)
        q, k, v = self._split_heads(self._convolve(conv_input).transpose(1, 2))
        a = a.float() + self.module.dt_bias.float()
        log_decay = -self.module.A_log.float().exp() * F.softplus(a)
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
