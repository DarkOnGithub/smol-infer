"""Qwen3.5's linear attention block, with its states updated in place."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn
from transformers.cache_utils import LinearAttentionLayer

from smol_infer.components.gated_delta import GatedDeltaMixer
from smol_infer.components.mixins.attention_mixin import CacheSpec
from smol_infer.model.hf.adapter.layer import EngineLayer

# HF gives blocks that compute the same this name, such as Qwen3.5's and its MoE's.
_BLOCK_NAME = "Qwen3_5GatedDeltaNet"


class GatedDeltaLayer(LinearAttentionLayer, EngineLayer):
    """Run a block's convolution and delta rule on the engine's cache.

    :class:`RecurrentLayer` would work too, but has to copy the states for HF's
    code, and to rewind them token by token. HF keeps the block's projections and
    its gated norm, which differs between model families.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self._mixer = GatedDeltaMixer(
            module,
            num_key_heads=module.num_k_heads,
            key_head_dim=module.head_k_dim,
            num_value_heads=module.num_v_heads,
            value_head_dim=module.head_v_dim,
        )

        def forward(hidden_states: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            packed = hidden_states[0]
            mixed = self._mixer.run(
                self.context,
                self,
                module.in_proj_qkv(packed),
                module.in_proj_a(packed),
                module.in_proj_b(packed),
            )
            gate = module.in_proj_z(packed).view_as(mixed)
            output = module.norm(mixed.flatten(0, 1), gate.flatten(0, 1))
            return module.out_proj(output.view(1, packed.shape[0], -1))

        module.forward = forward

    @staticmethod
    def supports(module: nn.Module) -> bool:
        # Subclasses may compute something else, so ignore inherited names.
        name = vars(type(module)).get("kernel_layer_name")
        return name == _BLOCK_NAME and module.activation == "silu"

    def get_cache_specs(self) -> CacheSpec:
        return self._mixer.get_cache_specs()
