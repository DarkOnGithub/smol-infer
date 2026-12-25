from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from transformers import DynamicCache, PreTrainedModel
from transformers.cache_utils import Cache, DynamicLayer, LinearAttentionLayer

from smol_infer.components.mixins.attention_mixin import AttentionMixin
from smol_infer.config.engine_config import EngineConfig
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext
from smol_infer.model.hf.adapter import (
    ATTENTION_NAME,
    PagedLayer,
    RecurrentLayer,
    use_engine_kernels,
)


class TransformersModel(BaseModel):
    """Serve a loaded Hugging Face causal language model without porting it.

    HF supplies the weights and layer code; the engine supplies batching, cache
    storage, attention, and some other kernels. Takes over ``model``, which can no longer
    run on its own, and needs it on its final device and dtype.

    Supports decoders whose layers use either full attention through HF's
    attention interface or recurrent states through its cache. One-token probes
    find each layer's cache tensors. Other layer types, such as sliding windows,
    raise ``ValueError``, as do models that adjust the output head's logits.
    """

    @torch.inference_mode()
    def __init__(self, model: PreTrainedModel) -> None:
        super().__init__(config=EngineConfig(model.config), prefix="")
        self.model = model.requires_grad_(False).eval()
        # Unregistered, because these modules already belong to ``model``.
        self._decoder = [model.get_decoder()]
        self._head = [model.get_output_embeddings()]

        decoder = self._decoder[0]
        token = torch.zeros((1, 1), dtype=torch.long, device=model.device)
        probe = DynamicCache(config=model.config)
        hidden = decoder(input_ids=token, cache=probe, use_cache=True)
        expected = model(input_ids=token, use_cache=False).logits
        logits = self.compute_logits(hidden.last_hidden_state)
        if not torch.allclose(logits.float(), expected.float(), rtol=1e-2, atol=1e-2):
            raise ValueError(f"{type(model).__name__} post-processes its logits")

        self._layers = [self._adapt_layer(i, x) for i, x in enumerate(probe.layers)]
        self._cache = Cache(layers=self._layers)
        decoder.set_attn_implementation(ATTENTION_NAME)
        use_engine_kernels(decoder)
        # This RoPE type branches on the longest position in each forward.
        self.supports_device_graphs = not any(
            "dynamic" in str(getattr(module, "rope_type", ""))
            for module in decoder.modules()
        )

    def _adapt_layer(self, index: int, probed: Any) -> PagedLayer | RecurrentLayer:
        block = self._decoder[0].layers[index]
        modules = [
            module
            for module in block.modules()
            if module is not block and getattr(module, "layer_idx", None) == index
        ]
        # Subclasses add behavior such as sliding windows, so match exactly.
        if type(probed) is DynamicLayer and probed.is_initialized:
            return PagedLayer(probed, modules)
        if type(probed) is LinearAttentionLayer:
            return RecurrentLayer(probed, modules[0])
        raise ValueError(
            f"{type(self.model).__name__} layer {index} needs unsupported cache "
            f"{type(probed).__name__}"
        )

    def cache_layers(self) -> list[AttentionMixin]:
        return list(self._layers)

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        *,
        forward_context: ForwardContext,
    ) -> Tensor:
        for layer in self._layers:
            layer.context = forward_context.cache
        output = self._decoder[0](
            input_ids=input_ids.unsqueeze(0),
            position_ids=positions.unsqueeze(0),
            cache=self._cache,
            use_cache=True,
        )
        return output.last_hidden_state.squeeze(0)

    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        return self._head[0](hidden_states)
