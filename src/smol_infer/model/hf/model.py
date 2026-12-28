from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from transformers import DynamicCache, PreTrainedModel
from transformers.cache_utils import (
    Cache,
    DynamicLayer,
    LinearAttentionLayer,
    MtpCache,
)
from transformers.modeling_layers import MtpLayer, MtpModel

from smol_infer.components.mixins.attention_mixin import AttentionMixin
from smol_infer.config.engine_config import EngineConfig
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext
from smol_infer.model.hf.adapter import (
    ATTENTION_NAME,
    GatedDeltaLayer,
    PagedLayer,
    RecurrentLayer,
    use_engine_kernels,
)
from smol_infer.model.hf.adapter.layer import EngineLayer, bind_context


class TransformersModel(BaseModel):
    """Serve a loaded Hugging Face causal language model without porting it.

    HF supplies the weights and layer code; the engine supplies batching, cache
    storage, attention, and some other kernels. Takes over ``model``, which can no longer
    run on its own, and needs it on its final device and dtype.

    Supports decoders whose layers use either full attention through HF's
    attention interface or recurrent states through its cache. One-token probes
    find each layer's cache tensors. Other layer types, such as sliding windows,
    raise ``ValueError``, as do models that adjust the output head's logits.

    ``mtp`` is the model's multi-token prediction head, from :func:`load_mtp`. It
    needs a single layer with full attention, and is taken over as well.
    """

    @torch.inference_mode()
    def __init__(self, model: PreTrainedModel, mtp: MtpModel | None = None) -> None:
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

        self._layers = [
            self._adapt_layer(decoder.layers[index], index, probed)
            for index, probed in enumerate(probe.layers)
        ]
        self._cache = Cache(layers=self._layers)
        self._mtp_layers: list[EngineLayer] = []
        if mtp is not None:
            self._adapt_mtp(mtp, token, hidden.last_hidden_state)
        decoder.set_attn_implementation(ATTENTION_NAME)
        use_engine_kernels(decoder)
        # This RoPE type branches on the longest position in each forward.
        self.supports_device_graphs = not any(
            "dynamic" in str(getattr(module, "rope_type", ""))
            for module in decoder.modules()
        )

    def _adapt_mtp(self, mtp: MtpModel, token: Tensor, hidden: Tensor) -> None:
        # Heads with more layers use each of them for one draft only.
        if len(mtp.layers) != 1 or type(mtp.layers[0]) is not MtpLayer:
            raise ValueError("only MTP heads with one ordinary layer are supported")
        self.mtp = mtp.requires_grad_(False).eval()
        probe = MtpCache(config=mtp.config)
        mtp.forward_layer(0, hidden, torch.ones_like(token), probe, input_ids=token)
        if type(probe.layers[0]) is not DynamicLayer:
            raise ValueError("only MTP heads with full attention are supported")
        layer = self._adapt_layer(mtp.layers[0].mtp_block, 0, probe.layers[0])
        self._mtp_layers.append(layer)
        self._mtp_cache = Cache(layers=self._mtp_layers)
        mtp.set_attn_implementation(ATTENTION_NAME)
        use_engine_kernels(mtp)

    def _adapt_layer(
        self, block: nn.Module, index: int, probed: Any
    ) -> PagedLayer | RecurrentLayer | GatedDeltaLayer:
        modules = [
            module
            for module in block.modules()
            if module is not block and getattr(module, "layer_idx", None) == index
        ]
        # Subclasses add behavior such as sliding windows, so match exactly.
        if type(probed) is DynamicLayer and probed.is_initialized:
            return PagedLayer(probed, modules)
        if type(probed) is LinearAttentionLayer:
            if GatedDeltaLayer.supports(modules[0]):
                return GatedDeltaLayer(modules[0])
            return RecurrentLayer(probed, modules[0])
        raise ValueError(
            f"{type(self.model).__name__} layer {index} needs unsupported cache "
            f"{type(probed).__name__}"
        )

    def cache_layers(self) -> list[AttentionMixin]:
        return [*self._layers, *self._mtp_layers]

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        *,
        forward_context: ForwardContext,
    ) -> Tensor:
        with bind_context(self._layers, forward_context.cache):
            output = self._decoder[0](
                input_ids=input_ids.unsqueeze(0),
                position_ids=positions.unsqueeze(0),
                cache=self._cache,
                use_cache=True,
            )
        return output.last_hidden_state.squeeze(0)

    def forward_mtp(
        self,
        input_ids: Tensor,
        positions: Tensor,
        previous_hidden: Tensor,
        *,
        forward_context: ForwardContext,
    ) -> Tensor:
        with bind_context(self._mtp_layers, forward_context.cache):
            hidden_states = self.mtp.forward_layer(
                0,
                previous_hidden.unsqueeze(0),
                positions.unsqueeze(0),
                self._mtp_cache,
                input_ids=input_ids.unsqueeze(0),
            )
        return hidden_states.squeeze(0)

    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        return self._head[0](hidden_states)
