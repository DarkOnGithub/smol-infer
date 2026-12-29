from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from smol_infer.components import use_component
from smol_infer.components.base_component import join_prefix
from smol_infer.components.embedding import TokenEmbedding
from smol_infer.components.rotary import Rotary, rotary_embedding
from smol_infer.config.engine_config import EngineConfig
from smol_infer.config.utils import get_config_value, get_int_config
from smol_infer.engine.cache.context import CacheContext
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext
from smol_infer.model.gguf import GGUFFile, GGUFSource
from smol_infer.model.qwen35.gguf import (
    qwen35_gguf_sources,
    qwen35_mtp_gguf_sources,
)
from smol_infer.model.registry import register_model


def _text_config(model_config: Any) -> Any:
    nested = get_config_value(model_config, "text_config")
    return nested if nested is not None else model_config


def _reject_moe(config: Any) -> None:
    value = get_config_value(config, "num_experts", 0)
    if value is None:
        return
    try:
        num_experts = int(value)
    except TypeError, ValueError:
        raise ValueError(
            "Qwen3.5 config field 'num_experts' must be an integer"
        ) from None
    if num_experts > 0:
        raise ValueError("Qwen3.5 MoE configs (num_experts > 0) are not supported")


def _rotary_settings(config: Any) -> tuple[int, float, float]:
    """Return the rotated features per head, theta, and the position divisor."""
    rope = (
        get_config_value(
            config, "rope_parameters", get_config_value(config, "rope_scaling", {})
        )
        or {}
    )
    partial = float(
        get_config_value(
            rope,
            "partial_rotary_factor",
            get_config_value(config, "partial_rotary_factor", 1.0),
        )
    )
    if not 0.0 <= partial <= 1.0:
        raise ValueError("partial_rotary_factor must be between zero and one")
    head_dim = get_int_config(
        config,
        "head_dim",
        get_int_config(config, "hidden_size")
        // get_int_config(config, "num_attention_heads"),
    )
    dim = int(head_dim * partial)
    theta = get_config_value(
        rope,
        "rope_theta",
        get_config_value(
            rope, "theta", get_config_value(config, "rope_theta", 10000.0)
        ),
    )
    rope_type = get_config_value(
        rope, "rope_type", get_config_value(rope, "type", "default")
    )
    factor = get_config_value(rope, "factor", 1.0) if rope_type == "linear" else 1.0
    return dim - dim % 2, float(theta), float(factor or 1.0)


class Qwen35LanguageModel(nn.Module):
    """Dense Qwen3.5 language decoder preserving HF parameter names."""

    def __init__(self, config: Any, prefix: str) -> None:
        super().__init__()
        _reject_moe(config)
        self.vocab_size = get_int_config(config, "vocab_size")
        self.hidden_size = get_int_config(config, "hidden_size")
        num_layers = get_int_config(config, "num_hidden_layers")
        if min(self.vocab_size, self.hidden_size, num_layers) <= 0:
            raise ValueError("Qwen3.5 vocab, hidden, and layer sizes must be positive")
        self.rotary_dim, self.rope_theta, self.rope_factor = _rotary_settings(config)
        self.embed_tokens = TokenEmbedding(self.vocab_size, self.hidden_size)
        layer_types = get_config_value(config, "layer_types", None)
        if layer_types is None:
            layer_types = ["full_attention"] * num_layers
        if len(layer_types) != num_layers:
            raise ValueError("layer_types length must match num_hidden_layers")
        engine_config = EngineConfig(model_config=config)
        self.layers = nn.ModuleList(
            use_component(
                "qwen35_decoder_layer",
                config=engine_config,
                prefix=join_prefix(prefix, f"layers.{layer_idx}"),
                layer_type=layer_types[layer_idx],
            )
            for layer_idx in range(num_layers)
        )
        self.norm = use_component(
            "zero_centered_rms_norm",
            config=engine_config,
            prefix=join_prefix(prefix, "norm"),
            normalized_size=self.hidden_size,
            eps=float(get_config_value(config, "rms_norm_eps", 1e-6)),
        )

    def rotary(self, positions: Tensor, dtype: torch.dtype) -> Rotary:
        if self.rope_factor != 1.0:
            positions = positions / self.rope_factor
        return rotary_embedding(positions, self.rotary_dim, self.rope_theta, dtype)

    def forward(
        self, input_ids: Tensor, positions: Tensor, cache: CacheContext
    ) -> Tensor:
        hidden_states = self.embed_tokens(input_ids)
        rotary = self.rotary(positions, hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(hidden_states, rotary, cache)
        return self.norm(hidden_states)


class Qwen35MTP(nn.Module):
    """Multi-token prediction head: one attention layer over fused inputs."""

    def __init__(self, config: Any, prefix: str) -> None:
        super().__init__()
        if get_int_config(config, "mtp_num_hidden_layers", 0) != 1:
            raise ValueError("Qwen3.5 MTP needs a checkpoint with one MTP layer")
        self.hidden_size = get_int_config(config, "hidden_size")
        engine_config = EngineConfig(model_config=config)
        eps = float(get_config_value(config, "rms_norm_eps", 1e-6))

        def norm(name: str) -> nn.Module:
            return use_component(
                "zero_centered_rms_norm",
                config=engine_config,
                prefix=join_prefix(prefix, name),
                normalized_size=self.hidden_size,
                eps=eps,
            )

        self.pre_fc_norm_embedding = norm("pre_fc_norm_embedding")
        self.pre_fc_norm_hidden = norm("pre_fc_norm_hidden")
        self.fc = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        self.layers = nn.ModuleList(
            [
                use_component(
                    "qwen35_decoder_layer",
                    config=engine_config,
                    prefix=join_prefix(prefix, "layers.0"),
                    layer_type="full_attention",
                )
            ]
        )
        self.norm = norm("norm")

    def forward(
        self,
        embeddings: Tensor,
        previous_hidden: Tensor,
        rotary: Rotary,
        cache: CacheContext,
    ) -> Tensor:
        hidden_states = self.fc(
            torch.cat(
                (
                    self.pre_fc_norm_embedding(embeddings),
                    self.pre_fc_norm_hidden(previous_hidden),
                ),
                dim=-1,
            )
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, rotary, cache)
        return self.norm(hidden_states)


class Qwen35Model(nn.Module):
    """Checkpoint-compatible root for the Qwen3.5 language model."""

    def __init__(self, model_config: Any, prefix: str) -> None:
        super().__init__()
        _reject_moe(model_config)
        text_config = _text_config(model_config)
        _reject_moe(text_config)
        self.language_model = Qwen35LanguageModel(
            text_config, join_prefix(prefix, "language_model")
        )


@register_model("Qwen3_5ForConditionalGeneration")
class Qwen3_5(BaseModel):
    """Dense Qwen3.5 language model with hybrid attention layers."""

    def __init__(self, *, config: EngineConfig, prefix: str) -> None:
        super().__init__(config=config, prefix=prefix)
        text_config = _text_config(self.model_config)
        _reject_moe(text_config)
        self.model = Qwen35Model(
            self.model_config, prefix=join_prefix(self.prefix, "model")
        )
        outer_tie = get_config_value(self.model_config, "tie_word_embeddings", None)
        self.tie_word_embeddings = bool(
            get_config_value(text_config, "tie_word_embeddings", True)
            if outer_tie is None
            else outer_tie
        )
        if not self.tie_word_embeddings:
            self.lm_head = nn.Linear(
                get_int_config(text_config, "hidden_size"),
                get_int_config(text_config, "vocab_size"),
                bias=False,
            )

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        *,
        forward_context: ForwardContext,
    ) -> Tensor:
        return self.model.language_model(input_ids, positions, forward_context.cache)

    def add_mtp(self) -> None:
        self.mtp = Qwen35MTP(
            _text_config(self.model_config), join_prefix(self.prefix, "mtp")
        )

    def forward_mtp(
        self,
        input_ids: Tensor,
        positions: Tensor,
        previous_hidden: Tensor,
        *,
        forward_context: ForwardContext,
    ) -> Tensor:
        decoder = self.model.language_model
        embeddings = decoder.embed_tokens(input_ids)
        return self.mtp(
            embeddings,
            previous_hidden,
            decoder.rotary(positions, embeddings.dtype),
            forward_context.cache,
        )

    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        if self.tie_word_embeddings:
            return self.model.language_model.embed_tokens.project(hidden_states)
        return self.lm_head(hidden_states)

    def gguf_sources(self, file: GGUFFile) -> dict[str, GGUFSource]:
        config = _text_config(self.model_config)
        sources = qwen35_gguf_sources(config, file, "model.language_model")
        if self.mtp is not None:
            sources |= qwen35_mtp_gguf_sources(config, "mtp")
        return sources
