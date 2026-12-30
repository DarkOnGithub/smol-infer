"""Inkling 2 Loop's drafting head, which guesses a block of tokens at once.

Transformers does not implement it. This follows vLLM's, which calls it DSpark.

A block starts at the newest token, whose embedding is known. The positions after it
hold a learned mask, and each of them predicts its own token. All attend to each other
and to one entry per earlier token, computed from states inside the target. A small
recurrent network then goes through the block and corrects each prediction for the
token chosen before it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import PreTrainedModel

from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.components.rotary import Rotary, apply_rotary, rotary_embedding
from smol_infer.engine.cache.context import CacheContext
from smol_infer.kernels import use_kernel
from smol_infer.model.hf.adapter.layer import EngineLayer

# Rows of the output head to project at once in float64.
_FOLD_ROWS = 4096


def _rotate(x: Tensor, rotary: Rotary) -> Tensor:
    return apply_rotary(x.float(), rotary).to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        kernel = use_kernel("rms_norm", x.device.type, dtype=x.dtype)
        return kernel(x, self.weight, self.eps)


class _Attention(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden, eps = config["hidden_size"], config["rms_norm_eps"]
        self.head_dim = config["head_dim"]
        self.kv_heads = config["num_key_value_heads"]
        query_size = config["num_attention_heads"] * self.head_dim
        value_size = self.kv_heads * self.head_dim
        self.q_proj = nn.Linear(hidden, query_size, bias=False)
        self.k_proj = nn.Linear(hidden, value_size, bias=False)
        self.v_proj = nn.Linear(hidden, value_size, bias=False)
        # For the entries of tokens that the target has processed.
        self.k_proj_ctx = nn.Linear(hidden, value_size, bias=False)
        self.v_proj_ctx = nn.Linear(hidden, value_size, bias=False)
        self.o_proj = nn.Linear(query_size, hidden, bias=False)
        self.q_norm = _RMSNorm(self.head_dim, eps)
        self.k_norm = _RMSNorm(self.head_dim, eps)
        self.k_norm_ctx = _RMSNorm(self.head_dim, eps)

    def store_context(
        self, states: Tensor, rotary: Rotary, layer: EngineLayer, context: CacheContext
    ) -> None:
        key = self.k_norm_ctx(
            self.k_proj_ctx(states).unflatten(-1, (self.kv_heads, -1))
        )
        value = self.v_proj_ctx(states).unflatten(-1, (self.kv_heads, -1))
        context.write_kv(layer, _rotate(key, rotary), value)

    def forward(
        self, x: Tensor, rotary: Rotary, layer: EngineLayer, context: CacheContext
    ) -> Tensor:
        query = self.q_norm(self.q_proj(x).unflatten(-1, (-1, self.head_dim)))
        key = self.k_norm(self.k_proj(x).unflatten(-1, (self.kv_heads, -1)))
        value = self.v_proj(x).unflatten(-1, (self.kv_heads, -1))
        # These entries are only read now. Those of the tokens that the target
        # accepts replace them.
        context.write_kv(layer, _rotate(key, rotary), value)
        attended = context.run_block_attention(layer, _rotate(query, rotary))
        return self.o_proj(attended.flatten(1))


class _MLP(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden, inner = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(hidden, eps)
        self.post_attention_layernorm = _RMSNorm(hidden, eps)
        # Normalizes the mix of target states that context entries come from.
        self.dflare_norm = _RMSNorm(hidden, eps)
        self.self_attn = _Attention(config)
        self.mlp = _MLP(config)

    def forward(
        self, x: Tensor, rotary: Rotary, layer: EngineLayer, context: CacheContext
    ) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), rotary, layer, context)
        return x + self.mlp(self.post_attention_layernorm(x))


class _MarkovHead(nn.Module):
    """The recurrent network. ``rnn_proj`` holds all three of its gates."""

    def __init__(self, config: Mapping[str, Any], vocab_size: int) -> None:
        super().__init__()
        hidden, rank = config["hidden_size"], config["markov_rank"]
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.rnn_proj = nn.Linear(2 * rank + 2 * hidden, 3 * rank)
        self.hidden_out = nn.Linear(rank, hidden)
        self.dflare_norm = _RMSNorm(hidden, config["rms_norm_eps"])


class _DraftCache(EngineLayer):
    """Keys and values of one of the head's layers."""

    def __init__(
        self, attention: _Attention, window: int | None, dtype: torch.dtype
    ) -> None:
        shape = (attention.kv_heads, attention.head_dim)
        tensors = (TensorSpec("key", shape, dtype), TensorSpec("value", shape, dtype))
        if window is None:
            self.spec = CacheSpec(tensors, CacheRetention.FULL)
        else:
            # A block sees ``window`` tokens before its first one, and our windows
            # count that one too.
            self.spec = CacheSpec(
                tensors, CacheRetention.SLIDING, {"window": window + 1}
            )


class Inkling2DraftHead(nn.Module):
    """Drafting head with the parameter names of ``mtp.safetensors``.

    ``config`` is the checkpoint's ``mtp_config``, and ``vocab_size`` the padded one of
    its embeddings. Once it has its weights, device, and dtype, :meth:`connect` ties it
    to the target. ``BlockDrafter`` then calls the other methods.
    """

    def __init__(self, config: Mapping[str, Any], vocab_size: int) -> None:
        super().__init__()
        if (
            config["markov_head_type"] != "rnn_hidden"
            or config["q_bias"]
            or config["o_bias"]
        ):
            raise ValueError("unsupported Inkling 2 drafting head")
        hidden, num_layers = config["hidden_size"], config["num_hidden_layers"]
        self.config = config
        self.block_size: int = config["block_size"]
        self.layers = nn.ModuleList(_Layer(config) for _ in range(num_layers))
        self.norm = _RMSNorm(hidden, config["rms_norm_eps"])
        self.markov_head = _MarkovHead(config, vocab_size)
        # Each layer, and at last the recurrent network, mixes the target's states.
        taps = len(config["target_layer_ids"])
        self.fuse_weight = nn.Parameter(torch.zeros(num_layers + 1, taps))
        self.mask_embed = nn.Parameter(torch.zeros(hidden))

    def connect(
        self, decoder: PreTrainedModel, output_head: nn.Module
    ) -> tuple[list[EngineLayer], Callable[[Tensor], Tensor]]:
        """Share the target's embeddings and output head, and read its inner states.

        From now on, ``decoder`` returns the states this head needs in front of its
        final ones. Call this after ``adapt``, which replaces the same methods.
        Returns the head's cache layers, and a function that takes the final states
        from what ``decoder`` returns.
        """
        # Unregistered, because these modules belong to the target.
        self._embed_tokens = [decoder.embed_tokens]
        self._output_head = [output_head]
        self._softcap: float = decoder.config.final_logit_softcapping
        self._mix = self.fuse_weight.float().softmax(-1)
        self._fold_output(output_head.weight)

        dtype = self.norm.weight.dtype
        local, window = (
            self.config["local_layer_ids"],
            self.config["sliding_window_size"],
        )
        self._caches = [
            _DraftCache(layer.self_attn, window if index in local else None, dtype)
            for index, layer in enumerate(self.layers)
        ]
        _return_inner_states(decoder, self.config["target_layer_ids"], dtype)
        hidden_size = self.config["hidden_size"]
        return [*self._caches], lambda states: states[..., -hidden_size:]

    def _fold_output(self, output_weight: Tensor) -> None:
        """Multiply ``hidden_out`` by the output head once, instead of per token."""
        hidden_out = self.markov_head.hidden_out
        weights, biases = [], []
        for rows in output_weight.split(_FOLD_ROWS):
            # The products would otherwise be rounded twice.
            rows = rows.double()
            weights.append((rows @ hidden_out.weight.double()).to(output_weight.dtype))
            biases.append((rows @ hidden_out.bias.double()).to(output_weight.dtype))
        self._correction = torch.cat(weights), torch.cat(biases)

    def _mix_states(self, states: Tensor, row: int, norm: _RMSNorm) -> Tensor:
        """Weight float32 ``[tokens, states, hidden]`` by a row, and normalize."""
        mixed = torch.einsum("tsh,s->th", states, self._mix[row])
        return norm(mixed).to(norm.weight.dtype)

    def _split_states(self, target_states: Tensor) -> Tensor:
        return target_states.unflatten(-1, (self._mix.shape[1], -1)).float()

    def _rotary(self, positions: Tensor) -> Rotary:
        dim, theta = self.config["head_dim"], self.config["rope_theta"]
        return rotary_embedding(positions, dim, theta, torch.float32)

    def store_context(
        self, positions: Tensor, target_states: Tensor, context: CacheContext
    ) -> None:
        """Store each layer's entries for tokens that the target has processed.

        ``target_states`` are the packed ``[tokens, ...]`` hidden states it returned.
        """
        states = self._split_states(target_states)
        rotary = self._rotary(positions)
        for index, (layer, cache) in enumerate(zip(self.layers, self._caches)):
            mixed = self._mix_states(states, index, layer.dflare_norm)
            layer.self_attn.store_context(mixed, rotary, cache, context)

    def draft_block(
        self,
        last_tokens: Tensor,
        positions: Tensor,
        target_states: Tensor,
        context: CacheContext,
    ) -> tuple[Tensor, Tensor]:
        """Return what :meth:`step` needs for each of a block's ``block_size - 1`` drafts.

        ``last_tokens`` are the ``[requests]`` newest tokens, and ``target_states`` the
        rows of the tokens before them. ``positions`` and ``context`` cover whole
        blocks. Returns ``[requests, drafts, vocab]`` logits before correction, and
        the recurrent network's ``[requests, drafts, ...]`` inputs that do not depend
        on earlier drafts.
        """
        blocks = self.mask_embed.repeat(len(last_tokens), self.block_size, 1)
        blocks[:, 0] = self._embed_tokens[0](last_tokens)
        x = blocks.flatten(0, 1)
        rotary = self._rotary(positions)
        for layer, cache in zip(self.layers, self._caches):
            x = layer(x, rotary, cache, context)
        # The first position only provides the newest token.
        hidden = self.norm(x).view_as(blocks)[:, 1:]

        head = self.markov_head
        mixed = self._mix_states(
            self._split_states(target_states), -1, head.dflare_norm
        )
        inputs = torch.cat((hidden, mixed[:, None].expand_as(hidden)), dim=-1)
        rank = head.markov_w1.embedding_dim
        gates = F.linear(inputs, head.rnn_proj.weight[:, 2 * rank :]).float()
        return self._output_head[0](hidden), gates + head.rnn_proj.bias.float()

    def initial_state(self, num_requests: int) -> Tensor:
        """Return the recurrent network's ``[requests, rank]`` state before a block."""
        weight = self.markov_head.markov_w1.weight
        return weight.new_zeros(num_requests, weight.shape[1])

    def step(
        self, state: Tensor, previous: Tensor, logits: Tensor, gates: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return the next state, and the final ``[requests, vocab]`` logits.

        ``previous`` are the tokens before the predicted ones. ``logits`` and ``gates``
        are one position of :meth:`draft_block`'s results.
        """
        head = self.markov_head
        inputs = torch.cat((state, head.markov_w1(previous)), dim=-1)
        rank = state.shape[1]
        gates = gates + F.linear(inputs, head.rnn_proj.weight[:, : 2 * rank]).float()
        keep, update, output = gates.chunk(3, dim=-1)
        next_state = torch.lerp(update.tanh(), state.float(), keep.sigmoid())
        correction = F.linear(output.tanh().to(state.dtype), *self._correction)
        capped = torch.tanh((logits + correction).float() / self._softcap)
        return next_state.to(state.dtype), capped * self._softcap


def _return_inner_states(
    decoder: PreTrainedModel, layer_ids: Sequence[int], dtype: torch.dtype
) -> None:
    """Make ``decoder`` return the inputs of some layers in front of its output.

    ``layer_ids`` count every run of a layer, so looped ones several times. The last
    one is their total number, and stands for the output itself.
    """
    config = decoder.config
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    num_layers, num_looped = config.num_hidden_layers, end - start
    extra_runs = (config.loop_num_passes - 1) * num_looped
    if (
        list(layer_ids) != sorted(set(layer_ids))
        or layer_ids[0] < 0
        or layer_ids[-1] != num_layers + extra_runs
    ):
        raise ValueError(f"the drafting head reads unknown layers {layer_ids}")

    # Cache layers are numbered differently: first every layer once, then the later
    # passes. HF tells looped layers how far their cache layer is from the first.
    wanted: dict[int, int] = {}
    for run in layer_ids[:-1]:
        if run < end:
            wanted[run] = run
        elif run < end + extra_runs:
            wanted[num_layers + run - end] = run
        else:
            wanted[run - extra_runs] = run
    # Only filled during a forward.
    states: dict[int, Tensor] = {}

    def keep_input(
        forward: Any, index: int, hidden_states: Tensor, *args: Any, **kwargs: Any
    ) -> Tensor:
        run = wanted.get(index + kwargs.get("cache_offset", 0))
        if run is not None:
            states[run] = hidden_states
        return forward(hidden_states, *args, **kwargs)

    def append_output(forward: Any, hidden_states: Tensor) -> Tensor:
        output = forward(hidden_states).to(dtype)
        inner = [states.pop(run) for run in layer_ids[:-1]]
        return torch.cat((*inner, output), dim=-1)

    for index, block in enumerate(decoder.layers):
        block.forward = partial(keep_input, block.forward, index)
    decoder.norm.forward = partial(append_output, decoder.norm.forward)
