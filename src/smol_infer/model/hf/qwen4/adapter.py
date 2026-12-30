"""Qwen4 text models: sparse attention, linear attention, and n-gram embeddings."""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Callable
from types import MethodType
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.cache_utils import CacheLayerMixin

# Registers its kernels.
import smol_infer.kernels.gating  # noqa: F401
from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.components.rotary import apply_rotary
from smol_infer.engine.cache.context import States
from smol_infer.kernels import use_kernel
from smol_infer.kernels.attention import IndexGroups
from smol_infer.model.hf.adapter.attention import PagedLayer
from smol_infer.model.hf.adapter.families import AdaptedDecoder
from smol_infer.model.hf.adapter.layer import EngineLayer
from smol_infer.model.hf.qwen35.gated_delta import GatedDeltaLayer


# Hugging Face's modules have untyped attributes, hence ``Any`` for them below.
def adapt(decoder: Any) -> AdaptedDecoder:
    """Prepare a ``Qwen4MoeTextModel``, or the dense ``Qwen4TextModel``.

    Text tokens have equal temporal and spatial positions, so the rotary embedding of
    a pack follows from each request's own positions. The masks that Hugging Face
    builds span the whole pack, but nothing reads them after this.

    The decoder then returns all residual streams, ``[..., hc_count * hidden_size]``,
    which the MTP head continues from. Mixing them into one is left to the output
    head, which most prompt tokens do not need.
    """
    cache_layers: list[Any] = []
    engine_layers: list[EngineLayer] = []
    for block in decoder.layers:
        layer: SparseAttentionLayer | GatedDeltaLayer
        if block.layer_type == "linear_attention":
            mixer = block.linear_attn
            if mixer.activation != "silu":
                raise ValueError("Qwen4 is only supported with SiLU activations")
            # Qwen3.5's block, but Hugging Face does not name it so because its norm
            # can have a sigmoid gate. The layer keeps the block's own norm.
            layer = GatedDeltaLayer(mixer)
            _fuse_gated_norm(mixer.norm)
        else:
            layer = SparseAttentionLayer(block.self_attn)
        cache_layers.append(layer)
        engine_layers.append(layer)
        if getattr(block, "ple", None) is not None:
            device = decoder.embed_tokens.weight.device
            engine_layers += _adapt_ngrams(block.ple, device)
        if hasattr(block.mlp, "experts"):
            use_expert_kernel(block.mlp.experts)
        _fuse_residuals(block)
    _add_group_rotary(decoder.rotary_emb, decoder.config.indexer_compress_ratio)
    mixer = decoder.hyper_connection_mixer
    _fuse_mixer(mixer)
    decoder.hyper_connection_mixer = nn.Identity()
    return AdaptedDecoder(cache_layers, engine_layers, split_hidden=mixer)


def adapt_mtp(mtp: Any) -> AdaptedDecoder:
    """Prepare the ``MtpModel`` of a decoder that :func:`adapt` prepares.

    Like the decoder, the head then returns all residual streams. Those of one draft
    are the previous hidden states of the next, and ``split_hidden`` mixes them for
    the output head. Hugging Face only returns the mixed ones, because it never
    drafts more than one token per layer.
    """
    if len(mtp.layers) != 1:
        raise ValueError("only Qwen4 MTP heads with one layer are supported")
    layer = mtp.layers[0]
    # One norm spans all streams, unlike those within layers. vLLM and SGLang agree
    # on this, but Hugging Face normalizes each stream by itself.
    layer.hnorm.group_size = None
    attention = SparseAttentionLayer(layer.mtp_block.self_attn)
    use_expert_kernel(layer.mtp_block.mlp.experts)
    _fuse_residuals(layer.mtp_block)
    mixer = layer.hyper_connection_mixer
    _fuse_mixer(mixer)
    layer.hyper_connection_mixer = nn.Identity()
    return AdaptedDecoder([attention], [attention], split_hidden=mixer)


def use_expert_kernel(experts: Any) -> None:
    """Run ``experts`` through our kernel, which also accepts quantized weights."""
    experts.forward = MethodType(_run_experts, experts)


def _run_experts(
    module: Any, hidden: Tensor, top_k_index: Tensor, top_k_weights: Tensor
) -> Tensor:
    kernel = use_kernel("moe_experts", hidden.device.type, dtype=hidden.dtype)
    return kernel(
        hidden,
        top_k_index,
        top_k_weights,
        module.gate_up_proj,
        module.down_proj,
        lambda gate, up: module.act_fn(gate) * up,
    )


def _add_group_rotary(rotary: nn.Module, group_size: int) -> None:
    """Also return the rotary embedding at the start of each token's index group.

    That token may belong to an earlier forward. Attention layers get the result as
    their ``position_embeddings``: ``(cos, sin, group_cos, group_sin)``.
    """
    original = rotary.forward

    def forward(x: Tensor, position_ids: Tensor) -> tuple[Tensor, ...]:
        starts = position_ids - position_ids % group_size
        return (*original(x, position_ids), *original(x, starts))

    rotary.forward = forward


def _fuse_norm(module: Any) -> None:
    """Run a norm, whose weight is stored minus one, in a single launch."""
    wide = torch.promote_types(module.weight.dtype, torch.float32)
    scale = 1.0 + module.weight.to(wide)
    if module.group_size is not None:
        scale = scale.view(-1, module.group_size)

    def forward(x: Tensor) -> Tensor:
        kernel = use_kernel("rms_norm", x.device.type, dtype=x.dtype)
        return kernel(x, scale, module.eps)

    module.forward = forward


def _fuse_gated_norm(module: Any) -> None:
    """Do the same for the norm after the delta rule and the gate it applies."""
    if module.activation != "sigmoid":
        return

    def forward(x: Tensor, gate: Tensor) -> Tensor:
        kernel = use_kernel("rms_norm", x.device.type, dtype=x.dtype)
        return kernel(x, module.weight, module.variance_epsilon, gate)

    module.forward = forward


def _fuse_mixer(module: Any) -> None:
    """Combine the residual streams into a layer's input with fewer passes."""
    _fuse_norm(module.hc_norm)
    module.forward = MethodType(_mix_streams, module)


def _mix_streams(module: Any, streams: Tensor) -> Any:
    count = module.hc_count
    normed = module.hc_norm(streams)
    gate = F.silu(module.input_mix_weight_down(normed) / count)
    gate = module.input_mix_weight_up(gate)
    kernel = use_kernel("mix_streams", streams.device.type, dtype=streams.dtype)
    mixed = kernel(normed.flatten(0, -2), gate.flatten(0, -2), count)
    mixed = mixed.view(*streams.shape[:-1], -1)
    if module.block_inject_weight is None:
        return mixed
    return mixed, streams, 2 * torch.sigmoid(module.block_inject_weight(normed) / count)


def _fuse_residuals(block: Any) -> None:
    """Run a decoder layer with fewer passes over its residual streams.

    They are several times wider than anything else in the layer.
    """
    _fuse_mixer(block.attn_hyper_connection)
    _fuse_mixer(block.mlp_hyper_connection)
    ple = getattr(block, "ple", None)
    if ple is not None:
        for norm in (ple.norm_key, ple.norm_query, ple.norm_conv):
            _fuse_norm(norm)
    block.forward = MethodType(_run_block, block)


def _run_block(
    module: Any,
    hidden_states: Tensor,
    position_embeddings: tuple[Tensor, ...],
    attention_mask: Tensor | None = None,
    conv_mask: Tensor | None = None,
    cache: Any = None,
    ple_input_ids: Tensor | None = None,
    **kwargs: Any,
) -> Tensor:
    # Masks span the whole pack, and nothing here reads them.
    streams = hidden_states
    if getattr(module, "ple", None) is not None:
        streams = streams + module.ple(streams, ple_input_ids, cache, **kwargs)
    mixed, streams, weights = module.attn_hyper_connection(streams)
    if module.layer_type == "linear_attention":
        output = module.linear_attn(mixed, cache=cache, **kwargs)
    else:
        output, _ = module.self_attn(mixed, position_embeddings, cache=cache, **kwargs)
    streams = _add_to_streams(streams, output, weights)
    mixed, streams, weights = module.mlp_hyper_connection(streams)
    return _add_to_streams(streams, module.mlp(mixed), weights)


def _add_to_streams(streams: Tensor, output: Tensor, weights: Tensor) -> Tensor:
    """Add a layer's output to each stream, times the token's weight for it."""
    split = streams.unflatten(-1, (weights.shape[-1], -1))
    return split.addcmul(output.unsqueeze(-2), weights.unsqueeze(-1)).flatten(-2)


class SparseAttentionLayer(PagedLayer):
    """Cache of a sparse attention block, whose forward it replaces.

    Hugging Face caches pooled index keys and an unfinished group next to keys and
    values. We store an index key per token instead, see
    :class:`SparsePagedAttention`.
    """

    def __init__(self, module: Any) -> None:
        CacheLayerMixin.__init__(self)
        indexer = module.indexer
        self._module = module
        self._groups = IndexGroups(
            size=indexer.compress_ratio,
            budget=indexer.token_budget // indexer.compress_ratio,
        )
        # Projections may be quantized, but norms never are.
        dtype = module.k_norm.weight.dtype
        entry = (module.config.num_key_value_heads, module.head_dim)
        self.spec = CacheSpec(
            tensors=(
                TensorSpec("key", entry, dtype),
                TensorSpec("value", entry, dtype),
                TensorSpec("index_key", (indexer.index_head_dim,), dtype),
            ),
            retention=CacheRetention.FULL,
        )
        for norm in (
            module.q_norm,
            module.k_norm,
            indexer.q_layernorm,
            indexer.k_layernorm,
        ):
            _fuse_norm(norm)
        module.forward = self._attend

    def _attend(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, ...],
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        module, indexer = self._module, self._module.indexer
        packed = hidden_states[0]
        # Hugging Face repeats the frequencies for both halves of the rotated part.
        half = position_embeddings[0].shape[-1] // 2
        cos, sin, group_cos, group_sin = (
            x[0, :, None, :half] for x in position_embeddings
        )

        query_gate = module.q_proj(packed).unflatten(-1, (-1, 2 * module.head_dim))
        query, gate = query_gate.chunk(2, dim=-1)
        key = module.k_proj(packed).unflatten(-1, (-1, module.head_dim))
        value = module.v_proj(packed).unflatten(-1, (-1, module.head_dim))

        index_heads = indexer.index_qk_proj(packed)
        index_heads = index_heads.unflatten(-1, (-1, indexer.index_head_dim))
        # The last head holds the index key.
        index_query, index_key = index_heads[:, :-1], index_heads[:, -1]

        def pool(means: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
            pooled = indexer.k_layernorm(means)
            return apply_rotary(pooled[:, None], (cos, sin))[:, 0]

        attended = self.context.attend_sparse(
            self,
            self._groups,
            pool,
            apply_rotary(module.q_norm(query), (cos, sin)),
            apply_rotary(module.k_norm(key), (cos, sin)),
            value,
            gate,
            apply_rotary(indexer.q_layernorm(index_query), (cos, sin)),
            index_key,
            group_cos,
            group_sin,
        )
        return module.o_proj(attended.flatten(1)).unsqueeze(0), None


class WindowLayer(EngineLayer):
    """Give a function each request's inputs together with the ``length`` before.

    ``apply`` maps ``[rows, length + time, *shape]`` inputs to ``[rows, time, ...]``.
    Inputs before a request's first are zero.
    """

    def __init__(
        self,
        length: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        apply: Callable[[Tensor], Tensor],
    ) -> None:
        self._length = length
        self._apply = apply
        self.spec = CacheSpec(
            tensors=(TensorSpec("window", (length, *shape), dtype),),
            retention=CacheRetention.RECURRENT,
        )

    def run(self, packed: Tensor) -> Tensor:
        return self.context.run_recurrent(self, self._step, packed, decode=self._decode)

    def _step(self, states: States, inputs: Tensor) -> tuple[Tensor, States]:
        history = torch.cat((states[0], inputs), dim=1)
        return self._apply(history), (history[:, inputs.shape[1] :],)

    def _decode(
        self,
        states: States,
        read_slots: Tensor,
        write_slots: Tensor,
        lengths: Tensor,
        inputs: Tensor,
    ) -> Tensor:
        (windows,) = states
        history = torch.cat((windows.index_select(0, read_slots), inputs), dim=1)
        if inputs.shape[1] == 1:
            last_inputs = history[:, 1:]
        else:
            device = lengths.device
            rows = torch.arange(lengths.shape[0], device=device)[:, None]
            last = lengths[:, None] + torch.arange(self._length, device=device)
            last_inputs = history[rows, last]
        windows.index_copy_(0, write_slots, last_inputs)
        return self._apply(history)


def _adapt_ngrams(ple: Any, device: torch.device) -> list[EngineLayer]:
    """Keep the tokens and convolution inputs of requests in a pack apart."""
    embedding, conv = ple.ple_embedding, ple.conv1d
    table = NGramTable(embedding, device, conv.weight.dtype)
    tokens = WindowLayer(embedding.context_len, (), torch.long, table.embed)

    def convolve(history: Tensor) -> Tensor:
        mixed = F.conv1d(
            history.transpose(1, 2),
            conv.weight,
            groups=conv.groups,
            dilation=conv.dilation,
        )
        return F.silu(mixed).transpose(1, 2)

    inputs = WindowLayer(
        ple.short_conv_state_len, (conv.in_channels,), conv.weight.dtype, convolve
    )

    def embed(input_ids: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        # Hugging Face puts EOS before a request, and the cache puts zeros.
        return tokens.run(input_ids[0] - embedding.eos_token_id).unsqueeze(0)

    def short_conv(hidden_states: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        return inputs.run(hidden_states[0]).unsqueeze(0)

    embedding.forward = embed
    ple._short_conv = short_conv
    return [tokens, inputs]


class NGramTable:
    """Look up the hashed n-grams that end at each token.

    The table can be larger than the rest of the model, so it may stay in host
    memory. Kernels on ``device`` then read the rows they need from there. The host
    does not take part, so lookups neither wait for it nor prevent device graphs.
    """

    def __init__(self, module: Any, device: torch.device, dtype: torch.dtype) -> None:
        """Serve ``module``'s table. Scaled FP8 rows are rounded once, to ``dtype``."""
        self._module = module
        self._output_dtype = dtype
        embedding = module.ngram_embedding
        weight = embedding.weight
        self._dtype = weight.dtype
        # Only FP8 tables have a scale.
        scale = getattr(embedding, "weight_scale", None)
        self._scale = None if scale is None else scale.to(device)
        if weight.device.type == "cpu" and device.type == "cuda":
            weight = map_to_device(weight, device)
        # Copying eight bytes at a time takes far fewer reads over PCIe.
        self._rows = weight.view(torch.long)

    def embed(self, history: Tensor) -> Tensor:
        """Return ``[rows, time, dim]`` features.

        ``history`` is ``[rows, context + time]`` token IDs minus the EOS ID.
        """
        module = self._module
        size = module.ngram_size
        time = history.shape[1] - (size - 1)
        # Tokens at or before the last EOS ahead of a token count as EOS, zero here.
        token = previous = history[:, size - 1 :]
        multipliers = module.layer_multipliers
        mixed = (token + module.eos_token_id) * multipliers[0]
        hashes = []
        for shift in range(1, size):
            start = size - 1 - shift
            shifted = history[:, start : start + time]
            if shift > 1:
                shifted = torch.where(previous == 0, 0, shifted)
            previous = shifted
            mixed = mixed ^ ((shifted + module.eos_token_id) * multipliers[shift])
            hashes.append(mixed)
        heads = (size - 1, module.heads_per_ngram)
        rows = torch.stack(hashes, dim=-1).unsqueeze(-1)
        rows = rows % module.ngram_heads_vocab_sizes.view(heads)
        rows = rows + module.ngram_heads_offsets.view(heads)
        features = self._rows.index_select(0, rows.flatten()).view(self._dtype)
        if self._scale is not None:
            features = (features.float() * self._scale).to(self._output_dtype)
        return features.view(*token.shape, -1)


def map_to_device(host: Tensor, device: torch.device) -> Tensor:
    """Return a view of a contiguous CPU tensor that CUDA kernels can read.

    Pins the memory in place, since pinned copies would round up to a power of two.
    The view is valid for as long as ``host`` exists.
    """
    address = host.data_ptr()
    if not host.is_pinned():
        runtime = torch.cuda.cudart()
        torch.cuda.check_error(runtime.cudaHostRegister(address, host.nbytes, 0))
        unpin = weakref.finalize(host, runtime.cudaHostUnregister, address)
        # The driver may be gone by then, and unpins everything anyway.
        unpin.atexit = False
    # Memory pinned in place has another address on the device.
    pointer = ctypes.c_uint64()
    error = ctypes.CDLL("libcuda.so.1").cuMemHostGetDevicePointer_v2(
        ctypes.byref(pointer), ctypes.c_void_p(address), 0
    )
    if error:
        raise RuntimeError(f"Cannot map host memory to {device}: CUDA error {error}")
    storage = torch._C._construct_storage_from_data_pointer(
        pointer.value, device, host.nbytes
    )
    view = torch.empty(0, dtype=host.dtype, device=device)
    return view.set_(storage, 0, host.shape, host.stride())
