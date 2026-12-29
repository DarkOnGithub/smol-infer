"""Attention to the token groups that an index scores highest, over paged caches."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from smol_infer.device import upload
from smol_infer.kernels.attention.paged_attention import PagedAttentionSpec
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

# Turns ``[tokens, index_dim]`` mean keys into the ones that queries are scored
# against. Further arguments are packed inputs with a row per token.
type PoolKeys = Callable[..., Tensor]


def _widen(x: Tensor) -> Tensor:
    """Convert to float32, or keep float64."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


@dataclass(frozen=True, slots=True)
class IndexGroups:
    """Consecutive tokens that are selected together, and how many groups to select."""

    size: int
    budget: int


@dataclass(frozen=True, slots=True, kw_only=True)
class SparsePagedAttentionSpec(PagedAttentionSpec):
    """A :class:`PagedAttentionSpec` whose queries see a selection of the history."""

    groups: IndexGroups


class SparsePagedAttention(ABC):
    """Causal attention from packed queries to the best groups of their history.

    A request's tokens form groups of ``groups.size``. Of the groups that end at or
    before its own token, a query sees the ``groups.budget`` with the highest scores.
    It also sees the unfinished group it is in, if any, up to its own token. A score
    is the sum over index heads of ``relu(index_query @ pooled_key)``. Equal scores
    prefer the earlier group, so that selections do not depend on how requests are
    batched or divided into forwards.

    The index cache has one ``[index_dim]`` entry per token: its raw index key,
    except that the last token of a group stores the group's pooled key. Nothing
    needs that token's raw key once the group is complete. Every entry thus depends
    on its own and earlier tokens only, like keys and values, so requests can be
    shortened and can share blocks.

    Use it like :class:`PagedAttention`: :meth:`plan` once per forward, then
    :meth:`write_index` and :meth:`run` for each layer.
    """

    # Queries are scored against all groups up to ``max_blocks``.
    pads_histories = True

    # Physical blocks as ``[requests, max_blocks]``, and each query's request and
    # position, all int32. Set by :meth:`plan`.
    _tables: Tensor
    _requests: Tensor
    _positions: Tensor

    def __init__(self, spec: SparsePagedAttentionSpec) -> None:
        self.spec = spec
        self._query_lens: list[int] = []
        # Blocks of the longest request, to which the others are padded.
        self._max_blocks = 0
        # Fixed executors have a limit instead, and tensors that plans overwrite.
        self._fixed_blocks: int | None = None
        self._fixed_tensors: dict[str, Tensor] = {}

    def _upload(self, name: str, values: Sequence[object]) -> Tensor:
        device = self.spec.device
        if self._fixed_blocks is None:
            return upload(values, device, torch.int32)
        old = self._fixed_tensors.get(name)
        tensor = upload(values, device, torch.int32, out=old)
        self._fixed_tensors[name] = tensor
        return tensor

    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        """Take the same arguments as :meth:`PagedAttention.plan`."""
        size = self.spec.block_size
        width = self._fixed_blocks
        if width is None:
            width = (max(seq_lens) + size - 1) // size
        self._max_blocks = width
        self._query_lens = list(query_lens)
        tables = [
            [*blocks[:width], *[0] * (width - len(blocks))] for blocks in block_tables
        ]
        requests = [
            index for index, length in enumerate(query_lens) for _ in range(length)
        ]
        positions = [
            position
            for seq_len, length in zip(seq_lens, query_lens)
            for position in range(seq_len - length, seq_len)
        ]
        self._tables = self._upload("tables", tables)
        self._requests = self._upload("requests", requests)
        self._positions = self._upload("positions", positions)

    @property
    def max_groups(self) -> int:
        """Most complete groups that any request can have."""
        return self._max_blocks * self.spec.block_size // self.spec.groups.size

    def _slots(self, requests: Tensor, positions: Tensor) -> Tensor:
        """Return the physical slots of token positions within requests.

        Positions past a request's blocks give the slot of some other token.
        """
        size = self.spec.block_size
        blocks = (positions // size).clamp(max=self._max_blocks - 1)
        return self._tables[requests, blocks].long() * size + positions % size

    @profiled("sparse_paged_attention.write_index")
    def write_index(
        self, index_cache: Tensor, index_key: Tensor, pool: PoolKeys, *inputs: Tensor
    ) -> None:
        """Store the raw ``[tokens, index_dim]`` keys, and pool completed groups.

        ``pool(means, *inputs)`` gets the mean raw key of each token's group, in the
        cache's dtype. Only its results for tokens that complete a group are used.
        """
        size = self.spec.groups.size
        slots = index_cache.view(-1, index_cache.shape[-1])
        own = self._slots(self._requests, self._positions)
        slots.index_copy_(0, own, index_key)

        # Which tokens complete a group changes with every decode step, so shapes
        # must not depend on it. Groups are few compared to a layer's other work.
        in_group = self._positions % size
        offsets = torch.arange(size, device=own.device, dtype=torch.int32)
        group = (self._positions - in_group)[:, None] + offsets
        members = slots[self._slots(self._requests[:, None], group)]
        pooled = pool(_widen(members).mean(dim=1).to(index_key.dtype), *inputs)
        completes = (in_group == size - 1)[:, None]
        slots.index_copy_(0, own, torch.where(completes, pooled, index_key))

    @abstractmethod
    def run(
        self,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        index_cache: Tensor,
    ) -> Tensor:
        """Return the attention output times ``sigmoid(gate)``.

        ``query`` and ``gate`` are packed ``[tokens, heads, dim]`` and
        ``index_query`` is ``[tokens, index_heads, index_dim]``. The caches must
        already contain the queried tokens.
        """

    def fixed_decode(
        self, batch_size: int, query_len: int, max_blocks: int
    ) -> SparsePagedAttention:
        """Return an executor to record, as :meth:`PagedAttention.fixed_decode` does."""
        fixed = copy(self)
        fixed._fixed_blocks = max_blocks
        fixed._fixed_tensors = {}
        return fixed


class SDPASparsePagedAttention(SparsePagedAttention):
    """Reference that masks full attention, request by request."""

    @profiled("sparse_paged_attention.sdpa.run")
    def run(
        self,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        index_cache: Tensor,
    ) -> Tensor:
        outputs = []
        for request, packed in enumerate(
            zip(
                query.split(self._query_lens),
                index_query.split(self._query_lens),
                self._positions.split(self._query_lens),
            )
        ):
            request_query, request_index_query, positions = packed
            tokens = torch.arange(
                self._max_blocks * self.spec.block_size, device=query.device
            )
            slots = self._slots(torch.full_like(tokens, request), tokens)
            # Unwritten slots may hold NaN, which no mask would keep out.
            unwritten = tokens > positions[-1]
            mask = self._select(
                request_index_query, positions, tokens, slots, unwritten, index_cache
            )
            keys, values = (
                cache.flatten(0, 1)[slots]
                .masked_fill_(unwritten[:, None, None], 0)
                .transpose(0, 1)
                .unsqueeze(0)
                for cache in (key_cache, value_cache)
            )
            attended = F.scaled_dot_product_attention(
                request_query.transpose(0, 1).unsqueeze(0),
                keys,
                values,
                attn_mask=mask,
                scale=self.spec.scale,
                enable_gqa=self.spec.num_heads != self.spec.num_kv_heads,
            )
            outputs.append(attended.squeeze(0).transpose(0, 1))
        return torch.cat(outputs) * torch.sigmoid(gate)

    def _select(
        self,
        index_query: Tensor,
        positions: Tensor,
        tokens: Tensor,
        slots: Tensor,
        unwritten: Tensor,
        index_cache: Tensor,
    ) -> Tensor:
        """Return which ``tokens`` each query sees, as ``[queries, tokens]``."""
        size = self.spec.groups.size
        token_group = tokens // size
        complete = ((positions + 1) // size)[:, None]
        visible = (token_group == complete) & (tokens <= positions[:, None])
        if self.max_groups == 0:
            return visible
        ends = slice(size - 1, self.max_groups * size, size)
        pooled = index_cache.flatten(0, 1)[slots[ends]]
        pooled = _widen(pooled.masked_fill(unwritten[ends, None], 0))
        products = _widen(index_query).transpose(0, 1) @ pooled.T
        scores = products.relu().sum(dim=0) / math.sqrt(pooled.shape[-1])

        groups = torch.arange(self.max_groups, device=tokens.device)
        scores = scores.masked_fill(groups >= complete, -torch.inf)
        best = scores.sort(dim=-1, descending=True, stable=True)
        budget = self.spec.groups.budget
        chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(
            1, best.indices[:, :budget], best.values[:, :budget] > -torch.inf
        )
        # Tokens after the last whole group of the blocks belong to none.
        chosen = F.pad(chosen, (0, 1))
        return visible | chosen[:, token_group]


@register_kernel(
    name="sparse_paged_attention", backends={"cpu", "cuda"}, variant="sdpa"
)
def sdpa_sparse_paged_attention(spec: SparsePagedAttentionSpec) -> SparsePagedAttention:
    """Create the SDPA reference executor."""
    return SDPASparsePagedAttention(spec)
