from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields

import torch
from torch import Tensor

from smol_infer.kernels.attention.paged_attention import (
    PagedAttention,
    PagedAttentionSpec,
)
from smol_infer.kernels.attention.sparse_paged_attention import (
    SparsePagedAttention,
    SparsePagedAttentionSpec,
)
from smol_infer.kernels.attention.sparse_paged_attention_triton import score_groups
from smol_infer.kernels.registry import register_kernel, use_kernel
from smol_infer.telemetry import profiled

# Bounds the scores held at once to 256 MiB. Long prefills take several launches.
_MAX_SCORES = 1 << 26
# Queries per program when scoring: many for prefill, few for decode.
_PREFILL_ROWS = 32
_DECODE_ROWS = 4


class FlashInferSparsePagedAttention(SparsePagedAttention):
    """Select groups with FlashInfer's top-k and attend with its QSA kernel.

    The QSA kernel reads bfloat16 blocks in place, needs a ``head_dim`` of 256, and
    runs on SM80 to SM90. FlashInfer's own index kernels need later devices and
    FP8 keys, so a Triton kernel computes the scores.

    While no history exceeds the budget, queries see all of it. Dense paged
    attention then gives the same result, and its queries can share loads.
    """

    def __init__(self, spec: SparsePagedAttentionSpec) -> None:
        super().__init__(spec)
        self._dense_spec = PagedAttentionSpec(
            **{f.name: getattr(spec, f.name) for f in fields(PagedAttentionSpec)}
        )
        self._dense_executor: PagedAttention | None = None
        self._fixed_dense: PagedAttention | None = None
        self._is_dense = False
        # Tiles for the scoring kernel, and the tiles and rows of each launch.
        self._tiles: Tensor
        self._launches: list[tuple[slice, slice]] = []
        self._tile_rows = _PREFILL_ROWS

    def _fits_budget(self, seq_len: int) -> bool:
        groups = self.spec.groups
        return seq_len // groups.size <= groups.budget

    def _dense(self) -> PagedAttention:
        if self._fixed_dense is not None:
            return self._fixed_dense
        if self._dense_executor is None:
            create = use_kernel("paged_attention", "cuda", "flashinfer")
            self._dense_executor = create(self._dense_spec)
        return self._dense_executor

    def fixed_decode(
        self, batch_size: int, query_len: int, max_blocks: int
    ) -> SparsePagedAttention:
        # A recording must not switch kernels, so the longest history decides.
        is_dense = self._fits_budget(max_blocks * self.spec.block_size)
        dense = self._dense() if is_dense else None
        fixed = super().fixed_decode(batch_size, query_len, max_blocks)
        assert isinstance(fixed, FlashInferSparsePagedAttention)
        if dense is not None:
            fixed._fixed_dense = dense.fixed_decode(batch_size, query_len, max_blocks)
        return fixed

    @profiled("sparse_paged_attention.flashinfer.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        super().plan(block_tables, seq_lens, query_lens)
        if self._fixed_blocks is None:
            self._is_dense = self._fits_budget(max(seq_lens))
        else:
            self._is_dense = self._fixed_dense is not None
        if self._is_dense:
            self._dense().plan(block_tables, seq_lens, query_lens)
            return

        is_decode = max(query_lens) <= _DECODE_ROWS
        self._tile_rows = _DECODE_ROWS if is_decode else _PREFILL_ROWS
        max_rows = max(self._tile_rows, _MAX_SCORES // self.max_groups)
        tiles: list[tuple[int, int, int, int]] = []
        self._launches = []
        first_tile = first_row = row = 0
        for request, (seq_len, query_len) in enumerate(zip(seq_lens, query_lens)):
            for start in range(0, query_len, self._tile_rows):
                rows = min(self._tile_rows, query_len - start)
                if row + rows - first_row > max_rows:
                    self._launches.append(
                        (slice(first_tile, len(tiles)), slice(first_row, row))
                    )
                    first_tile, first_row = len(tiles), row
                tiles.append((row, rows, request, seq_len // self.spec.groups.size))
                row += rows
        self._launches.append((slice(first_tile, len(tiles)), slice(first_row, row)))
        self._tiles = self._upload("tiles", tiles)

    @profiled("sparse_paged_attention.flashinfer.run")
    def run(
        self,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        index_cache: Tensor,
    ) -> Tensor:
        if self._is_dense:
            attended = self._dense().run(query, key_cache, value_cache)
            return attended * torch.sigmoid(gate)

        # Importing FlashInfer takes seconds; only pay for it when it is used.
        import flashinfer

        # The kernels assume dense layouts; Hugging Face models pass transposes.
        query, gate = query.contiguous(), gate.contiguous()
        index_query = index_query.contiguous()
        output = torch.empty_like(query)
        for tiles, rows in self._launches:
            indices = self._select(index_query, index_cache, tiles, rows)
            flashinfer.qsa_sparse_paged_attention(
                query[rows],
                key_cache,
                value_cache,
                indices,
                self._tables,
                self._requests[rows],
                use_prefill_config=False,
                out=output[rows],
                output_gate=gate[rows],
                backend="default",
            )
        return output

    def _select(
        self, index_query: Tensor, index_cache: Tensor, tiles: slice, rows: slice
    ) -> Tensor:
        """Return the int32 tokens each query sees, as the QSA kernel reads them.

        Negative entries are unused. The last column bounds how many entries of its
        row the kernel has to look at.
        """
        import flashinfer
        from flashinfer.topk import TopKTieBreak, can_implement_filtered_topk

        size = self.spec.groups.size
        positions = self._positions[rows]
        scores = score_groups(
            index_query,
            index_cache,
            self._tables,
            self._tiles[tiles],
            rows.start,
            positions.shape[0],
            self.max_groups,
            size,
            self._tile_rows,
        )
        complete = (positions + 1) // size
        budget = min(self.spec.groups.budget, self.max_groups)
        # Scores of zero are already distinct. Devices with little shared memory,
        # such as SM86, cannot break the remaining ties, which are very unlikely.
        can_break_ties = can_implement_filtered_topk()
        groups = flashinfer.top_k_ragged_transform(
            scores,
            torch.zeros_like(complete),
            complete,
            budget,
            # Else the order of the selection, and so rounding, varies between runs.
            deterministic=True,
            tie_break=TopKTieBreak.SMALL if can_break_ties else TopKTieBreak.NONE,
        )
        # Missing groups are -1, so all of their tokens stay negative.
        offsets = torch.arange(size, device=scores.device, dtype=torch.int32)
        unfinished = complete[:, None] * size + offsets[:-1]
        unfinished = unfinished.masked_fill(unfinished > positions[:, None], -1)
        selected = (groups[:, :, None] * size + offsets).flatten(1)
        count = complete.clamp(max=budget) * size + size - 1
        return torch.cat((unfinished, selected, count[:, None]), dim=1)


@register_kernel(
    name="sparse_paged_attention",
    variant="flashinfer",
    backends={"cuda"},
    optimized_for={torch.bfloat16},
)
def flashinfer_sparse_paged_attention(
    spec: SparsePagedAttentionSpec,
) -> SparsePagedAttention:
    """Create the FlashInfer executor."""
    return FlashInferSparsePagedAttention(spec)
