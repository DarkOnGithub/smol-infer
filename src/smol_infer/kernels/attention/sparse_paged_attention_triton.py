"""Scoring of token groups, which no installed library does before SM90."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from smol_infer.telemetry import profiled

# Groups per program.
_BLOCK_GROUPS = 64


@triton.jit
def _score_kernel(
    query,
    index_cache,
    block_tables,
    tiles,
    scores,
    first_row,
    TABLE_WIDTH,
    GROUPS,
    scale,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BG: tl.constexpr,
):
    tile = tiles + 4 * tl.program_id(0)
    row = tl.load(tile).to(tl.int64) + tl.arange(0, BQ)
    row_mask = tl.arange(0, BQ) < tl.load(tile + 1)
    request = tl.load(tile + 2).to(tl.int64)
    group = tl.program_id(1).to(tl.int64) * BG + tl.arange(0, BG)
    # Later groups are unwritten, and their pages may not exist.
    group_mask = group < tl.load(tile + 3)

    last = group * GROUP_SIZE + GROUP_SIZE - 1
    page = block_tables + request * TABLE_WIDTH + last // BLOCK_SIZE
    slot = tl.load(page, mask=group_mask, other=0).to(tl.int64) * BLOCK_SIZE
    slot += last % BLOCK_SIZE
    dim = tl.arange(0, D)
    key = tl.load(
        index_cache + slot[:, None] * D + dim[None, :],
        mask=group_mask[:, None],
        other=0,
    )
    head = tl.arange(0, HEADS)
    block = tl.load(
        query
        + row[:, None, None] * HEADS * D
        + head[None, :, None] * D
        + dim[None, None, :],
        mask=row_mask[:, None, None],
        other=0,
    )
    products = tl.dot(tl.reshape(block, (BQ * HEADS, D)), tl.trans(key))
    products = tl.reshape(tl.maximum(products, 0.0), (BQ, HEADS, BG))
    score = tl.sum(products, axis=1) * scale
    # Many groups can score zero. Ranking those by position leaves no ties.
    rank = -(group + 1).to(tl.float32)
    score = tl.where(score > 0, score, rank[None, :])

    output = scores + (row - first_row)[:, None] * GROUPS + group[None, :]
    tl.store(output, score, mask=row_mask[:, None] & (group < GROUPS)[None, :])


@profiled("sparse_paged_attention.score_groups")
def score_groups(
    index_query: Tensor,
    index_cache: Tensor,
    block_tables: Tensor,
    tiles: Tensor,
    first_row: int,
    num_rows: int,
    num_groups: int,
    group_size: int,
    tile_rows: int,
) -> Tensor:
    """Return float32 ``[num_rows, num_groups]`` scores of rows from ``first_row``.

    Each row of ``tiles`` lists up to ``tile_rows`` queries of one request: their
    first row, their number, the request, and its number of complete groups. Scores
    past that number mean nothing. Zero scores become ``-(group + 1)``.

    ``index_query`` is a contiguous ``[tokens, heads, dim]``. Products of half
    precision inputs accumulate in float32. ``heads``, ``dim``, and ``tile_rows``
    are powers of two, with at least 16 query heads per tile.
    """
    _, heads, dim = index_query.shape
    scores = index_query.new_empty((num_rows, num_groups), dtype=torch.float32)
    _score_kernel[(tiles.shape[0], triton.cdiv(num_groups, _BLOCK_GROUPS))](
        index_query,
        index_cache,
        block_tables,
        tiles,
        scores,
        first_row,
        block_tables.shape[1],
        num_groups,
        dim**-0.5,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=index_cache.shape[1],
        HEADS=heads,
        D=dim,
        BQ=tile_rows,
        BG=_BLOCK_GROUPS,
        num_warps=4,
    )
    return scores
