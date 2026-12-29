from __future__ import annotations

from typing import TYPE_CHECKING

import triton
import triton.language as tl
from torch import Tensor

from smol_infer.kernels.quantized.linear_triton import _unpack_group
from smol_infer.kernels.quantized.weight import GROUP, QuantizedStack
from smol_infer.telemetry import profiled

if TYPE_CHECKING:
    from smol_infer.kernels.moe.blocks import ExpertBlocks

_BLOCK_ROWS = 32


@triton.jit
def _expert_kernel(
    x,
    codes,
    planes,
    scale,
    offset,
    output,
    expert,
    order,
    first,
    count,
    EXPERT_ROWS,
    ROWS,
    CHUNKS,
    x_stride,
    BITS: tl.constexpr,
    ZERO_POINT: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    FAN_OUT: tl.constexpr,
    BP: tl.constexpr,
    BR: tl.constexpr,
):
    """Multiply one block of pairs, which share an expert, by a block of its rows.

    A pair is a row of the output. It reads row ``pair // FAN_OUT`` of ``x``.
    """
    G: tl.constexpr = 32
    block = tl.program_id(0).to(tl.int64)
    index = tl.arange(0, BP)
    if BP == 1:
        # Blocks of one are the pairs in order.
        pair = block + index
        pair_mask = index < 1
    else:
        size = tl.load(count + block)
        if size == 0:
            return
        pair_mask = index < size
        pair = tl.load(order + tl.load(first + block) + index, mask=pair_mask, other=0)
    x_row = pair // FAN_OUT

    own_row = tl.program_id(1).to(tl.int64) * BR + tl.arange(0, BR)
    # Repeating the last row is harmless, and cheaper than masking every load.
    own_row = tl.minimum(own_row, EXPERT_ROWS - 1)
    row = tl.load(expert + block).to(tl.int64) * EXPERT_ROWS + own_row
    column = tl.arange(0, G)[None, :]
    if BP == 1:
        # Without tensor cores, single pairs need no shared memory, so that more
        # programs can wait for loads at once.
        sums = tl.zeros((BR, G), dtype=tl.float32)
    else:
        sums = tl.zeros((BP, BR), dtype=tl.float32)
    for chunk in range(CHUNKS):
        nibbles = 0
        if BITS < 8:
            nibbles = tl.load(codes + (chunk * ROWS + row[:, None]) * G + column)
        for half in tl.static_range(2):
            group = 2 * chunk + half
            weight = _unpack_group(
                codes,
                nibbles,
                planes,
                scale,
                offset,
                group,
                half,
                row,
                column,
                ROWS,
                BITS,
                ZERO_POINT,
                SCALE_GROUP,
                HAS_OFFSET,
            )
            inputs = tl.load(
                x + x_row[:, None] * x_stride + group * G + column,
                mask=pair_mask[:, None],
                other=0,
            )
            if BP == 1:
                sums += weight * inputs.to(tl.float32)
            else:
                weight = weight.to(x.dtype.element_ty)
                # Only matters for float32, which defaults to TF32's precision.
                sums = tl.dot(inputs, tl.trans(weight), sums, input_precision="ieee")
    if BP == 1:
        result = tl.sum(sums, axis=1)[None, :]
    else:
        result = sums
    tl.store(
        output + pair[:, None] * EXPERT_ROWS + own_row[None, :],
        result.to(output.dtype.element_ty),
        mask=pair_mask[:, None],
    )


@profiled("quantized_expert_linear.triton")
def quantized_expert_linear(
    x: Tensor, stack: QuantizedStack, blocks: ExpertBlocks, fan_out: int
) -> Tensor:
    """Multiply rows of ``x`` by the matrices that ``blocks`` assigns to them.

    Pair ``p`` reads row ``p // fan_out`` of ``x``, whose rows must be contiguous.
    Returns ``[pairs, rows]`` in pair order and the dtype of ``x``. Weights are
    unpacked in registers, because a stack is too large to unpack in memory.
    """
    weight = stack.weight
    _, rows, columns = stack.shape
    pairs = x.shape[0] * fan_out
    block_rows = _BLOCK_ROWS if blocks.size <= 16 else 2 * _BLOCK_ROWS
    output = x.new_empty((pairs, rows))
    _expert_kernel[(blocks.expert.shape[0], triton.cdiv(rows, block_rows))](
        x,
        weight.codes,
        weight.planes,
        weight.scale,
        weight.offset,
        output,
        blocks.expert,
        blocks.order,
        blocks.first,
        blocks.count,
        rows,
        weight.rows,
        columns // (2 * GROUP),
        x.stride(0),
        BITS=weight.bits,
        ZERO_POINT=weight.zero_point,
        SCALE_GROUP=weight.scale_group,
        HAS_OFFSET=weight.offset is not None,
        FAN_OUT=fan_out,
        BP=blocks.size,
        BR=block_rows,
        num_warps=2,
        num_stages=2,
    )
    return output
