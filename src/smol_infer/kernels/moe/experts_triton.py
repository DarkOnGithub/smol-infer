from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from smol_infer.kernels.moe.blocks import ExpertBlocks, group_by_expert
from smol_infer.kernels.moe.experts import ExpertWeight, GatedActivation
from smol_infer.kernels.quantized import (
    BlockFloatWeight,
    QuantizedStack,
    block_float_expert_linear,
    quantized_expert_linear,
    unpack_block_float,
    unpack_rows,
)
from smol_infer.kernels.quantized.linear_triton import MAX_SCRATCH_WEIGHTS
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

# Up to this many pairs of a token and an expert, few pairs share an expert, and
# reading weights takes longer than multiplying them.
_MAX_SINGLE_PAIRS = 64
# From this many pairs per expert on average, unpacking weights of so many bits once
# to scratch memory beats doing it for each block. The fewer bits, the more
# arithmetic a loaded byte costs. Tuned on an A100. An RTX 3070 only breaks even at
# 256 pairs, but such GPUs cannot hold the models that this is for.
_MIN_UNPACKED_PAIRS = {4: 64, 8: 256}
# The same for the integer weights of GGUF files. Bit planes, which hold what is above
# four bits, cost the most to unpack, and offsets less.
_MIN_UNPACKED_INTEGER_PAIRS = {"planes": 64, "offset": 128, "plain": 256}
# Blocks of unpacked weights only cost memory reads, so larger ones pay off.
_UNPACKED_BLOCK_SIZE = 64


@triton.jit
def _single_kernel(
    x,
    weight,
    experts,
    output,
    FAN_OUT,
    x_stride,
    ROWS,
    COLUMNS,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Multiply one pair, without the shared memory that tensor cores need.

    More programs can then wait for weights at once.
    """
    pair = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    row_mask = row < ROWS
    x_row = x + (pair // FAN_OUT) * x_stride
    matrix = weight + tl.load(experts + pair).to(tl.int64) * ROWS * COLUMNS
    sums = tl.zeros((BR, BC), dtype=tl.float32)
    for start in range(0, COLUMNS, BC):
        column = start + tl.arange(0, BC)
        column_mask = column < COLUMNS
        inputs = tl.load(x_row + column, mask=column_mask, other=0)
        weights = tl.load(
            matrix + row[:, None] * COLUMNS + column[None, :],
            mask=row_mask[:, None] & column_mask[None, :],
            other=0,
        )
        sums += weights.to(tl.float32) * inputs[None, :].to(tl.float32)
    result = tl.sum(sums, axis=1).to(output.dtype.element_ty)
    tl.store(output + pair * ROWS + row, result, mask=row_mask)


@triton.jit
def _block_kernel(
    x,
    weight,
    expert,
    order,
    first,
    count,
    output,
    FAN_OUT,
    x_stride,
    ROWS,
    COLUMNS,
    FIRST_EXPERT,
    NUM_EXPERTS,
    BP: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Multiply a block of pairs that share an expert, if ``weight`` has it.

    ``weight`` holds the matrices of ``NUM_EXPERTS`` experts from ``FIRST_EXPERT``.
    """
    block = tl.program_id(0)
    size = tl.load(count + block)
    matrix_index = tl.load(expert + block).to(tl.int64) - FIRST_EXPERT
    if (size == 0) | (matrix_index < 0) | (matrix_index >= NUM_EXPERTS):
        return
    index = tl.arange(0, BP)
    pair_mask = index < size
    pairs = order + tl.load(first + block) + index
    pair = tl.load(pairs, mask=pair_mask, other=0).to(tl.int64)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    row_mask = row < ROWS
    x_rows = x + (pair // FAN_OUT)[:, None] * x_stride
    matrix = weight + matrix_index * ROWS * COLUMNS
    sums = tl.zeros((BP, BR), dtype=tl.float32)
    for start in range(0, COLUMNS, BC):
        column = (start + tl.arange(0, BC))[None, :]
        column_mask = column < COLUMNS
        inputs = tl.load(
            x_rows + column, mask=pair_mask[:, None] & column_mask, other=0
        )
        weights = tl.load(
            matrix + row[:, None] * COLUMNS + column,
            mask=row_mask[:, None] & column_mask,
            other=0,
        )
        # Tensor cores would truncate float32 inputs. Other dtypes ignore this.
        sums = tl.dot(inputs, tl.trans(weights), sums, input_precision="ieee")
    tl.store(
        output + pair[:, None] * ROWS + row[None, :],
        sums.to(output.dtype.element_ty),
        mask=pair_mask[:, None] & row_mask[None, :],
    )


@triton.jit
def _sum_kernel(
    results,
    weights,
    output,
    token_stride,
    rank_stride,
    DIM,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Add up the weighted results of one token's experts."""
    token = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = column < DIM
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for rank in tl.static_range(TOP_K):
        result = results + (token * TOP_K + rank) * DIM + column
        weight = tl.load(weights + token * token_stride + rank * rank_stride)
        total += weight.to(tl.float32) * tl.load(result, mask=mask, other=0).to(
            tl.float32
        )
    tl.store(
        output + token * DIM + column, total.to(output.dtype.element_ty), mask=mask
    )


def _dense_expert_linear(
    x: Tensor, weight: Tensor, blocks: ExpertBlocks, fan_out: int
) -> Tensor:
    """Multiply pairs by the matrices of their experts.

    Pair ``p`` reads row ``p // fan_out`` of ``x``. Returns ``[pairs, rows]`` in
    the order of pairs.
    """
    pairs = x.shape[0] * fan_out
    _, rows, columns = weight.shape
    output = x.new_empty((pairs, rows))
    if blocks.size == 1:
        _single_kernel[(pairs, triton.cdiv(rows, 16))](
            x,
            weight,
            blocks.expert,
            output,
            fan_out,
            x.stride(0),
            rows,
            columns,
            BR=16,
            BC=64,
            num_warps=2,
            num_stages=2,
        )
        return output
    _multiply_blocks(x, weight, 0, blocks, output, fan_out)
    return output


def _multiply_blocks(
    x: Tensor,
    weight: Tensor,
    first_expert: int,
    blocks: ExpertBlocks,
    output: Tensor,
    fan_out: int,
) -> None:
    """Fill the rows of ``output`` whose experts ``weight`` has."""
    num_experts, rows, columns = weight.shape
    _block_kernel[(blocks.expert.shape[0], triton.cdiv(rows, 64))](
        x,
        weight,
        blocks.expert,
        blocks.order,
        blocks.first,
        blocks.count,
        output,
        fan_out,
        x.stride(0),
        rows,
        columns,
        first_expert,
        num_experts,
        BP=blocks.size,
        BR=64,
        BC=64,
        num_warps=4,
        num_stages=3,
    )


def _unpack_experts(
    weight: BlockFloatWeight | QuantizedStack,
    first: int,
    count: int,
    dtype: torch.dtype,
) -> Tensor:
    """Return the matrices of ``count`` experts from ``first``."""
    if isinstance(weight, BlockFloatWeight):
        return unpack_block_float(weight[first : first + count], dtype)
    _, rows, columns = weight.shape
    matrices = unpack_rows(weight.weight, first * rows, count * rows, dtype)
    return matrices.view(count, rows, columns)


def _unpacked_expert_linear(
    x: Tensor,
    weight: BlockFloatWeight | QuantizedStack,
    blocks: ExpertBlocks,
    fan_out: int,
) -> Tensor:
    """Unpack each expert once, as many at a time as fit in scratch memory.

    A launch skips the blocks of all other experts, because their number is only
    known on the device.
    """
    num_experts, rows, columns = weight.shape
    group = max(1, MAX_SCRATCH_WEIGHTS // (rows * columns))
    output = x.new_empty((x.shape[0] * fan_out, rows))
    for first in range(0, num_experts, group):
        count = min(group, num_experts - first)
        matrices = _unpack_experts(weight, first, count, x.dtype)
        _multiply_blocks(x, matrices, first, blocks, output, fan_out)
    return output


def _unpacks_once(weight: ExpertWeight, pairs: int) -> bool:
    if isinstance(weight, BlockFloatWeight):
        limit = _MIN_UNPACKED_PAIRS[weight.bits]
    elif isinstance(weight, QuantizedStack):
        packed = weight.weight
        if packed.planes is not None:
            limit = _MIN_UNPACKED_INTEGER_PAIRS["planes"]
        elif packed.offset is not None:
            limit = _MIN_UNPACKED_INTEGER_PAIRS["offset"]
        else:
            limit = _MIN_UNPACKED_INTEGER_PAIRS["plain"]
    else:
        return False
    return pairs >= limit * weight.shape[0]


def _expert_linear(
    x: Tensor, weight: ExpertWeight, blocks: ExpertBlocks, fan_out: int
) -> Tensor:
    if isinstance(weight, Tensor):
        return _dense_expert_linear(x, weight, blocks, fan_out)
    if _unpacks_once(weight, x.shape[0] * fan_out):
        return _unpacked_expert_linear(x, weight, blocks, fan_out)
    if isinstance(weight, QuantizedStack):
        return quantized_expert_linear(x, weight, blocks, fan_out)
    return block_float_expert_linear(x, weight, blocks, fan_out)


def _block_size(pairs: int, num_experts: int) -> int:
    if pairs <= _MAX_SINGLE_PAIRS:
        return 1
    # Larger blocks read weights less often, but are mostly padding if an expert
    # has few pairs. Even with many, 64 is no faster than 32.
    return 16 if pairs <= 16 * num_experts else 32


@register_kernel(
    name="moe_experts",
    variant="triton",
    backends={"cuda"},
    optimized_for={torch.bfloat16, torch.float16, torch.float32},
)
@profiled("moe_experts.triton")
def triton_moe_experts(
    hidden: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    activation: GatedActivation,
) -> Tensor:
    """Run all experts in two launches, grouping tokens by expert on the device.

    Takes and returns the same as the ``torch`` variant. Shapes depend only on
    those of the inputs, so device graphs can record this. Rows of ``hidden`` and
    dense weights must be contiguous.
    """
    tokens, dim = hidden.shape
    top_k = top_k_index.shape[1]
    num_experts = gate_up.shape[0]
    if _unpacks_once(gate_up, tokens * top_k):
        size = _UNPACKED_BLOCK_SIZE
    else:
        size = _block_size(tokens * top_k, num_experts)
    blocks = group_by_expert(top_k_index, num_experts, size)

    gate, up = _expert_linear(hidden, gate_up, blocks, top_k).chunk(2, dim=-1)
    results = _expert_linear(activation(gate, up), down, blocks, 1)

    output = hidden.new_empty((tokens, dim))
    _sum_kernel[(tokens, triton.cdiv(dim, 256))](
        results,
        top_k_weights,
        output,
        *top_k_weights.stride(),
        dim,
        TOP_K=top_k,
        BLOCK=256,
        num_warps=4,
    )
    return output
