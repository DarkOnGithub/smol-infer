from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from smol_infer.kernels.quantized.weight import GROUP, QuantizedWeight
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

# Beyond this, unpacking for each block of tokens costs more than doing it once.
_MAX_DIRECT_TOKENS = 256
# Only vocabularies have this many rows.
_OUTPUT_HEAD_ROWS = 1 << 15
# Bounds the memory for unpacked weights. Only output heads are larger, and they
# rarely see more than one row per request.
MAX_SCRATCH_WEIGHTS = 1 << 27


@triton.jit
def _unpack_group(
    codes,
    pair,
    planes,
    scale,
    offset,
    group,
    half,
    row,
    column,
    ROWS,
    BITS: tl.constexpr,
    ZERO_POINT: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
):
    """Return float32 ``[row, 32]`` weights of one column group."""
    G: tl.constexpr = 32  # weight.GROUP
    group_row = group * ROWS + row
    if SCALE_GROUP == G:
        factor = tl.load(scale + group_row)[:, None]
    else:
        first = scale + 2 * group * ROWS + row
        left, right = tl.load(first), tl.load(first + ROWS)
        factor = tl.where(column < G // 2, left[:, None], right[:, None])
    factor = factor.to(tl.float32)
    shift = -ZERO_POINT * factor
    if HAS_OFFSET:
        shift += tl.load(offset + group_row)[:, None].to(tl.float32)
    # Triton compiles code after a return too, so both formats need a branch.
    if BITS == 8:
        code = tl.load(codes + group_row[:, None] * G + column).to(tl.float32)
    else:
        # Converting integers to floats is slow enough to limit decoding. Placing
        # the code in the upper mantissa bits of 1.0 gives 1 + code / LEVELS.
        LEVELS: tl.constexpr = 1 << BITS
        LOW: tl.constexpr = 23 - BITS
        bits = pair.to(tl.int32)
        bits = (bits << LOW if half == 0 else bits << (LOW - 4)) & (0xF << LOW)
        for plane in tl.static_range(BITS - 4):
            word = tl.load(planes + group_row * (BITS - 4) + plane)
            bits |= ((word[:, None] >> column) & 1) << (LOW + 4 + plane)
        code = (bits | 0x3F800000).to(tl.float32, bitcast=True)
        factor *= LEVELS
        shift -= factor
    return code * factor + shift


@triton.jit
def _decode_kernel(
    x,
    codes,
    planes,
    scale,
    offset,
    output,
    ROWS,
    CHUNKS_PER_PART,
    CHUNKS,
    BITS: tl.constexpr,
    ZERO_POINT: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    BR: tl.constexpr,
):
    """Multiply one token, which memory bandwidth limits rather than arithmetic.

    This needs no shared memory, unlike tensor cores, so that more programs can
    wait for loads at once.
    """
    G: tl.constexpr = 32
    row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    # Repeating the last row is harmless, and cheaper than masking every load.
    row = tl.minimum(row, ROWS - 1)
    part = tl.program_id(1).to(tl.int64)
    column = tl.arange(0, G)[None, :]
    sums = tl.zeros((BR, G), dtype=tl.float32)
    first = part * CHUNKS_PER_PART
    for chunk in range(first, min(first + CHUNKS_PER_PART, CHUNKS)):
        pair = 0
        if BITS < 8:
            pair = tl.load(codes + (chunk * ROWS + row[:, None]) * G + column)
        for half in tl.static_range(2):
            group = 2 * chunk + half
            weight = _unpack_group(
                codes,
                pair,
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
            sums += weight * tl.load(x + group * G + column).to(tl.float32)
    result = tl.sum(sums, axis=1).to(output.dtype.element_ty)
    tl.store(output + part * ROWS + row, result)


@triton.jit
def _add_parts_kernel(parts, output, SIZE, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < SIZE
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for part in tl.static_range(PARTS):
        total += tl.load(parts + part * SIZE + index, mask=mask, other=0)
    tl.store(output + index, total.to(output.dtype.element_ty), mask=mask)


@triton.jit
def _linear_kernel(
    x,
    codes,
    planes,
    scale,
    offset,
    output,
    TOKENS,
    ROWS,
    x_stride,
    output_stride,
    part_stride,
    CHUNKS_PER_PART,
    CHUNKS,
    BITS: tl.constexpr,
    ZERO_POINT: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    BT: tl.constexpr,
    BR: tl.constexpr,
):
    G: tl.constexpr = 32
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    token_mask = token < TOKENS
    row = tl.program_id(1).to(tl.int64) * BR + tl.arange(0, BR)
    row = tl.minimum(row, ROWS - 1)
    part = tl.program_id(2).to(tl.int64)
    column = tl.arange(0, G)[None, :]

    sums = tl.zeros((BT, BR), dtype=tl.float32)
    first = part * CHUNKS_PER_PART
    # A chunk is the pair of groups that share bytes.
    for chunk in range(first, min(first + CHUNKS_PER_PART, CHUNKS)):
        pair = 0
        if BITS < 8:
            pair = tl.load(codes + (chunk * ROWS + row[:, None]) * G + column)
        for half in tl.static_range(2):
            group = 2 * chunk + half
            weight = _unpack_group(
                codes,
                pair,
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
            block = tl.load(
                x + token[:, None] * x_stride + group * G + column,
                mask=token_mask[:, None],
                other=0,
            )
            weight = weight.to(x.dtype.element_ty)
            sums = tl.dot(block, tl.trans(weight), sums)

    tl.store(
        output + part * part_stride + token[:, None] * output_stride + row[None, :],
        sums.to(output.dtype.element_ty),
        mask=token_mask[:, None],
    )


@triton.jit
def _unpack_kernel(
    codes,
    planes,
    scale,
    offset,
    output,
    FIRST_ROW,
    COUNT,
    ROWS,
    COLUMNS,
    BITS: tl.constexpr,
    ZERO_POINT: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    BR: tl.constexpr,
):
    G: tl.constexpr = 32
    output_row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    output_row = tl.minimum(output_row, COUNT - 1)
    row = FIRST_ROW + output_row
    chunk = tl.program_id(1)
    column = tl.arange(0, G)[None, :]
    pair = 0
    if BITS < 8:
        pair = tl.load(codes + (chunk * ROWS + row[:, None]) * G + column)
    for half in tl.static_range(2):
        group = 2 * chunk + half
        weight = _unpack_group(
            codes,
            pair,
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
        target = output + output_row[:, None] * COLUMNS + group * G + column
        tl.store(target, weight.to(output.dtype.element_ty))


def unpack_rows(
    weight: QuantizedWeight, first: int, count: int, dtype: torch.dtype
) -> Tensor:
    """Return ``weight.dequantize(dtype)[first : first + count]``.

    Takes one pass over the memory, and none over the other rows.
    """
    columns = weight.columns
    output = weight.scale.new_empty((count, columns), dtype=dtype)
    _unpack_kernel[(triton.cdiv(count, 32), columns // (2 * GROUP))](
        weight.codes,
        weight.planes,
        weight.scale,
        weight.offset,
        output,
        first,
        count,
        weight.rows,
        columns,
        BITS=weight.bits,
        ZERO_POINT=weight.zero_point,
        SCALE_GROUP=weight.scale_group,
        HAS_OFFSET=weight.offset is not None,
        BR=32,
        num_warps=2,
    )
    return output


def _count_parts(programs: int, chunks: int, min_programs: int) -> int:
    """Split columns until there are enough programs, or too little work in each."""
    parts = 1
    while parts * programs < min_programs and chunks // parts >= 8 and parts < 16:
        parts *= 2
    return parts


def _allocate(x: Tensor, tokens: int, rows: int, parts: int) -> tuple[Tensor, Tensor]:
    """Return the tensor to write parts to, and the result, which may be the same."""
    result = x.new_empty((tokens, rows))
    if parts == 1:
        return result, result
    return x.new_empty((parts, tokens, rows), dtype=torch.float32), result


@register_kernel(
    name="quantized_linear",
    backends={"cuda"},
    variant="triton",
    optimized_for={torch.bfloat16, torch.float16},
)
@profiled("quantized_linear.triton")
def triton_quantized_linear(x: Tensor, weight: QuantizedWeight) -> Tensor:
    """Unpack weights in registers, or once to scratch memory for long forwards.

    Takes and returns the same as the ``torch`` variant. Each row of ``x`` must be
    contiguous.
    """
    tokens, rows = x.shape[0], weight.rows
    if tokens > _MAX_DIRECT_TOKENS and rows * weight.columns <= MAX_SCRATCH_WEIGHTS:
        return F.linear(x, unpack_rows(weight, 0, rows, x.dtype))
    chunks = weight.columns // (2 * GROUP)
    formats = {
        "BITS": weight.bits,
        "ZERO_POINT": weight.zero_point,
        "SCALE_GROUP": weight.scale_group,
        "HAS_OFFSET": weight.offset is not None,
    }
    tensors = (x, weight.codes, weight.planes, weight.scale, weight.offset)
    # Block sizes are the fastest we measured, or close to it, for matrices from
    # 1024 x 3584 to 9216 x 2560. Matrices with few rows also divide their columns
    # into parts, because few programs leave memory bandwidth unused.
    if tokens == 1:
        block_rows = 16 if rows >= 8192 else 32
        row_blocks = triton.cdiv(rows, block_rows)
        parts = _count_parts(row_blocks, chunks, min_programs=1024)
        output, result = _allocate(x, tokens, rows, parts)
        _decode_kernel[(row_blocks, parts)](
            *tensors,
            output,
            rows,
            triton.cdiv(chunks, parts),
            chunks,
            **formats,
            BR=block_rows,
            num_warps=2,
            num_stages=2,
        )
    else:
        block_tokens = min(max(triton.next_power_of_2(tokens), 16), 128)
        block_rows, num_warps, num_stages, min_programs = 32, 2, 2, 256
        if tokens <= 32 and rows >= _OUTPUT_HEAD_ROWS:
            block_rows, num_warps, num_stages = 64, 4, 1
        elif tokens <= 16:
            min_programs = 1024  # Still limited by bandwidth, like one token.
        elif tokens <= 32:
            block_rows, num_warps = 64, 4
        grid = (triton.cdiv(tokens, block_tokens), triton.cdiv(rows, block_rows))
        parts = _count_parts(grid[0] * grid[1], chunks, min_programs)
        output, result = _allocate(x, tokens, rows, parts)
        _linear_kernel[(*grid, parts)](
            *tensors,
            output,
            tokens,
            rows,
            x.stride(0),
            rows,
            tokens * rows,
            triton.cdiv(chunks, parts),
            chunks,
            **formats,
            BT=block_tokens,
            BR=block_rows,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if parts > 1:
        size = tokens * rows
        _add_parts_kernel[(triton.cdiv(size, 512),)](
            output, result, size, PARTS=parts, BLOCK=512, num_warps=4
        )
    return result
