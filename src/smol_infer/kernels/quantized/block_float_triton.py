from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn import functional as F

from smol_infer.kernels.quantized.block_float import BlockFloatWeight
from smol_infer.kernels.quantized.linear_triton import MAX_SCRATCH_WEIGHTS
from smol_infer.kernels.quantized.weight import GROUP
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

if TYPE_CHECKING:
    from smol_infer.kernels.moe.blocks import ExpertBlocks

# Beyond this, unpacking for each block of tokens costs more than doing it once.
_MAX_DIRECT_TOKENS = 256
_BLOCK_ROWS = 32
# What unpacked weights still have to be multiplied by, for each number of bits.
_REBIAS = {8: 2.0**20, 4: 2.0**26}
_FLOAT32, _E4M3, _E8M0 = range(3)
_SCALE_FORMATS = {
    torch.float32: _FLOAT32,
    torch.float8_e4m3fn: _E4M3,
    torch.float8_e8m0fnu: _E8M0,
}


@triton.jit
def _place_bits(code, MANTISSA: tl.constexpr, SIGN: tl.constexpr):
    """Put int32 codes of a small float format into the fields of a float32.

    GPUs before SM89 cannot convert these formats. The result is the code's value
    times a power of two, because the exponents have different biases. That also
    holds for subnormal codes, which become subnormal numbers.
    """
    magnitude = (code & ((1 << SIGN) - 1)) << (23 - MANTISSA)
    return (magnitude | ((code >> SIGN) << 31)).to(tl.float32, bitcast=True)


@triton.jit
def _load_scale(scale, index, SCALE_FORMAT: tl.constexpr):
    """Return a scale times ``2 ** 100``, see :func:`_unpack_group`."""
    raw = tl.load(scale + index)
    # Triton compiles code after a return too, so formats need branches.
    if SCALE_FORMAT == 1:
        # Two steps, because 2 ** 220 is not a float32.
        value = _place_bits(raw.to(tl.int32), 3, 7) * (2.0**120) * (2.0**100)
    elif SCALE_FORMAT == 2:
        value = (raw.to(tl.int32) << 23).to(tl.float32, bitcast=True) * (2.0**100)
    else:
        value = raw * (2.0**100)
    return value


@triton.jit
def _unpack_group(
    codes,
    pair,
    scale,
    group,
    half,
    row,
    column,
    ROWS,
    ROW_SCALES,
    BITS: tl.constexpr,
    SCALE_FORMAT: tl.constexpr,
    SCALE_ROWS: tl.constexpr,
    SCALE_COLUMNS: tl.constexpr,
):
    """Return float32 ``[row, 32]`` weights of one column group, except for a factor.

    They lack the matrix's own factor and the constant ``_REBIAS``. Callers multiply
    their sums by both, which costs nothing per weight. The remaining power of two
    comes with the scales, so that no product leaves the range of normal numbers.
    """
    G: tl.constexpr = 32  # weight.GROUP
    if BITS == 8:
        code = tl.load(codes + (group * ROWS + row[:, None]) * G + column)
        value = _place_bits(code.to(tl.int32), 3, 7)
    else:
        code = (pair.to(tl.int32) >> (4 * half)) & 0xF
        value = _place_bits(code, 1, 3)
    scale_row = row // SCALE_ROWS
    if SCALE_COLUMNS == 16:
        first = 2 * group * ROW_SCALES + scale_row
        left = _load_scale(scale, first, SCALE_FORMAT)
        right = _load_scale(scale, first + ROW_SCALES, SCALE_FORMAT)
        value *= tl.where(column < G // 2, left[:, None], right[:, None])
    else:
        index = group // (SCALE_COLUMNS // G) * ROW_SCALES + scale_row
        value *= _load_scale(scale, index, SCALE_FORMAT)[:, None]
    return value


@triton.jit
def _linear_kernel(
    x,
    codes,
    scale,
    factor,
    output,
    expert,
    order,
    first,
    count,
    PAIRS,
    ROWS,
    ROW_SCALES,
    CHUNKS,
    x_stride,
    expert_codes,
    expert_scales,
    BITS: tl.constexpr,
    SCALE_FORMAT: tl.constexpr,
    SCALE_ROWS: tl.constexpr,
    SCALE_COLUMNS: tl.constexpr,
    REBIAS: tl.constexpr,
    HAS_FACTOR: tl.constexpr,
    HAS_EXPERTS: tl.constexpr,
    IS_ORDERED: tl.constexpr,
    FAN_OUT: tl.constexpr,
    BP: tl.constexpr,
    BR: tl.constexpr,
):
    """Multiply one block of pairs, which share a matrix, by one block of its rows.

    A pair is a row of the output. It reads row ``pair // FAN_OUT`` of ``x``.
    """
    G: tl.constexpr = 32
    block = tl.program_id(0).to(tl.int64)
    index = tl.arange(0, BP)
    if IS_ORDERED:
        size = tl.load(count + block)
        if size == 0:
            return
        pair_mask = index < size
        pair = tl.load(order + tl.load(first + block) + index, mask=pair_mask, other=0)
    else:
        pair = block * BP + index
        pair_mask = pair < PAIRS
    x_row = pair // FAN_OUT

    matrix_factor = REBIAS
    if HAS_EXPERTS:
        matrix = tl.load(expert + block).to(tl.int64)
        codes += matrix * expert_codes
        scale += matrix * expert_scales
        if HAS_FACTOR:
            matrix_factor *= tl.load(factor + matrix)
    elif HAS_FACTOR:
        matrix_factor *= tl.load(factor)

    row = tl.program_id(1).to(tl.int64) * BR + tl.arange(0, BR)
    # Repeating the last row is harmless, and cheaper than masking every load.
    row = tl.minimum(row, ROWS - 1)
    column = tl.arange(0, G)[None, :]
    if BP == 1:
        # Memory bandwidth limits single pairs. Without tensor cores they need no
        # shared memory, so that more programs can wait for loads at once.
        sums = tl.zeros((BR, G), dtype=tl.float32)
    else:
        sums = tl.zeros((BP, BR), dtype=tl.float32)
    # A chunk is the pair of column groups that share bytes in 4-bit weights.
    for chunk in range(CHUNKS):
        nibbles = 0
        if BITS == 4:
            nibbles = tl.load(codes + (chunk * ROWS + row[:, None]) * G + column)
        for half in tl.static_range(2):
            group = 2 * chunk + half
            weight = _unpack_group(
                codes,
                nibbles,
                scale,
                group,
                half,
                row,
                column,
                ROWS,
                ROW_SCALES,
                BITS,
                SCALE_FORMAT,
                SCALE_ROWS,
                SCALE_COLUMNS,
            )
            inputs = tl.load(
                x + x_row[:, None] * x_stride + group * G + column,
                mask=pair_mask[:, None],
                other=0,
            )
            if BP == 1:
                sums += weight * inputs.to(tl.float32)
            else:
                if x.dtype.element_ty == tl.float16:
                    # Too narrow for the missing factor.
                    weight *= REBIAS
                weight = weight.to(x.dtype.element_ty)
                # Only matters for float32, which defaults to TF32's precision.
                sums = tl.dot(inputs, tl.trans(weight), sums, input_precision="ieee")
    if BP == 1:
        result = tl.sum(sums, axis=1)[None, :]
    else:
        result = sums
        if x.dtype.element_ty == tl.float16:
            matrix_factor /= REBIAS
    result *= matrix_factor
    tl.store(
        output + pair[:, None] * ROWS + row[None, :],
        result.to(output.dtype.element_ty),
        mask=pair_mask[:, None],
    )


@triton.jit
def _unpack_kernel(
    codes,
    scale,
    factor,
    output,
    ROWS,
    ROW_SCALES,
    COLUMNS,
    matrix_codes,
    matrix_scales,
    BITS: tl.constexpr,
    SCALE_FORMAT: tl.constexpr,
    SCALE_ROWS: tl.constexpr,
    SCALE_COLUMNS: tl.constexpr,
    REBIAS: tl.constexpr,
    HAS_FACTOR: tl.constexpr,
    BR: tl.constexpr,
):
    G: tl.constexpr = 32
    row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    row = tl.minimum(row, ROWS - 1)
    chunk = tl.program_id(1)
    matrix = tl.program_id(2).to(tl.int64)
    codes += matrix * matrix_codes
    scale += matrix * matrix_scales
    output += matrix * ROWS * COLUMNS
    column = tl.arange(0, G)[None, :]
    matrix_factor = REBIAS
    if HAS_FACTOR:
        matrix_factor *= tl.load(factor + matrix)
    nibbles = 0
    if BITS == 4:
        nibbles = tl.load(codes + (chunk * ROWS + row[:, None]) * G + column)
    for half in tl.static_range(2):
        group = 2 * chunk + half
        weight = _unpack_group(
            codes,
            nibbles,
            scale,
            group,
            half,
            row,
            column,
            ROWS,
            ROW_SCALES,
            BITS,
            SCALE_FORMAT,
            SCALE_ROWS,
            SCALE_COLUMNS,
        )
        target = output + row[:, None] * COLUMNS + group * G + column
        tl.store(target, (weight * matrix_factor).to(output.dtype.element_ty))


def _tensors(weight: BlockFloatWeight) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return codes, scales, and factors in dtypes that Triton can load."""
    scale = weight.scale
    if scale.dtype != torch.float32:
        scale = scale.view(torch.uint8)
    return weight.codes, scale, weight.factor


def _format(weight: BlockFloatWeight) -> dict[str, Any]:
    return {
        "BITS": weight.bits,
        "SCALE_FORMAT": _SCALE_FORMATS[weight.scale.dtype],
        "SCALE_ROWS": weight.scale_rows,
        "SCALE_COLUMNS": weight.scale_columns,
        "REBIAS": _REBIAS[weight.bits],
        "HAS_FACTOR": weight.factor is not None,
    }


def unpack_block_float(weight: BlockFloatWeight, dtype: torch.dtype) -> Tensor:
    """Do the same as ``weight.dequantize(dtype)`` in one pass over the memory."""
    rows, columns = weight.rows, weight.columns
    output = weight.codes.new_empty(weight.shape, dtype=dtype)
    matrices = output.shape[:-2].numel()
    _unpack_kernel[(triton.cdiv(rows, _BLOCK_ROWS), columns // (2 * GROUP), matrices)](
        *_tensors(weight),
        output,
        rows,
        weight.scale.shape[-1],
        columns,
        weight.codes.shape[-3:].numel(),
        weight.scale.shape[-2:].numel(),
        **_format(weight),
        BR=_BLOCK_ROWS,
        num_warps=2,
    )
    return output


def _multiply(
    x: Tensor,
    weight: BlockFloatWeight,
    pairs: int,
    block_pairs: int,
    fan_out: int = 1,
    blocks: ExpertBlocks | None = None,
) -> Tensor:
    """Launch the kernel for ``blocks``, or for consecutive rows of ``x``."""
    rows = weight.rows
    block_rows = _BLOCK_ROWS if block_pairs <= 16 else 2 * _BLOCK_ROWS
    output = x.new_empty((pairs, rows))
    if blocks is None:
        num_blocks = triton.cdiv(pairs, block_pairs)
        expert = order = first = count = None
    else:
        num_blocks = blocks.expert.shape[0]
        expert, order = blocks.expert, blocks.order
        first, count = blocks.first, blocks.count
    _linear_kernel[(num_blocks, triton.cdiv(rows, block_rows))](
        x,
        *_tensors(weight),
        output,
        expert,
        order,
        first,
        count,
        pairs,
        rows,
        weight.scale.shape[-1],
        weight.columns // (2 * GROUP),
        x.stride(0),
        weight.codes.shape[-3:].numel(),
        weight.scale.shape[-2:].numel(),
        **_format(weight),
        HAS_EXPERTS=expert is not None,
        IS_ORDERED=order is not None,
        FAN_OUT=fan_out,
        BP=block_pairs,
        BR=block_rows,
        num_warps=2,
        num_stages=2,
    )
    return output


@register_kernel(
    name="block_float_linear",
    backends={"cuda"},
    variant="triton",
    optimized_for={torch.bfloat16, torch.float16},
)
@profiled("block_float_linear.triton")
def triton_block_float_linear(x: Tensor, weight: BlockFloatWeight) -> Tensor:
    """Unpack weights in registers, or once to scratch memory for long forwards.

    Takes and returns the same as the ``torch`` variant. Each row of ``x`` must be
    contiguous.
    """
    tokens = x.shape[0]
    if tokens > _MAX_DIRECT_TOKENS and (
        weight.rows * weight.columns <= MAX_SCRATCH_WEIGHTS
    ):
        return F.linear(x, unpack_block_float(weight, x.dtype))
    block_tokens = 1 if tokens == 1 else 16 if tokens <= 16 else 64
    return _multiply(x, weight, tokens, block_tokens)


@profiled("block_float_expert_linear.triton")
def block_float_expert_linear(
    x: Tensor, weight: BlockFloatWeight, blocks: ExpertBlocks, fan_out: int
) -> Tensor:
    """Multiply rows of ``x`` by the matrices that ``blocks`` assigns to them.

    ``weight`` is a stack. Pair ``p`` reads row ``p // fan_out`` of ``x``, whose rows
    must be contiguous. Returns ``[pairs, rows]`` in pair order and the dtype of
    ``x``. Weights are unpacked in registers, again for each block.
    """
    return _multiply(x, weight, x.shape[0] * fan_out, blocks.size, fan_out, blocks)
