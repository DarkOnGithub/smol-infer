from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from smol_infer.kernels.quantized.linear_triton import (
    MAX_SCRATCH_WEIGHTS,
    _unpack_group,
    triton_quantized_linear,
)
from smol_infer.kernels.quantized.weight import GROUP, QuantizedWeight
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

_MIN_TOKENS = 192
_SEGMENT = 256


@triton.jit
def _round_activations_kernel(
    x,
    codes,
    scale,
    TOKENS,
    COLUMNS,
    x_stride,
    SEGMENT: tl.constexpr,
    BT: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    segment = tl.program_id(1)
    mask = token < TOKENS
    column = segment * SEGMENT + tl.arange(0, SEGMENT)[None, :]
    value = tl.load(x + token[:, None] * x_stride + column, mask=mask[:, None], other=0)
    value = value.to(tl.float32)
    # The lower bound only avoids dividing zeros by zero.
    factor = tl.maximum(tl.max(tl.abs(value), axis=1) / 127, 1e-30)
    code = tl.extra.cuda.libdevice.round(value / factor[:, None]).to(tl.int8)
    tl.store(codes + token[:, None] * COLUMNS + column, code, mask=mask[:, None])
    tl.store(scale + segment * TOKENS + token, factor, mask=mask)


@triton.jit
def _round_weights_kernel(
    codes,
    planes,
    scale,
    offset,
    output,
    output_scale,
    ROWS,
    COLUMNS,
    BITS: tl.constexpr,
    ZERO_POINT: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    GROUPS: tl.constexpr,
    BR: tl.constexpr,
):
    G: tl.constexpr = 32
    row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    row = tl.minimum(row, ROWS - 1)
    segment = tl.program_id(1)
    column = tl.arange(0, G)[None, :]
    largest = tl.zeros((BR,), dtype=tl.float32)
    inverse = tl.zeros((BR,), dtype=tl.float32)
    # Unpacking twice is cheaper than holding a whole segment in registers.
    for store in tl.static_range(2):
        for index in tl.static_range(GROUPS):
            group = segment * GROUPS + index
            pair = 0
            if BITS < 8:
                pair = tl.load(codes + (group // 2 * ROWS + row[:, None]) * G + column)
            weight = _unpack_group(
                codes,
                pair,
                planes,
                scale,
                offset,
                group,
                index % 2,
                row,
                column,
                ROWS,
                BITS,
                ZERO_POINT,
                SCALE_GROUP,
                HAS_OFFSET,
            )
            if store == 0:
                largest = tl.maximum(largest, tl.max(tl.abs(weight), axis=1))
            else:
                code = tl.extra.cuda.libdevice.round(weight * inverse[:, None])
                target = output + row[:, None] * COLUMNS + group * G + column
                tl.store(target, code.to(tl.int8))
        if store == 0:
            factor = tl.maximum(largest / 127, 1e-30)
            inverse = 1 / factor
            tl.store(output_scale + segment * ROWS + row, factor)


@triton.jit
def _matmul_kernel(
    x,
    x_scale,
    weight,
    weight_scale,
    output,
    TOKENS,
    ROWS,
    COLUMNS,
    SEGMENTS,
    SEGMENT: tl.constexpr,
    BT: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    row = tl.program_id(1).to(tl.int64) * BR + tl.arange(0, BR)
    token_mask, row_mask = token < TOKENS, row < ROWS
    column = tl.arange(0, BC)[None, :]
    result = tl.zeros((BT, BR), dtype=tl.float32)
    for segment in range(SEGMENTS):
        sums = tl.zeros((BT, BR), dtype=tl.int32)
        for block in range(SEGMENT // BC):
            columns = segment * SEGMENT + block * BC + column
            left = tl.load(
                x + token[:, None] * COLUMNS + columns,
                mask=token_mask[:, None],
                other=0,
            )
            right = tl.load(
                weight + row[:, None] * COLUMNS + columns,
                mask=row_mask[:, None],
                other=0,
            )
            sums = tl.dot(left, tl.trans(right), sums, out_dtype=tl.int32)
        left_scale = tl.load(
            x_scale + segment * TOKENS + token, mask=token_mask, other=0
        )
        right_scale = tl.load(
            weight_scale + segment * ROWS + row, mask=row_mask, other=0
        )
        result += sums.to(tl.float32) * left_scale[:, None] * right_scale[None, :]
    tl.store(
        output + token[:, None] * ROWS + row[None, :],
        result.to(output.dtype.element_ty),
        mask=token_mask[:, None] & row_mask[None, :],
    )


@register_kernel(name="quantized_linear", backends={"cuda"}, variant="triton_int8")
@profiled("quantized_linear.triton_int8")
def int8_quantized_linear(x: Tensor, weight: QuantizedWeight) -> Tensor:
    """Trade some precision for speed in long forwards, by multiplying integers.

    Takes and returns the same as the ``triton`` variant, and is that variant for
    short forwards. Otherwise it rounds activations, and weights again, to int8 with
    a scale per row and segment of columns. Tensor cores multiply int8 about twice
    as fast as bfloat16. The weights are unpacked once per call, to scratch memory
    of one byte each.
    """
    tokens, rows, columns = x.shape[0], weight.rows, weight.columns
    if tokens < _MIN_TOKENS or rows * columns > MAX_SCRATCH_WEIGHTS:
        return triton_quantized_linear(x, weight)
    segment = _SEGMENT
    while columns % segment:
        segment //= 2
    segments = columns // segment

    x_codes = x.new_empty((tokens, columns), dtype=torch.int8)
    x_scale = x.new_empty((segments, tokens), dtype=torch.float32)
    _round_activations_kernel[(triton.cdiv(tokens, 16), segments)](
        x,
        x_codes,
        x_scale,
        tokens,
        columns,
        x.stride(0),
        SEGMENT=segment,
        BT=16,
        num_warps=4,
    )
    codes = x.new_empty((rows, columns), dtype=torch.int8)
    scale = x.new_empty((segments, rows), dtype=torch.float32)
    _round_weights_kernel[(triton.cdiv(rows, 32), segments)](
        weight.codes,
        weight.planes,
        weight.scale,
        weight.offset,
        codes,
        scale,
        rows,
        columns,
        BITS=weight.bits,
        ZERO_POINT=weight.zero_point,
        SCALE_GROUP=weight.scale_group,
        HAS_OFFSET=weight.offset is not None,
        GROUPS=segment // GROUP,
        BR=32,
        num_warps=2,
    )
    output = x.new_empty((tokens, rows))
    _matmul_kernel[(triton.cdiv(tokens, 128), triton.cdiv(rows, 128))](
        x_codes,
        x_scale,
        codes,
        scale,
        output,
        tokens,
        rows,
        columns,
        segments,
        SEGMENT=segment,
        BT=128,
        BR=128,
        BC=64,
        num_warps=8,
        num_stages=3,
    )
    return output
