"""The same in one launch each. Rows of all inputs must be contiguous."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

_DTYPES = {torch.bfloat16, torch.float16, torch.float32}
# Columns per program.
_BLOCK = 512


@triton.jit
def _load(tensor, stride, column, mask):
    """Load columns of the program's row as float32."""
    row = tensor + tl.program_id(0).to(tl.int64) * stride
    return tl.load(row + column, mask=mask, other=0).to(tl.float32)


@triton.jit
def _sigmoid_gate_kernel(
    x, gate, output, DIM, x_stride, gate_stride, BLOCK: tl.constexpr
):
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = column < DIM
    result = _load(x, x_stride, column, mask)
    result *= tl.sigmoid(_load(gate, gate_stride, column, mask))
    target = output + tl.program_id(0).to(tl.int64) * DIM + column
    tl.store(target, result.to(output.dtype.element_ty), mask=mask)


@register_kernel(
    name="sigmoid_gate", variant="triton", backends={"cuda"}, optimized_for=_DTYPES
)
@profiled("sigmoid_gate.triton")
def triton_sigmoid_gate(x: Tensor, gate: Tensor) -> Tensor:
    tokens, dim = x.shape
    output = x.new_empty((tokens, dim))
    _sigmoid_gate_kernel[(tokens, triton.cdiv(dim, _BLOCK))](
        x, gate, output, dim, x.stride(0), gate.stride(0), BLOCK=_BLOCK
    )
    return output


@triton.jit
def _swiglu_kernel(
    gate,
    up,
    output,
    DIM,
    gate_stride,
    up_stride,
    gate_cap,
    up_cap,
    BLOCK: tl.constexpr,
):
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = column < DIM
    gates = _load(gate, gate_stride, column, mask)
    result = libdevice.tanh(gates / gate_cap) * gate_cap * tl.sigmoid(gates)
    result *= libdevice.tanh(_load(up, up_stride, column, mask) / up_cap) * up_cap
    target = output + tl.program_id(0).to(tl.int64) * DIM + column
    tl.store(target, result.to(output.dtype.element_ty), mask=mask)


@register_kernel(
    name="softcapped_swiglu",
    variant="triton",
    backends={"cuda"},
    optimized_for=_DTYPES,
)
@profiled("softcapped_swiglu.triton")
def triton_softcapped_swiglu(
    gate: Tensor, up: Tensor, gate_cap: float, up_cap: float
) -> Tensor:
    tokens, dim = gate.shape
    output = gate.new_empty((tokens, dim))
    _swiglu_kernel[(tokens, triton.cdiv(dim, _BLOCK))](
        gate,
        up,
        output,
        dim,
        gate.stride(0),
        up.stride(0),
        gate_cap,
        up_cap,
        BLOCK=_BLOCK,
    )
    return output


@triton.jit
def _blend_kernel(
    hidden,
    message,
    forget,
    accept,
    output,
    DIM,
    hidden_stride,
    message_stride,
    BLOCK: tl.constexpr,
):
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = column < DIM
    kept = 1.0 - libdevice.tanh(_load(forget, DIM, column, mask))
    result = kept * _load(hidden, hidden_stride, column, mask)
    accepted = libdevice.tanh(_load(accept, DIM, column, mask))
    result += accepted * _load(message, message_stride, column, mask)
    tl.store(output + tl.program_id(0).to(tl.int64) * DIM + column, result, mask=mask)


@register_kernel(
    name="blend_message", variant="triton", backends={"cuda"}, optimized_for=_DTYPES
)
@profiled("blend_message.triton")
def triton_blend_message(
    hidden: Tensor, message: Tensor, forget: Tensor, accept: Tensor
) -> Tensor:
    tokens, dim = hidden.shape
    output = hidden.new_empty((tokens, dim), dtype=torch.float32)
    _blend_kernel[(tokens, triton.cdiv(dim, _BLOCK))](
        hidden,
        message,
        forget.contiguous(),
        accept.contiguous(),
        output,
        dim,
        hidden.stride(0),
        message.stride(0),
        BLOCK=_BLOCK,
    )
    return output


@triton.jit
def _mix_kernel(
    streams,
    gate,
    output,
    DIM,
    streams_stride,
    gate_stride,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = column < DIM
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for index in tl.static_range(COUNT):
        weight = tl.sigmoid(_load(gate, gate_stride, index * DIM + column, mask))
        total += weight * _load(streams, streams_stride, index * DIM + column, mask)
    target = output + tl.program_id(0).to(tl.int64) * DIM + column
    tl.store(target, (total / COUNT).to(output.dtype.element_ty), mask=mask)


@register_kernel(
    name="mix_streams", variant="triton", backends={"cuda"}, optimized_for=_DTYPES
)
@profiled("mix_streams.triton")
def triton_mix_streams(streams: Tensor, gate: Tensor, count: int) -> Tensor:
    tokens, dim = streams.shape[0], streams.shape[1] // count
    output = streams.new_empty((tokens, dim))
    _mix_kernel[(tokens, triton.cdiv(dim, _BLOCK))](
        streams,
        gate,
        output,
        dim,
        streams.stride(0),
        gate.stride(0),
        COUNT=count,
        BLOCK=_BLOCK,
    )
    return output


@triton.jit
def _attend_kernel(
    query,
    states,
    last,
    output,
    DIM,
    QUERIES,
    state_stride,
    last_stride,
    score_scale,
    eps,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Run one query of one token, over states that must fit into registers.

    Each state is only read once. The softmax therefore keeps a running maximum, and
    rescales what it has summed so far whenever that grows.
    """
    token = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    mask = column < DIM
    row = query + tl.program_id(1) * DIM + column
    query_row = tl.load(row, mask=mask, other=0).to(tl.float32)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    weight_sum = 0.0
    highest = -float("inf")
    for index in tl.static_range(COUNT + 1):
        if index < COUNT:
            source = states + token * state_stride + index * DIM
        else:
            source = last + token * last_stride
        state = tl.load(source + column, mask=mask, other=0).to(tl.float32)
        inverse_rms = tl.rsqrt(tl.sum(state * state) / DIM + eps)
        score = tl.sum(state * query_row) * inverse_rms * score_scale
        new_highest = tl.maximum(highest, score)
        shrink = tl.exp(highest - new_highest)
        weight = tl.exp(score - new_highest)
        total = total * shrink + state * (weight * inverse_rms)
        weight_sum = weight_sum * shrink + weight
        highest = new_highest
    target = output + (token * QUERIES + tl.program_id(1)) * DIM + column
    tl.store(target, total / weight_sum, mask=mask)


@register_kernel(
    name="attend_to_states",
    variant="triton",
    backends={"cuda"},
    optimized_for=_DTYPES,
)
@profiled("attend_to_states.triton")
def triton_attend_to_states(
    query: Tensor, states: Tensor, last: Tensor, eps: float
) -> Tensor:
    tokens, count, dim = states.shape
    queries = query.shape[0]
    output = last.new_empty((tokens, queries, dim), dtype=torch.float32)
    block = triton.next_power_of_2(dim)
    _attend_kernel[(tokens, queries)](
        query.contiguous(),
        states,
        last,
        output,
        dim,
        queries,
        states.stride(0),
        last.stride(0),
        dim**-0.5,
        eps,
        COUNT=count,
        BLOCK=block,
        num_warps=min(max(block // 256, 1), 16),
    )
    return output
