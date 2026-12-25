from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

# Value columns per program. Memory bandwidth limits the kernel, so block sizes
# from 32 to 128 measured the same with four warps.
_BLOCK_SIZE = 32


@triton.jit
def _decode_kernel(
    states,
    read_slots,
    write_slots,
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    output,
    q_stride,
    k_stride,
    v_stride,
    a_stride,
    b_stride,
    scale,
    HEADS: tl.constexpr,
    HEADS_PER_KEY: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    block, head = tl.program_id(0), tl.program_id(1)
    row = tl.program_id(2).to(tl.int64)
    key_head = head // HEADS_PER_KEY
    k_index = tl.arange(0, BK)
    v_index = block * BV + tl.arange(0, BV)
    k_mask = k_index < K
    v_mask = v_index < V

    key_offset = key_head * K + k_index
    query = tl.load(q + row * q_stride + key_offset, mask=k_mask, other=0)
    key = tl.load(k + row * k_stride + key_offset, mask=k_mask, other=0)
    value = tl.load(v + row * v_stride + head * V + v_index, mask=v_mask, other=0)
    query = query.to(tl.float32)
    key = key.to(tl.float32)
    query *= tl.rsqrt(tl.sum(query * query) + 1e-6) * scale
    key *= tl.rsqrt(tl.sum(key * key) + 1e-6)

    x = tl.load(a + row * a_stride + head).to(tl.float32)
    x += tl.load(dt_bias + head).to(tl.float32)
    # log(1 + exp(x)), without overflow for large x.
    softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    decay = tl.exp(-tl.exp(tl.load(A_log + head).to(tl.float32)) * softplus)
    beta = 1.0 / (1.0 + tl.exp(-tl.load(b + row * b_stride + head).to(tl.float32)))

    slot_size = HEADS * K * V
    entry = head * K * V + k_index[:, None] * V + v_index[None, :]
    mask = k_mask[:, None] & v_mask[None, :]
    read = states + tl.load(read_slots + row).to(tl.int64) * slot_size
    write = states + tl.load(write_slots + row).to(tl.int64) * slot_size
    state = tl.load(read + entry, mask=mask, other=0) * decay
    delta = beta * (value.to(tl.float32) - tl.sum(key[:, None] * state, axis=0))
    state += key[:, None] * delta[None, :]
    tl.store(write + entry, state, mask=mask)

    result = tl.sum(query[:, None] * state, axis=0).to(output.dtype.element_ty)
    tl.store(output + (row * HEADS + head) * V + v_index, result, mask=v_mask)


@register_kernel(
    name="gated_delta_decode",
    backends={"cuda"},
    variant="triton",
    optimized_for={torch.bfloat16, torch.float16, torch.float32},
)
@profiled("gated_delta_decode.triton")
def triton_gated_delta_decode(
    states: Tensor,
    read_slots: Tensor,
    write_slots: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
) -> Tensor:
    """Read and write each state once, instead of once per operation.

    Takes and returns the same as the ``torch`` variant. ``states``, and the
    heads and dimensions within each row of the other inputs, must be contiguous.
    """
    rows, heads, value_dim = v.shape
    key_heads, key_dim = q.shape[1:]
    output = torch.empty_like(v, memory_format=torch.contiguous_format)
    block_size = min(_BLOCK_SIZE, triton.next_power_of_2(value_dim))
    _decode_kernel[(triton.cdiv(value_dim, block_size), heads, rows)](
        states,
        read_slots,
        write_slots,
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        output,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        a.stride(0),
        b.stride(0),
        key_dim**-0.5,
        HEADS=heads,
        HEADS_PER_KEY=heads // key_heads,
        K=key_dim,
        V=value_dim,
        BK=triton.next_power_of_2(key_dim),
        BV=block_size,
        num_warps=4,
    )
    return output
