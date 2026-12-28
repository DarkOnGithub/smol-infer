from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from smol_infer.kernels.registry import register_kernel
from smol_infer.kernels.sampling.draw import DRAW_BITS, TOP_P_BITS, WEIGHT_SCALE
from smol_infer.telemetry import profiled

# The search for a cutoff fixes this many bits of it per pass over the
# probabilities. More bits mean fewer passes, but each compares every token with
# more candidates.
_DIGIT_BITS = 3
# Floats up to 1.0 have 30 significant bits.
_PASSES = 30 // _DIGIT_BITS
# Tokens per program.
_CHUNK = 4096


@triton.jit
def _find_cutoff(
    sums,
    top_p,
    row,
    passes,
    TOP_P_BITS: tl.constexpr,
    DIGIT_BITS: tl.constexpr,
    PASSES: tl.constexpr,
):
    """Return the bits of the cutoff found by the first ``passes``, and the limit.

    A pass stored the weight at or above each of its candidates. The cutoff is the
    highest candidate for which that still reaches the limit.
    """
    DIGITS: tl.constexpr = 1 << DIGIT_BITS
    row_sums = sums + row * PASSES * DIGITS
    # The first candidate of the first pass is zero, so its sum is the total.
    limit = (tl.load(row_sums) * tl.load(top_p + row)) >> TOP_P_BITS
    bits = 0
    for step in range(passes):
        reached = tl.load(row_sums + step * DIGITS + tl.arange(0, DIGITS)) >= limit
        digit = tl.sum(reached.to(tl.int32), axis=0) - 1
        bits += digit << (DIGIT_BITS * (PASSES - 1 - step))
    return bits, limit


@triton.jit
def _search_kernel(
    probs,
    top_p,
    sums,
    VOCAB,
    step,
    WEIGHT_SCALE: tl.constexpr,
    TOP_P_BITS: tl.constexpr,
    DIGIT_BITS: tl.constexpr,
    PASSES: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Add up the weight at or above each candidate for the next digit."""
    DIGITS: tl.constexpr = 1 << DIGIT_BITS
    row = tl.program_id(0).to(tl.int64)
    bits, _ = _find_cutoff(sums, top_p, row, step, TOP_P_BITS, DIGIT_BITS, PASSES)
    digit = tl.arange(0, DIGITS)
    candidates = bits + (digit << (DIGIT_BITS * (PASSES - 1 - step)))
    # Nonnegative floats are ordered like their bits.
    candidates = candidates.to(tl.float32, bitcast=True)
    total = tl.zeros((DIGITS,), dtype=tl.int64)
    for start in tl.static_range(0, CHUNK, BLOCK):
        token = tl.program_id(1) * CHUNK + start + tl.arange(0, BLOCK)
        prob = tl.load(probs + row * VOCAB + token, mask=token < VOCAB, other=0.0)
        weight = (prob * WEIGHT_SCALE).to(tl.int64)[:, None]
        reached = prob[:, None] >= candidates[None, :]
        total += tl.sum(tl.where(reached, weight, 0), axis=0)
    tl.atomic_add(sums + (row * PASSES + step) * DIGITS + digit, total)


@triton.jit
def _load_chunk(probs, row, chunk, cutoff, VOCAB, WEIGHT_SCALE, CHUNK: tl.constexpr):
    """Return the weights above the cutoff, and which tokens are exactly at it."""
    token = chunk * CHUNK + tl.arange(0, CHUNK)
    prob = tl.load(probs + row * VOCAB + token, mask=token < VOCAB, other=0.0)
    weight = (prob * WEIGHT_SCALE).to(tl.int64)
    return tl.where(prob > cutoff, weight, 0), (prob == cutoff).to(tl.int64)


@triton.jit
def _sum_kernel(
    probs,
    top_p,
    sums,
    chunk_sums,
    VOCAB,
    CHUNKS,
    HAS_TOP_P: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    TOP_P_BITS: tl.constexpr,
    DIGIT_BITS: tl.constexpr,
    PASSES: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Store each chunk's weight above the cutoff and number of tokens at it."""
    row, chunk = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cutoff = 0.0
    if HAS_TOP_P:
        bits, _ = _find_cutoff(sums, top_p, row, PASSES, TOP_P_BITS, DIGIT_BITS, PASSES)
        cutoff = bits.to(tl.float32, bitcast=True)
    above, tied = _load_chunk(probs, row, chunk, cutoff, VOCAB, WEIGHT_SCALE, CHUNK)
    output = chunk_sums + 2 * (row * CHUNKS + chunk)
    tl.store(output, tl.sum(above, axis=0))
    tl.store(output + 1, tl.sum(tied, axis=0))


@triton.jit
def _draw_kernel(
    probs,
    draw,
    top_p,
    sums,
    chunk_sums,
    output,
    VOCAB,
    CHUNKS,
    HAS_TOP_P: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    DRAW_BITS: tl.constexpr,
    TOP_P_BITS: tl.constexpr,
    DIGIT_BITS: tl.constexpr,
    PASSES: tl.constexpr,
    CHUNK: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
):
    """Find the chunk that a row's draw falls into, then the token within it."""
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.arange(0, MAX_CHUNKS)
    row_sums = chunk_sums + 2 * (row * CHUNKS + chunk)
    above = tl.load(row_sums, mask=chunk < CHUNKS, other=0)
    tied = tl.load(row_sums + 1, mask=chunk < CHUNKS, other=0)
    total = tl.sum(above, axis=0)

    # Tokens at the cutoff are kept in order until the limit is reached.
    cutoff, tied_weight, kept = 0.0, total * 0, total * 0
    if HAS_TOP_P:
        bits, limit = _find_cutoff(
            sums, top_p, row, PASSES, TOP_P_BITS, DIGIT_BITS, PASSES
        )
        cutoff = bits.to(tl.float32, bitcast=True)
        tied_weight = (cutoff * WEIGHT_SCALE).to(tl.int64)
        kept = (limit - total + tied_weight - 1) // tied_weight
    target = ((total + kept * tied_weight) * tl.load(draw + row)) >> DRAW_BITS

    above_end, tied_end = tl.cumsum(above, axis=0), tl.cumsum(tied, axis=0)
    end = above_end + tl.minimum(tied_end, kept) * tied_weight
    found = tl.sum((end <= target).to(tl.int32), axis=0)
    above_start = tl.sum(tl.where(chunk < found, above, 0), axis=0)
    tied_start = tl.sum(tl.where(chunk < found, tied, 0), axis=0)

    above, tied = _load_chunk(probs, row, found, cutoff, VOCAB, WEIGHT_SCALE, CHUNK)
    above_end = above_start + tl.cumsum(above, axis=0)
    tied_end = tied_start + tl.cumsum(tied, axis=0)
    end = above_end + tl.minimum(tied_end, kept) * tied_weight
    token = found * CHUNK + tl.sum((end <= target).to(tl.int32), axis=0)
    tl.store(output + row, token.to(tl.int64))


@register_kernel(
    name="draw_tokens",
    variant="triton",
    backends={"cuda"},
    optimized_for={torch.float32},
)
@profiled("draw_tokens.triton")
def triton_draw_tokens(probs: Tensor, draw: Tensor, top_p: Tensor | None) -> Tensor:
    """Draw the same tokens as the ``torch`` variant, without sorting.

    Top-p only needs the probability of the last token to keep, not an order. A
    search finds it digit by digit, and all weights stay in registers: writing them
    out as integers, as PyTorch has to, takes longer than computing them.
    """
    rows, vocab = probs.shape
    # Drafts pass every n-th row of a larger tensor.
    draw = draw.contiguous()
    top_p = None if top_p is None else top_p.contiguous()
    chunks = triton.cdiv(vocab, _CHUNK)
    search = {
        "WEIGHT_SCALE": WEIGHT_SCALE,
        "TOP_P_BITS": TOP_P_BITS,
        "DIGIT_BITS": _DIGIT_BITS,
        "PASSES": _PASSES,
        "CHUNK": _CHUNK,
    }
    sums = None
    if top_p is not None:
        sums = draw.new_zeros(rows, _PASSES, 1 << _DIGIT_BITS)
        for step in range(_PASSES):
            _search_kernel[(rows, chunks)](
                probs, top_p, sums, vocab, step, **search, BLOCK=512, num_warps=4
            )
    has_top_p = top_p is not None
    chunk_sums = draw.new_empty(rows, chunks, 2)
    _sum_kernel[(rows, chunks)](
        probs, top_p, sums, chunk_sums, vocab, chunks, has_top_p, **search, num_warps=4
    )
    output = draw.new_empty(rows)
    _draw_kernel[(rows,)](
        probs,
        draw,
        top_p,
        sums,
        chunk_sums,
        output,
        vocab,
        chunks,
        has_top_p,
        **search,
        DRAW_BITS=DRAW_BITS,
        MAX_CHUNKS=triton.next_power_of_2(chunks),
        num_warps=4,
    )
    return output
