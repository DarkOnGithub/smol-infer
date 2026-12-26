"""Convert GGUF tensor types to dense tensors or our packed weights.

ggml stores each matrix row as consecutive blocks of 32 weights, or superblocks
of 256, that mix integers with their scales. The structs are in
``ggml/src/ggml-common.h``. Codes convert exactly. Superblocks compute a group's
scale from two factors, whose product we round to float16.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from smol_infer.kernels.quantized import GROUP


@dataclass(frozen=True, slots=True)
class DecodedBlocks:
    """Codes per weight, ``[rows, columns]``, and a value per group of columns."""

    codes: Tensor
    scale: Tensor
    offset: Tensor | None = None


@dataclass(frozen=True, slots=True)
class BlockType:
    """How ggml packs one quantized type.

    ``decode`` takes ``uint8 [rows, blocks, block_bytes]``.
    """

    name: str
    block_weights: int
    block_bytes: int
    bits: int
    zero_point: int
    decode: Callable[[Tensor], DecodedBlocks]


def _half(data: Tensor) -> Tensor:
    return data.contiguous().view(torch.float16)


def _nibbles(data: Tensor) -> Tensor:
    """Unpack ``[..., 32 * n]`` bytes, whose low nibbles precede the high ones."""
    pairs = data.unflatten(-1, (-1, GROUP))
    return torch.stack((pairs & 0xF, pairs >> 4), dim=-2).flatten(-3)


def _q4(data: Tensor, header: int) -> Tensor:
    packed = data[..., header:]
    return torch.cat((packed & 0xF, packed >> 4), dim=-1).flatten(1)


def _decode_q4_0(data: Tensor) -> DecodedBlocks:
    return DecodedBlocks(_q4(data, 2), _half(data[..., :2]).flatten(1))


def _decode_q4_1(data: Tensor) -> DecodedBlocks:
    scale, offset = _half(data[..., :4]).unbind(-1)
    return DecodedBlocks(_q4(data, 4), scale, offset)


def _q5(data: Tensor, header: int) -> Tensor:
    """Combine a bit per column with the nibbles that follow them."""
    shifts = torch.arange(8, dtype=torch.uint8, device=data.device)
    high = (data[..., header : header + 4, None] >> shifts) & 1
    return _q4(data, header + 4) | (high.flatten(1) << 4)


def _decode_q5_0(data: Tensor) -> DecodedBlocks:
    return DecodedBlocks(_q5(data, 2), _half(data[..., :2]).flatten(1))


def _decode_q5_1(data: Tensor) -> DecodedBlocks:
    scale, offset = _half(data[..., :4]).unbind(-1)
    return DecodedBlocks(_q5(data, 4), scale, offset)


def _decode_q8_0(data: Tensor) -> DecodedBlocks:
    codes = data[..., 2:].flatten(1).view(torch.int8)
    return DecodedBlocks(codes, _half(data[..., :2]).flatten(1))


def _group_scales(data: Tensor) -> tuple[Tensor, Tensor]:
    """Expand a superblock's 16 header bytes to eight scales and offsets.

    Two float16 factors precede eight 6-bit scales and eight 6-bit minimums, with
    the upper two bits of the last four of each spread over the first eight bytes.
    """
    factors = _half(data[..., :4]).float()
    first, second, low = data[..., 4:16].unflatten(-1, (3, 4)).unbind(-2)
    scales = torch.cat((first & 0x3F, (low & 0xF) | ((first >> 2) & 0x30)), dim=-1)
    minimums = torch.cat((second & 0x3F, (low >> 4) | ((second >> 2) & 0x30)), dim=-1)
    return (
        (factors[..., :1] * scales).flatten(1).half(),
        (-factors[..., 1:] * minimums).flatten(1).half(),
    )


def _decode_q4_k(data: Tensor) -> DecodedBlocks:
    return DecodedBlocks(_nibbles(data[..., 16:]).flatten(1), *_group_scales(data))


def _decode_q5_k(data: Tensor) -> DecodedBlocks:
    # Bit g of byte i is the fifth bit of column i in group g.
    shifts = torch.arange(8, dtype=torch.uint8, device=data.device).unsqueeze(-1)
    high = ((data[..., None, 16:48] >> shifts) & 1).flatten(-2)
    codes = _nibbles(data[..., 48:]) | (high << 4)
    return DecodedBlocks(codes.flatten(1), *_group_scales(data))


def _decode_q6_k(data: Tensor) -> DecodedBlocks:
    # Each half of the superblock has 64 bytes of low nibbles, then of high ones.
    low = data[..., :128].unflatten(-1, (2, 64))
    low = torch.cat((low & 0xF, low >> 4), dim=-1)
    shifts = 2 * torch.arange(4, dtype=torch.uint8, device=data.device).unsqueeze(-1)
    high = data[..., 128:192].unflatten(-1, (2, 1, 32))
    high = ((high >> shifts) & 3).flatten(-2)
    scales = data[..., 192:208].contiguous().view(torch.int8)
    scale = _half(data[..., 208:]).float() * scales
    return DecodedBlocks((low | (high << 4)).flatten(1), scale.flatten(1).half())


# Keys are ggml type IDs.
DENSE_TYPES = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}
BLOCK_TYPES = {
    2: BlockType("Q4_0", 32, 18, 4, 8, _decode_q4_0),
    3: BlockType("Q4_1", 32, 20, 4, 0, _decode_q4_1),
    6: BlockType("Q5_0", 32, 22, 5, 16, _decode_q5_0),
    7: BlockType("Q5_1", 32, 24, 5, 0, _decode_q5_1),
    8: BlockType("Q8_0", 32, 34, 8, 0, _decode_q8_0),
    12: BlockType("Q4_K", 256, 144, 4, 0, _decode_q4_k),
    13: BlockType("Q5_K", 256, 176, 5, 0, _decode_q5_k),
    14: BlockType("Q6_K", 256, 210, 6, 32, _decode_q6_k),
}
# Only for naming what we reject.
UNSUPPORTED_TYPES = {
    10: "Q2_K",
    11: "Q3_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
}
