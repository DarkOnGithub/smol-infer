from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from smol_infer.kernels.quantized.weight import GROUP
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True, slots=True, eq=False)
class BlockFloatWeight:
    """A matrix of 4 or 8-bit floats with block scales, or a stack of them.

    A weight is ``code * scale``, times the matrix's ``factor`` if there is one.
    Shapes below omit the leading ``experts`` dimension of a stack, which every
    tensor has. As in :class:`QuantizedWeight`, column groups come before rows, so
    that a kernel working on neighboring rows reads contiguous memory, and
    ``columns`` is a multiple of 64.

    Attributes:
        bits: 8 for E4M3 codes, or 4 for E2M1. NaN codes are not supported.
        codes: ``uint8 [columns / 32, rows, 32]`` for 8 bits. For 4, ``uint8
            [columns / 64, rows, 32]`` with one group of columns in the low nibbles
            and the next in the high ones.
        scale: ``[ceil(columns / scale_columns), ceil(rows / scale_rows)]`` in
            float32, E4M3, or E8M0, a power of two, below 2 ** 27. Kept in the checkpoint's dtype,
            because no smaller common one holds them all exactly.
        scale_rows: Rows that share a scale.
        scale_columns: Columns that share a scale: 16, or a multiple of 32.
        factor: ``float32 []``.
    """

    bits: int
    codes: Tensor
    scale: Tensor
    scale_rows: int
    scale_columns: int
    factor: Tensor | None = None

    @property
    def rows(self) -> int:
        return self.codes.shape[-2]

    @property
    def columns(self) -> int:
        return self.codes.shape[-3] * GROUP * (8 // self.bits)

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self.codes.shape[:-3], self.rows, self.columns)

    @property
    def nbytes(self) -> int:
        parts = (self.codes, self.scale, self.factor)
        return sum(part.nbytes for part in parts if part is not None)

    def __getitem__(self, expert: int | slice) -> BlockFloatWeight:
        """Return one matrix of a stack, or a smaller stack, without copying."""
        return BlockFloatWeight(
            self.bits,
            self.codes[expert],
            self.scale[expert],
            self.scale_rows,
            self.scale_columns,
            None if self.factor is None else self.factor[expert],
        )

    def dequantize(self, dtype: torch.dtype) -> Tensor:
        """Unpack to ``[..., rows, columns]``, rounded once to ``dtype``."""
        if self.bits == 8:
            values = self.codes.view(torch.float8_e4m3fn).float()
        else:
            nibbles = torch.stack((self.codes & 0xF, self.codes >> 4), dim=-3)
            magnitudes = torch.tensor(_E2M1_MAGNITUDES, device=self.codes.device)
            table = torch.cat((magnitudes, -magnitudes))
            values = table[nibbles.flatten(-4, -3).int()]
        values = values.transpose(-3, -2).flatten(-2)
        scale = self.scale.float().transpose(-1, -2)
        scale = scale.repeat_interleave(self.scale_rows, dim=-2)[..., : self.rows, :]
        scale = scale.repeat_interleave(self.scale_columns, dim=-1)
        # The product of a code and a small scale is exact, so the factor is last.
        values *= scale[..., : self.columns]
        if self.factor is not None:
            values *= self.factor[..., None, None]
        return values.to(dtype)


def _pack_codes(codes: Tensor, bits: int) -> Tensor:
    """Reorder one matrix of checkpoint bytes, see :class:`BlockFloatWeight`."""
    if bits == 8:
        return codes.unflatten(1, (-1, GROUP)).transpose(0, 1)
    # Neighboring columns share a byte. Afterwards, neighboring groups do.
    groups = codes.unflatten(1, (-1, 2, GROUP // 2))
    groups = torch.stack((groups & 0xF, groups >> 4), dim=-1).flatten(-2)
    return (groups[:, :, 0] | (groups[:, :, 1] << 4)).transpose(0, 1)


def pack_block_float(
    codes: Tensor,
    scale: Tensor,
    *,
    bits: int = 8,
    scale_rows: int = 1,
    scale_columns: int,
    factor: Tensor | None = None,
) -> BlockFloatWeight:
    """Pack a matrix, or a stack of them, in the layout of FP8 and NVFP4 checkpoints.

    ``codes`` is ``[..., rows, columns]`` in E4M3 for 8 bits. For 4, it is ``uint8
    [..., rows, columns / 2]`` with even columns in the low nibbles. ``scale`` is
    ``[..., ceil(rows / scale_rows), ceil(columns / scale_columns)]``; view E8M0
    scales that a checkpoint stores as bytes as ``torch.float8_e8m0fnu``.
    ``factor`` has the shape of the leading dimensions. The usual formats are:

    ======  ====  =======  ==========  =============
    Format  bits  scale    scale_rows  scale_columns
    ======  ====  =======  ==========  =============
    FP8     8     float32  128         128
    MXFP8   8     E8M0     1           32
    NVFP4   4     E4M3     1           16
    ======  ====  =======  ==========  =============
    """
    codes = codes.view(torch.uint8)
    rows, columns = codes.shape[-2], codes.shape[-1] * (8 // bits)
    if columns % (2 * GROUP):
        raise ValueError(
            f"Quantized weights need a multiple of {2 * GROUP} columns, got {columns}"
        )
    blocks = (-(-rows // scale_rows), -(-columns // scale_columns))
    if scale.shape != (*codes.shape[:-2], *blocks):
        raise ValueError(f"Expected scales of {blocks}, got {tuple(scale.shape)}")
    packed = codes.new_empty(
        (*codes.shape[:-2], columns * bits // (8 * GROUP), rows, GROUP)
    )
    # One matrix at a time, because unpacking nibbles takes several times the memory.
    for target, matrix in zip(
        packed.view(-1, *packed.shape[-3:]), codes.reshape(-1, *codes.shape[-2:])
    ):
        target.copy_(_pack_codes(matrix, bits))
    return BlockFloatWeight(
        bits,
        packed,
        scale.transpose(-1, -2).contiguous(),
        scale_rows,
        scale_columns,
        factor,
    )


@register_kernel(name="block_float_linear", variant="torch")
@profiled("block_float_linear.torch")
def block_float_linear(x: Tensor, weight: BlockFloatWeight) -> Tensor:
    """Multiply ``[tokens, columns]`` inputs by a quantized ``[rows, columns]`` weight.

    Returns ``[tokens, rows]`` in the dtype of ``x``. This reference unpacks the
    whole matrix on every call.
    """
    return F.linear(x, weight.dequantize(x.dtype))
