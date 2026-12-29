from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

# Columns that share a plane word and an offset. Scales may be finer.
GROUP = 32


@dataclass(frozen=True, slots=True, eq=False)
class QuantizedWeight:
    """A ``[rows, columns]`` matrix of 4 to 6 or 8-bit integers with group scales.

    A weight is ``(code - zero_point) * scale + offset``. Column groups come before
    rows in every tensor, so that a kernel working on neighboring rows reads
    contiguous memory. ``columns`` is a multiple of 64.

    Attributes:
        codes: 8-bit weights are ``int8 [columns / 32, rows, 32]``. Others keep
            their low four bits in ``uint8 [columns / 64, rows, 32]``: the bytes
            hold one group of columns in their low nibbles and the next in their
            high ones, so unpacking a group never reorders columns.
        planes: ``int32 [columns / 32, rows, bits - 4]`` with the bits above those
            four. Bit ``i`` of a word belongs to column ``i`` of its group.
        scale: ``float16 [columns / scale_group, rows]``.
        offset: ``float16 [columns / 32, rows]``, or None for symmetric weights.
    """

    bits: int
    zero_point: int
    codes: Tensor
    planes: Tensor | None
    scale: Tensor
    offset: Tensor | None

    @property
    def rows(self) -> int:
        return self.codes.shape[1]

    @property
    def columns(self) -> int:
        return self.codes.shape[0] * GROUP * (1 if self.bits == 8 else 2)

    @property
    def scale_group(self) -> int:
        return self.columns // self.scale.shape[0]

    @property
    def nbytes(self) -> int:
        parts = (self.codes, self.planes, self.scale, self.offset)
        return sum(part.nbytes for part in parts if part is not None)

    def select(self, rows: Tensor) -> QuantizedWeight:
        """Copy the given rows, still quantized."""
        return QuantizedWeight(
            self.bits,
            self.zero_point,
            self.codes.index_select(1, rows),
            None if self.planes is None else self.planes.index_select(1, rows),
            self.scale.index_select(1, rows),
            None if self.offset is None else self.offset.index_select(1, rows),
        )

    @staticmethod
    def concatenate(parts: Sequence[QuantizedWeight]) -> QuantizedWeight:
        """Stack the rows of weights with equal formats and columns."""
        first = parts[0]
        if len(parts) == 1:
            return first
        planes = [part.planes for part in parts if part.planes is not None]
        offsets = [part.offset for part in parts if part.offset is not None]
        return QuantizedWeight(
            first.bits,
            first.zero_point,
            torch.cat([part.codes for part in parts], dim=1),
            torch.cat(planes, dim=1) if planes else None,
            torch.cat([part.scale for part in parts], dim=1),
            torch.cat(offsets, dim=1) if offsets else None,
        )

    def dequantize(self, dtype: torch.dtype) -> Tensor:
        """Unpack to a ``[rows, columns]`` matrix, rounded once to ``dtype``."""
        codes = self.codes
        if self.bits < 8:
            codes = torch.stack((codes & 0xF, codes >> 4), dim=1).flatten(0, 1)
        if self.planes is not None:
            shifts = torch.arange(GROUP, device=codes.device)
            for plane in range(self.bits - 4):
                high = (self.planes[..., plane, None] >> shifts) & 1
                codes = codes | (high.to(torch.uint8) << (4 + plane))
        # [groups, rows, columns per scale]
        values = codes.unflatten(2, (-1, self.scale_group)).transpose(1, 2)
        values = values.flatten(0, 1).float() - self.zero_point
        values *= self.scale.float().unsqueeze(-1)
        if self.offset is not None:
            # Offsets only accompany scales of the same group size.
            values += self.offset.float().unsqueeze(-1)
        return values.to(dtype).transpose(0, 1).flatten(1)


@dataclass(frozen=True, slots=True, eq=False)
class QuantizedStack:
    """Equally large matrices of a mixture of experts, as ``[experts, rows, columns]``.

    ``weight`` holds the rows of all experts, one expert after another, which keeps
    those of an expert next to each other in memory.
    """

    weight: QuantizedWeight
    experts: int

    @property
    def shape(self) -> tuple[int, int, int]:
        weight = self.weight
        return (self.experts, weight.rows // self.experts, weight.columns)

    @property
    def nbytes(self) -> int:
        return self.weight.nbytes

    def __getitem__(self, expert: int) -> QuantizedWeight:
        """Copy the matrix of one expert, still quantized."""
        rows = self.shape[1]
        device = self.weight.codes.device
        return self.weight.select(
            torch.arange(expert * rows, (expert + 1) * rows, device=device)
        )


def pack_weight(
    codes: Tensor,
    bits: int,
    zero_point: int,
    scale: Tensor,
    offset: Tensor | None = None,
) -> QuantizedWeight:
    """Pack ``[rows, columns]`` integer codes, one per byte.

    Codes are ``int8`` for 8 bits and otherwise ``uint8`` below ``2 ** bits``.
    ``scale`` and ``offset`` are float16 with a column per group. See
    :class:`QuantizedWeight` for the group sizes.
    """
    if codes.shape[1] % (2 * GROUP):
        raise ValueError(
            f"Quantized weights need a multiple of {2 * GROUP} columns, "
            f"got {codes.shape[1]}"
        )
    # Kernels index raw memory, and later operations would keep transposed strides.
    groups = codes.unflatten(1, (-1, GROUP)).transpose(0, 1).contiguous()
    planes = None
    if bits == 8:
        packed = groups
    else:
        packed = (groups[::2] & 0xF) | (groups[1::2] << 4)
        if bits > 4:
            weights = 1 << torch.arange(8, dtype=torch.uint8, device=codes.device)
            octets = groups.unflatten(2, (-1, 8))
            planes = torch.stack(
                [
                    (((octets >> bit) & 1) * weights)
                    .sum(-1, dtype=torch.uint8)
                    .view(torch.int32)
                    .squeeze(-1)
                    for bit in range(4, bits)
                ],
                dim=-1,
            )
    return QuantizedWeight(
        bits,
        zero_point,
        packed,
        planes,
        scale.T.contiguous(),
        None if offset is None else offset.T.contiguous(),
    )
