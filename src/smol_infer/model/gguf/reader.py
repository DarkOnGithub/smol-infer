"""Parse GGUF containers: metadata, the tensor table, and raw tensor bytes.

See https://github.com/ggml-org/ggml/blob/master/docs/gguf.md for the format.
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

_MAGIC = b"GGUF"
_VERSIONS = (2, 3)
_STRING, _ARRAY = 8, 9
_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


@dataclass(frozen=True, slots=True)
class GGUFTensor:
    """A tensor table entry. ``shape`` is in PyTorch order, slowest dimension first."""

    name: str
    shape: tuple[int, ...]
    type_id: int
    offset: int


class _Cursor:
    def __init__(self, data: mmap.mmap) -> None:
        self.data = data
        self.position = 0

    def unpack(self, layout: str) -> tuple[Any, ...]:
        values = struct.unpack_from(f"<{layout}", self.data, self.position)
        self.position += struct.calcsize(f"<{layout}")
        return values

    def integer(self, layout: str) -> int:
        return self.unpack(layout)[0]

    def string(self) -> str:
        size = self.integer("Q")
        self.position += size
        return self.data[self.position - size : self.position].decode()

    def value(self, kind: int) -> Any:
        if kind == _STRING:
            return self.string()
        if kind != _ARRAY:
            return self.unpack(_SCALARS[kind])[0]
        item, count = self.unpack("IQ")
        if item in _SCALARS:
            return list(self.unpack(f"{count}{_SCALARS[item]}"))
        return [self.value(item) for _ in range(count)]


class GGUFFile:
    """A memory-mapped GGUF file, read in full only where tensors are used."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as file:
            # Copy-on-write only because PyTorch warns about read-only buffers.
            self._data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
        cursor = _Cursor(self._data)
        magic, version = cursor.unpack("4sI")
        if magic != _MAGIC or version not in _VERSIONS:
            raise ValueError(f"{self.path} is not a GGUF version 2 or 3 file")
        num_tensors, num_metadata = cursor.unpack("QQ")
        self.metadata: dict[str, Any] = {}
        for _ in range(num_metadata):
            key = cursor.string()
            self.metadata[key] = cursor.value(cursor.integer("I"))
        self.tensors: dict[str, GGUFTensor] = {}
        for _ in range(num_tensors):
            name = cursor.string()
            shape = cursor.unpack(f"{cursor.integer('I')}Q")[::-1]
            type_id, offset = cursor.unpack("IQ")
            self.tensors[name] = GGUFTensor(name, shape, type_id, offset)
        # Offsets count from the first aligned byte after the table.
        alignment = self.metadata.get("general.alignment", 32)
        self._start = -(-cursor.position // alignment) * alignment
        if self.metadata.get("split.count", 1) > 1:
            raise ValueError(f"{self.path} is one part of a split GGUF")

    def check_architecture(self, expected: str) -> None:
        """Raise ``ValueError`` unless the file holds llama.cpp's ``expected``."""
        architecture = self.metadata.get("general.architecture")
        if architecture != expected:
            raise ValueError(
                f"{self.path} holds {architecture!r}, expected {expected!r}"
            )

    def read(self, tensor: GGUFTensor, size: int) -> Tensor:
        """Return the tensor's first ``size`` bytes as a view of the mapped file."""
        return torch.frombuffer(
            self._data,
            dtype=torch.uint8,
            count=size,
            offset=self._start + tensor.offset,
        )
