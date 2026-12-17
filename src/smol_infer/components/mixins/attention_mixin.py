from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

import torch


class CacheRetention(str, Enum):
    FULL = "full"
    SLIDING = "sliding"
    RECURRENT = "recurrent"


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class CacheSpec:
    tensors: tuple[TensorSpec, ...]
    retention: CacheRetention
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def grouping_key(self) -> tuple:
        return (self.retention, frozenset(self.metadata.items()))


class AttentionMixin(ABC):
    @abstractmethod
    def get_cache_specs(self) -> CacheSpec:
        """Describe the attention module's cache tensors."""
        raise NotImplementedError
