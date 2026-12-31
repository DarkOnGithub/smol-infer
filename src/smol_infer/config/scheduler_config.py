from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from smol_infer.config.cache_config import CacheConfig


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    """Hard limits and policy for one continuous-generation engine.

    `max_prefill_tokens` caps prompt tokens across all requests in one round
    while any request is decoding; `prefill_chunk_size` always caps them for
    each request.
    """

    max_active_requests: int = 32
    max_prefill_requests: int = 8
    max_batch_requests: int = 32
    max_round_tokens: int = 1024
    max_forward_tokens: int = 1024
    max_prefill_tokens: int = 512
    prefill_chunk_size: int = 512
    max_seq_len: int = 4096
    max_queue_bypasses: int = 4
    execution_mode: Literal["mixed", "split"] = "mixed"

    @property
    def forward_budget(self) -> int:
        """Maximum tokens that can be processed in one forward pass."""
        return min(self.max_round_tokens, self.max_forward_tokens)

    def validate_workload(
        self, cache: CacheConfig, *, sliding: bool, num_drafts: int
    ) -> None:
        """Validate token budgets and prefill chunks for a cache workload."""
        decode_budget = min(self.max_round_tokens - 1, self.max_forward_tokens)
        if num_drafts and decode_budget < 1 + num_drafts:
            raise ValueError("scheduler token limits leave no room for drafts")
        chunk = min(self.prefill_chunk_size, self.max_forward_tokens)
        if sliding and chunk > cache.max_chunk_tokens:
            raise ValueError(
                f"prefill chunks of {chunk} tokens exceed the cache's "
                f"max_chunk_tokens ({cache.max_chunk_tokens})"
            )

    def __post_init__(self) -> None:
        positive = (
            self.max_active_requests,
            self.max_prefill_requests,
            self.max_batch_requests,
            self.max_round_tokens,
            self.max_forward_tokens,
            self.max_prefill_tokens,
            self.prefill_chunk_size,
            self.max_seq_len,
        )
        if any(type(value) is not int or value <= 0 for value in positive):
            raise ValueError("scheduler limits must be positive integers")
        if type(self.max_queue_bypasses) is not int or self.max_queue_bypasses < 0:
            raise ValueError("max_queue_bypasses must be a nonnegative integer")
        if self.execution_mode not in ("mixed", "split"):
            raise ValueError("execution_mode must be 'mixed' or 'split'")
