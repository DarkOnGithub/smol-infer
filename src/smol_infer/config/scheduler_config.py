from dataclasses import dataclass
from typing import Literal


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
