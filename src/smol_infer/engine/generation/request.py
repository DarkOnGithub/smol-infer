from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from smol_infer.config.sampling_params import GREEDY, SamplingParams
from smol_infer.engine.cache.block_hash import hash_block
from smol_infer.engine.cache.request_cache import RequestCache


class RequestStatus(str, Enum):
    WAITING = "waiting"
    ACTIVE = "active"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class ForwardKind(str, Enum):
    DECODE = "decode"
    PREFILL = "prefill"
    MIXED = "mixed"


@dataclass(slots=True)
class RequestStats:
    """Measurements of one request, which never affect scheduling or output."""

    arrived_at: float
    # First admission; readmission after an eviction does not change it.
    admitted_at: float | None = None
    output_timestamps: list[float] = field(default_factory=list)
    evictions: int = 0
    # Cached tokens lost to evictions, minus those later found in the prefix
    # cache; the rest are processed again.
    recomputed_tokens: int = 0
    # Tokens skipped by prefix hits, including after evictions.
    prefix_hit_tokens: int = 0
    # Tokens the drafter proposed, and how many of them the model agreed with.
    drafted_tokens: int = 0
    accepted_tokens: int = 0


@dataclass(slots=True)
class RequestState:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: frozenset[int]
    status: RequestStatus
    stats: RequestStats
    output_token_ids: list[int]
    # Whether one more output was sampled, but has not reached the host yet.
    has_unread_output: bool = False
    sampling: SamplingParams = GREEDY
    # Prompt lengths where the caller expects other prompts to diverge.
    cache_breakpoints: tuple[int, ...] = ()
    cache: RequestCache | None = None
    rejection_reason: str | None = None
    # Known tokens to process before the next sample. Eviction adds the tokens
    # generated so far, which are recomputed as if they were prompt.
    prefill_length: int = field(init=False)
    # Whatever the engine's drafter keeps for this request.
    draft: Any = field(default=None, repr=False)
    # One chained hash per known full block; stays empty without prefix caching.
    block_hashes: list[bytes] = field(default_factory=list, repr=False)
    # Arrival order: older requests keep their cache ahead of younger ones.
    _sequence: int = 0
    _queue_bypasses: int = 0
    _evicted_seq_len: int = 0
    # Lengths where another request could use this one's recurrent state.
    _state_stops: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.prefill_length = len(self.prompt_token_ids)

    @property
    def known_length(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_sampled(self) -> int:
        """Outputs sampled so far, including one that the host cannot read yet."""
        return len(self.output_token_ids) + self.has_unread_output

    def known_tokens(self, start: int, stop: int) -> tuple[int, ...]:
        """Return tokens of the prompt followed by the output."""
        prompt_length = len(self.prompt_token_ids)
        token_ids = self.prompt_token_ids[start:stop]
        if stop > prompt_length:
            token_ids += tuple(
                self.output_token_ids[
                    max(0, start - prompt_length) : stop - prompt_length
                ]
            )
        return token_ids

    def hash_blocks(self, seq_len: int, block_size: int) -> None:
        """Extend ``block_hashes`` over the full blocks of the first ``seq_len``."""
        for index in range(len(self.block_hashes), seq_len // block_size):
            token_ids = self.known_tokens(index * block_size, (index + 1) * block_size)
            parent = self.block_hashes[-1] if self.block_hashes else b""
            self.block_hashes.append(hash_block(parent, token_ids))

    @property
    def is_prefilling(self) -> bool:
        """Whether known tokens remain unprocessed. Requires an admitted cache."""
        return self.cache.cached_seq_len < self.prefill_length


@dataclass(frozen=True, slots=True)
class WorkItem:
    state: RequestState
    # A decoding request adds its newest token, plus any drafts to verify.
    token_count: int
    sample: bool
    # Fixed at planning time; the live cursor moves when the forward commits.
    is_prefill: bool


@dataclass(frozen=True, slots=True)
class BatchPlan:
    kind: ForwardKind
    work: tuple[WorkItem, ...]

    @property
    def token_count(self) -> int:
        return sum(item.token_count for item in self.work)
