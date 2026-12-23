from __future__ import annotations

import logging
from bisect import bisect_left, insort
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from smol_infer.config.sampling_params import GREEDY, SamplingParams
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.block_hash import hash_block
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.request_cache import RequestCache

logger = logging.getLogger(__name__)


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
class RequestState:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: frozenset[int]
    status: RequestStatus
    arrived_at: float
    output_token_ids: list[int]
    sampling: SamplingParams = GREEDY
    # Prompt lengths where the caller expects other prompts to diverge.
    cache_breakpoints: tuple[int, ...] = ()
    cache: RequestCache | None = None
    admitted_at: float | None = None
    output_timestamps: list[float] = field(default_factory=list)
    rejection_reason: str | None = None
    # Known tokens to process before the next sample. Eviction adds the tokens
    # generated so far, which are recomputed as if they were prompt.
    prefill_length: int = field(init=False)
    evictions: int = 0
    # Cached tokens lost to evictions, minus those later found in the prefix
    # cache; the rest are processed again.
    recomputed_tokens: int = 0
    # Tokens skipped by prefix hits, including after evictions.
    prefix_hit_tokens: int = 0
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

    def hash_blocks(self, seq_len: int, block_size: int) -> None:
        """Extend ``block_hashes`` over the full blocks of the first ``seq_len``."""
        prompt_length = len(self.prompt_token_ids)
        for index in range(len(self.block_hashes), seq_len // block_size):
            start, stop = index * block_size, (index + 1) * block_size
            token_ids = self.prompt_token_ids[start:stop]
            if stop > prompt_length:
                token_ids += tuple(
                    self.output_token_ids[
                        max(0, start - prompt_length) : stop - prompt_length
                    ]
                )
            parent = self.block_hashes[-1] if self.block_hashes else b""
            self.block_hashes.append(hash_block(parent, token_ids))

    @property
    def is_prefilling(self) -> bool:
        """Whether known tokens remain unprocessed. Requires an admitted cache."""
        return self.cache.cached_seq_len < self.prefill_length


@dataclass(frozen=True, slots=True)
class WorkItem:
    state: RequestState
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


class Scheduler:
    """Admission, eviction, and fair, bounded work selection.

    Admission sets aside blocks for a request's known tokens only. Output growth
    can therefore exhaust the cache, in which case the youngest requests are
    evicted and later recomputed. The oldest active request is never evicted.
    """

    def __init__(self, cache_manager: CacheManager, config: SchedulerConfig) -> None:
        self.cache_manager = cache_manager
        self.config = config
        # Waiting and active requests, plus cancelled ones still in a forward.
        self.states: dict[str, RequestState] = {}
        # Always in arrival order, including evicted requests.
        self._waiting: deque[RequestState] = deque()
        self._next_sequence = 0
        # Waiting entries [1, _unfit_until) do not fit. That holds until a
        # release, or until a prompt block that one of them may share is ready.
        self._unfit_until = 1
        self._active: dict[str, RequestState] = {}
        self._last_decode: str | None = None
        self._last_prefill: str | None = None
        # Consulted only when a round cannot hold both decode and prefill.
        self._prefill_turn = True

    @property
    def committed_blocks(self) -> tuple[int, ...]:
        """Blocks active requests need for their known tokens and next output.

        Covers blocks they already hold, counting shared ones once. Output growth
        can push it past capacity.
        """
        totals = list(self.cache_manager.group_usage)
        for state in self._active.values():
            cached_seq_len = state.cache.cached_seq_len
            length = max(state.prefill_length, cached_seq_len + 1)
            missing = self.cache_manager.additional_blocks(
                state.cache, length - cached_seq_len
            )
            for group, amount in enumerate(missing):
                totals[group] += amount
        return tuple(totals)

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    def enqueue(self, state: RequestState) -> None:
        self.states[state.request_id] = state
        state._sequence = self._next_sequence
        self._next_sequence += 1
        self._waiting.append(state)

    def admit_waiting(self, now: float) -> None:
        """Admit feasible queue entries, allowing bounded capacity bypass."""
        if not self._waiting:
            return
        # Admitted requests allocate nothing until they run, so admission counts
        # committed blocks rather than physical ones.
        free = [
            capacity - committed
            for capacity, committed in zip(
                self.cache_manager.group_capacities, self.committed_blocks
            )
        ]
        while self._waiting and self.active_count < self.config.max_active_requests:
            partial_prefills = sum(
                state.cache is not None
                and state.status == RequestStatus.ACTIVE
                and state.is_prefilling
                for state in self._active.values()
            )
            if partial_prefills >= self.config.max_prefill_requests:
                return

            head = self._waiting[0]
            if self._fits(head, free):
                self._admit(self._waiting.popleft(), free, now)
                self._unfit_until = max(1, self._unfit_until - 1)
                continue

            if head._queue_bypasses >= self.config.max_queue_bypasses:
                return
            # Indexing from the watermark keeps a blocked round proportional to
            # new arrivals rather than to the queue length.
            bypass_index = next(
                (
                    index
                    for index in range(self._unfit_until, len(self._waiting))
                    if self._fits(self._waiting[index], free)
                ),
                None,
            )
            if bypass_index is None:
                self._unfit_until = max(1, len(self._waiting))
                return
            self._unfit_until = bypass_index
            candidate = self._waiting[bypass_index]
            del self._waiting[bypass_index]
            head._queue_bypasses += 1
            logger.debug(
                "request %s bypasses %s, which lacks cache capacity (%d of %d)",
                candidate.request_id,
                head.request_id,
                head._queue_bypasses,
                self.config.max_queue_bypasses,
            )
            self._admit(candidate, free, now)

    def release(self, state: RequestState) -> None:
        """Free an ended request's cache and forget the request."""
        if state.cache is None:
            return
        self._release_cache(state)
        del self.states[state.request_id]

    def _release_cache(self, state: RequestState) -> None:
        self.cache_manager.release(state.cache)
        state.cache = None
        del self._active[state.request_id]
        self._unfit_until = 1

    def cancel_waiting(self, state: RequestState) -> None:
        del self.states[state.request_id]
        self._waiting = deque(item for item in self._waiting if item is not state)
        self._unfit_until = 1
        state.status = RequestStatus.CANCELLED

    def plan_round(self) -> tuple[BatchPlan, ...]:
        """Plan one round whose blocks are all free, evicting if necessary.

        Evicting releases blocks, so no forward may be in flight.
        """
        ready_prefill = [
            state
            for state in self._active.values()
            if state.status == RequestStatus.ACTIVE
            and state.cache is not None
            and state.is_prefilling
        ]
        ready_decode = [
            state
            for state in self._active.values()
            if state.status == RequestStatus.ACTIVE
            and state.cache is not None
            and not state.is_prefilling
            and len(state.output_token_ids) < state.max_new_tokens
        ]
        if not ready_prefill and not ready_decode:
            return ()
        if self.cache_manager.prefix_caching:
            ready_prefill = self._share_prefixes(ready_prefill)

        # Chosen before alternation, which hides decoders that are still waiting.
        prefill_limit = (
            self.config.max_prefill_tokens
            if ready_decode
            else self.config.max_round_tokens
        )
        if ready_prefill and ready_decode and not self._round_fits_both():
            if self._prefill_turn:
                ready_decode = []
            else:
                ready_prefill = []
            self._prefill_turn = not self._prefill_turn

        mixed = self.config.execution_mode == "mixed"
        select = self._select_mixed if mixed else self._select_split
        work = self._make_room(select(ready_decode, ready_prefill, prefill_limit))
        if not work:
            # Everything selected is waiting for blocks held by older requests.
            # The oldest can always run, because it may evict all the others.
            oldest = min(self._active.values(), key=lambda state: state._sequence)
            budget = min(
                self.config.max_round_tokens,
                self.config.max_forward_tokens,
                prefill_limit,
            )
            work = self._make_room(self._select([oldest], budget, 1))

        if mixed:
            return (BatchPlan(self._kind(work), tuple(work)),)
        # Decode runs first, so prefill cannot delay its tokens.
        decode_work = tuple(item for item in work if not item.is_prefill)
        prefill_work = tuple(item for item in work if item.is_prefill)
        plans: list[BatchPlan] = []
        if decode_work:
            plans.append(BatchPlan(ForwardKind.DECODE, decode_work))
        if prefill_work:
            plans.append(BatchPlan(ForwardKind.PREFILL, prefill_work))
        return tuple(plans)

    def commit(self, item: WorkItem) -> None:
        """Record that ``item`` ran successfully, publishing its finished blocks."""
        cache = item.state.cache
        if not self.cache_manager.prefix_caching:
            cache.advance(item.token_count)
            return
        block_size = self.cache_manager.config.block_size
        first_new_block = cache.cached_seq_len // block_size
        seq_len = cache.cached_seq_len + item.token_count
        item.state.hash_blocks(seq_len, block_size)
        # One state per decoded block would crowd out those of prompts, which are
        # likelier to be repeated.
        self.cache_manager.commit(
            cache,
            item.token_count,
            item.state.block_hashes,
            keep_state=item.is_prefill,
        )
        if item.is_prefill and seq_len // block_size > first_new_block:
            self._unfit_until = 1

    def _share_prefixes(self, prefills: list[RequestState]) -> list[RequestState]:
        """Reuse newly cached blocks, then return the requests to prefill now.

        The rest wait for a request that is computing a prefix they share. Each
        waits only for one that is further ahead, or as far and older, so at
        least one request always proceeds. Waits are decided anew every round,
        so they end if that request is cancelled or evicted.
        """
        for state in prefills:
            if self._reuse_prefix(state):
                self._unfit_until = 1
        ordered = sorted(
            prefills, key=lambda state: (-state.cache.cached_seq_len, state._sequence)
        )
        waiting: set[str] = set()
        for index, state in enumerate(ordered):
            cursor = state.cache.cached_seq_len
            chunk = min(state.prefill_length - cursor, self.config.prefill_chunk_size)
            for leader in ordered[:index]:
                shared = self._shared_length(leader, state)
                # Waiting can cost a round, so it must save half a chunk or more.
                if (
                    leader.cache.cached_seq_len < shared
                    and 2 * (shared - cursor) >= chunk
                ):
                    leader._state_stops.add(shared)
                    waiting.add(state.request_id)
        return [state for state in prefills if state.request_id not in waiting]

    def _shared_length(self, leader: RequestState, state: RequestState) -> int:
        """Tokens ``state`` could reuse from ``leader``, or 0 if it has them all."""
        block_size = self.cache_manager.config.block_size
        start = state.cache.cached_seq_len // block_size
        stop = min(
            (state.prefill_length - 1) // block_size,
            leader.prefill_length // block_size,
        )
        ours, theirs = state.block_hashes, leader.block_hashes
        if start >= stop or ours[start] != theirs[start]:
            return 0
        # Hashes are chained, so every block after the first mismatch differs too.
        return block_size * bisect_left(
            range(stop), True, lo=start + 1, key=lambda i: ours[i] != theirs[i]
        )

    def _make_room(self, work: list[WorkItem]) -> list[WorkItem]:
        """Drop items without blocks, after evicting requests younger than each.

        A dropped request keeps its cache and waits. That is cheaper than
        evicting it, and an older request can still take its blocks later.
        """
        manager = self.cache_manager
        promised = [0] * manager.group_count

        def free_blocks() -> list[int]:
            return [
                capacity - used - taken
                for capacity, used, taken in zip(
                    manager.group_capacities, manager.group_usage, promised
                )
            ]

        free = free_blocks()
        runnable: set[str] = set()
        # Oldest first, so an eviction never hits a request already given blocks.
        for item in sorted(work, key=lambda item: item.state._sequence):
            state = item.state
            if state.cache is None:  # Evicted for an older item.
                continue
            needed = manager.additional_blocks(state.cache, item.token_count)
            while any(need > available for need, available in zip(needed, free)):
                youngest = max(self._active.values(), key=lambda s: s._sequence)
                if youngest is state:
                    break
                self._evict(youngest)
                # Blocks it shared with other requests are still in use.
                free = free_blocks()
            else:
                for group, need in enumerate(needed):
                    promised[group] += need
                free = free_blocks()
                runnable.add(state.request_id)
        return [item for item in work if item.state.request_id in runnable]

    def _evict(self, state: RequestState) -> None:
        """Requeue an active request.

        Readmission recomputes the tokens it no longer finds in the prefix cache.
        """
        cached_seq_len = state.cache.cached_seq_len
        self._release_cache(state)
        state.prefill_length = len(state.prompt_token_ids) + len(state.output_token_ids)
        state.evictions += 1
        state.recomputed_tokens += cached_seq_len
        state._evicted_seq_len = cached_seq_len
        state.status = RequestStatus.WAITING
        insort(self._waiting, state, key=lambda waiting: waiting._sequence)
        logger.debug(
            "evicted request %s with %d cached tokens", state.request_id, cached_seq_len
        )

    def _round_fits_both(self) -> bool:
        """Whether one round has room for a decode token and a prefill token."""
        config = self.config
        if config.execution_mode == "split":
            # Each class has its own forward, so only the round budget is shared.
            return config.max_round_tokens > 1
        return (
            min(
                config.max_round_tokens,
                config.max_forward_tokens,
                config.max_batch_requests,
            )
            > 1
        )

    def _select_mixed(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_limit: int,
    ) -> list[WorkItem]:
        budget = min(self.config.max_round_tokens, self.config.max_forward_tokens)
        slots = self.config.max_batch_requests
        # Hold back one token and one slot so decoders cannot starve prefill.
        reserved = 1 if prefills else 0
        work = self._select(decoders, budget - reserved, slots - reserved)
        # Each decoder takes exactly one token.
        prefill_budget = min(budget - len(work), prefill_limit)
        work += self._select(prefills, prefill_budget, slots - len(work))
        return work

    def _select_split(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_limit: int,
    ) -> list[WorkItem]:
        round_budget = self.config.max_round_tokens
        forward_budget = self.config.max_forward_tokens
        slots = self.config.max_batch_requests
        # Prefill has its own forward, so only a round token needs holding back.
        reserved = 1 if prefills else 0
        decode_work = self._select(
            decoders, min(round_budget - reserved, forward_budget), slots
        )
        prefill_budget = min(
            round_budget - len(decode_work), forward_budget, prefill_limit
        )
        return decode_work + self._select(prefills, prefill_budget, slots)

    def _select(
        self,
        states: Sequence[RequestState],
        token_budget: int,
        request_budget: int,
    ) -> list[WorkItem]:
        if not states:
            return []
        rotated = self._rotate(states, self._last_for(states))
        work: list[WorkItem] = []
        for state in rotated:
            if token_budget == 0 or len(work) == request_budget:
                break
            is_prefill = state.is_prefilling
            if is_prefill:
                count = self._prefill_count(state, token_budget)
                sample = state.cache.cached_seq_len + count == state.prefill_length
                self._last_prefill = state.request_id
            else:
                count = 1
                sample = True
                self._last_decode = state.request_id
            work.append(WorkItem(state, count, sample, is_prefill))
            token_budget -= count
        return work

    def _prefill_count(self, state: RequestState, token_budget: int) -> int:
        """Size a prefill chunk, ending it where a recurrent state is worth saving.

        States can only be saved between forwards, and are only reusable at block
        boundaries. The useful stops are where this prompt departs from another,
        as observed or as marked by the caller, and its last full block, for
        prompts that extend it.
        """
        cursor = state.cache.cached_seq_len
        limit = min(self.config.prefill_chunk_size, token_budget)
        end = min(state.prefill_length, cursor + limit)
        if not self.cache_manager.needs_state_snapshots:
            return end - cursor
        block_size = self.cache_manager.config.block_size
        stops = {
            length // block_size * block_size
            for length in (*state.cache_breakpoints, state.prefill_length - 1)
        }
        stop = min(
            (stop for stop in stops | state._state_stops if cursor < stop < end),
            default=None,
        )
        if stop is not None:
            return stop - cursor
        aligned = end // block_size * block_size
        # A budget smaller than a block must still make progress.
        if end < state.prefill_length and aligned > cursor:
            end = aligned
        return end - cursor

    def _last_for(self, states: Sequence[RequestState]) -> str | None:
        if states[0].is_prefilling:
            return self._last_prefill
        return self._last_decode

    @staticmethod
    def _rotate(
        states: Sequence[RequestState], last_id: str | None
    ) -> tuple[RequestState, ...]:
        if last_id is None:
            return tuple(states)
        for index, state in enumerate(states):
            if state.request_id == last_id:
                return tuple(states[index + 1 :]) + tuple(states[: index + 1])
        return tuple(states)

    @staticmethod
    def _kind(work: Sequence[WorkItem]) -> ForwardKind:
        has_prefill = any(item.is_prefill for item in work)
        has_decode = any(not item.is_prefill for item in work)
        if has_prefill and has_decode:
            return ForwardKind.MIXED
        return ForwardKind.PREFILL if has_prefill else ForwardKind.DECODE

    def blocks_to_admit(self, state: RequestState) -> tuple[int, ...]:
        """Blocks that admitting ``state`` would add to ``committed_blocks``."""
        if not self.cache_manager.prefix_caching:
            return self.cache_manager.capacity_bound(state.prefill_length)
        return self.cache_manager.admission_blocks(
            state.prefill_length, self._reusable_hashes(state)
        )

    def _reusable_hashes(self, state: RequestState) -> list[bytes]:
        block_size = self.cache_manager.config.block_size
        state.hash_blocks(state.prefill_length, block_size)
        # The last known token must run, because its logits are sampled.
        return state.block_hashes[: (state.prefill_length - 1) // block_size]

    def _fits(self, state: RequestState, free: Sequence[int]) -> bool:
        needed = self.blocks_to_admit(state)
        return all(need <= available for need, available in zip(needed, free))

    def _admit(self, state: RequestState, free: list[int], now: float) -> None:
        # Counted before the request takes its own references to shared blocks.
        needed = self.blocks_to_admit(state)
        state.cache = self.cache_manager.create_request_cache()
        if self.cache_manager.prefix_caching:
            self._reuse_prefix(state)
        state.status = RequestStatus.ACTIVE
        self._active[state.request_id] = state
        for group, amount in enumerate(needed):
            free[group] -= amount
        if state.admitted_at is not None:
            logger.debug("readmitted request %s", state.request_id)
            return
        state.admitted_at = now
        logger.debug(
            "admitted request %s after %.1f ms",
            state.request_id,
            (now - state.arrived_at) * 1000,
        )

    def _reuse_prefix(self, state: RequestState) -> bool:
        """Skip prompt tokens cached by now, returning whether there were any."""
        previous = state.cache.cached_seq_len
        # KV may outlast the saved states: another prompt diverged there.
        state._state_stops = {
            self.cache_manager.match_prefix(state.cache, self._reusable_hashes(state))
        }
        current = state.cache.cached_seq_len
        state.prefix_hit_tokens += current - previous
        state.recomputed_tokens -= max(
            0, min(current, state._evicted_seq_len) - previous
        )
        return current > previous
