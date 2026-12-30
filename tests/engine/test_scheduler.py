import random

import pytest
import torch

from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation.request import (
    ForwardKind,
    RequestState,
    RequestStats,
    RequestStatus,
)
from smol_infer.engine.generation.scheduler import Scheduler


class FakeCache:
    def __init__(self):
        self.cached_seq_len = 0


class FakeCacheManager:
    """A cache that never fills, for tests of token and request budgets."""

    group_capacities = (1,)
    group_count = 1
    group_usage = (0,)
    prefix_caching = False
    needs_state_snapshots = False

    def create_request_cache(self):
        return FakeCache()

    def capacity_bound(self, max_seq_len):
        return (0,)

    def additional_blocks(self, request_cache, num_new_tokens):
        return (0,)


class FakeLayer:
    def __init__(self, retention):
        self.specs = CacheSpec((TensorSpec("state", (1,), torch.float32),), retention)

    def get_cache_specs(self):
        return self.specs


def make_manager(num_blocks, max_requests=None, prefix_caching=False):
    """One block per token, plus two per request if ``max_requests`` is given."""
    layers = [FakeLayer(CacheRetention.FULL)]
    if max_requests is not None:
        layers.append(FakeLayer(CacheRetention.RECURRENT))
    config = CacheConfig(
        num_blocks=num_blocks,
        block_size=1,
        max_requests=max_requests or 1,
        enable_prefix_caching=prefix_caching,
        num_state_snapshots=2,
    )
    return CacheManager(layers, config, device="cpu")


def run_round(scheduler):
    """Run one round as the engine would, returning the tokens per request."""
    scheduler.admit_waiting(0.0)
    served = {}
    for plan in scheduler.plan_round():
        for item in plan.work:
            state = item.state
            scheduler.cache_manager.reserve(state.cache, item.token_count)
            scheduler.commit(item)
            served[state.request_id] = item.token_count
            if item.sample:
                state.output_token_ids.append(0)
                if len(state.output_token_ids) == state.max_new_tokens:
                    state.status = RequestStatus.FINISHED
                    scheduler.release(state)
    return served


def make_state(request_id, prompt=(1, 2), *, output=(), max_new_tokens=100):
    return RequestState(
        request_id=request_id,
        prompt_token_ids=tuple(prompt),
        max_new_tokens=max_new_tokens,
        stop_token_ids=frozenset(),
        status=RequestStatus.WAITING,
        stats=RequestStats(arrived_at=0.0),
        output_token_ids=list(output),
    )


def test_admission_checks_every_group_and_bounds_queue_bypasses():
    scheduler = Scheduler(
        make_manager(4, max_requests=2),
        SchedulerConfig(
            max_active_requests=5,
            max_prefill_requests=5,
            max_queue_bypasses=1,
        ),
    )
    occupant = make_state("occupant", range(3))
    head = make_state("head", range(2))
    bypass = make_state("bypass", range(1))
    tail = make_state("tail", range(1))
    for state in (occupant, head, bypass, tail):
        scheduler.enqueue(state)

    scheduler.admit_waiting(1.0)
    assert occupant.status == RequestStatus.ACTIVE
    assert bypass.status == RequestStatus.ACTIVE
    assert head._queue_bypasses == 1
    assert head.status == tail.status == RequestStatus.WAITING
    # Nothing has run yet, so only commitments stop a third admission.
    assert scheduler.cache_manager.group_usage == (0, 0)
    assert scheduler.committed_blocks == (4, 4)

    scheduler.release(occupant)
    scheduler.admit_waiting(2.0)
    assert head.status == RequestStatus.ACTIVE
    assert tail.status == RequestStatus.WAITING  # group 1 is full, group 0 is not
    scheduler.release(bypass)
    scheduler.admit_waiting(3.0)
    assert tail.status == RequestStatus.ACTIVE
    assert scheduler.committed_blocks == (3, 4)


def test_blocked_queue_still_admits_late_arrivals_and_freed_capacity():
    scheduler = Scheduler(
        make_manager(4),
        SchedulerConfig(
            max_active_requests=8, max_prefill_requests=8, max_queue_bypasses=8
        ),
    )
    occupant = make_state("occupant", range(3))
    head = make_state("head", range(4))
    large = make_state("large", range(2))
    for state in (occupant, head, large):
        scheduler.enqueue(state)
    scheduler.admit_waiting(1.0)
    assert head.status == large.status == RequestStatus.WAITING

    late = make_state("late", range(1))
    scheduler.enqueue(late)
    scheduler.admit_waiting(2.0)
    assert late.status == RequestStatus.ACTIVE
    assert large.status == RequestStatus.WAITING

    scheduler.release(occupant)
    scheduler.admit_waiting(3.0)
    assert large.status == RequestStatus.ACTIVE
    assert head.status == RequestStatus.WAITING
    assert scheduler.committed_blocks == (3,)


def test_cancelling_a_waiting_request_keeps_the_rest_admissible():
    scheduler = Scheduler(
        make_manager(2),
        SchedulerConfig(
            max_active_requests=8, max_prefill_requests=8, max_queue_bypasses=8
        ),
    )
    occupant = make_state("occupant", range(1))
    head, first, second = (make_state(name, range(2)) for name in ("h", "a", "b"))
    for state in (occupant, head, first, second):
        scheduler.enqueue(state)
    scheduler.admit_waiting(1.0)
    scheduler.cancel_waiting(first)
    small = make_state("small", range(1))
    scheduler.enqueue(small)

    scheduler.admit_waiting(2.0)

    assert small.status == RequestStatus.ACTIVE
    assert head.status == second.status == RequestStatus.WAITING


def test_youngest_waits_before_eviction_and_requeues_behind_older_requests():
    scheduler = Scheduler(make_manager(4), SchedulerConfig())
    oldest = make_state("oldest", range(2))
    head = make_state("head", range(4))
    bypass = make_state("bypass", range(1))
    for state in (oldest, head, bypass):
        scheduler.enqueue(state)

    assert run_round(scheduler) == {"oldest": 2, "bypass": 1}
    # One block is left. The youngest goes without, but keeps its progress.
    assert run_round(scheduler) == {"oldest": 1}
    assert bypass.stats.evictions == 0
    assert bypass.cache.cached_seq_len == 1

    assert run_round(scheduler) == {"oldest": 1}
    assert bypass.status == RequestStatus.WAITING
    assert (bypass.stats.evictions, bypass.stats.recomputed_tokens) == (1, 1)
    assert bypass.prefill_length == 2  # one prompt token and one output token
    assert list(scheduler._waiting) == [head, bypass]


def test_request_evicted_during_prefill_restarts_its_prompt():
    scheduler = Scheduler(make_manager(6), SchedulerConfig(prefill_chunk_size=1))
    older = make_state("older", range(1), max_new_tokens=6)
    prompt = make_state("prompt", range(4), max_new_tokens=1)
    scheduler.enqueue(older)
    run_round(scheduler)
    scheduler.enqueue(prompt)
    while prompt.stats.evictions == 0:
        assert run_round(scheduler)["older"] == 1
    assert prompt.output_token_ids == []
    assert prompt.stats.recomputed_tokens == 2
    assert prompt.prefill_length == 4

    while scheduler.active_count or scheduler.waiting_count:
        assert run_round(scheduler)
    assert len(older.output_token_ids) == 6
    assert len(prompt.output_token_ids) == 1


@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
@pytest.mark.parametrize("max_batch_requests", [1, 2, 8])
@pytest.mark.parametrize("max_requests", [None, 1, 3])
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_every_round_progresses_until_all_requests_finish(
    execution_mode, max_batch_requests, max_requests, prefix_caching
):
    rng = random.Random(7)
    for _ in range(20):
        manager = make_manager(12, max_requests, prefix_caching)
        scheduler = Scheduler(
            manager,
            SchedulerConfig(
                max_batch_requests=max_batch_requests,
                prefill_chunk_size=3,
                max_queue_bypasses=1,
                execution_mode=execution_mode,
            ),
        )
        states = [
            make_state(
                str(index),
                range(rng.randint(1, 6)),
                max_new_tokens=rng.randint(1, 6),
            )
            for index in range(8)
        ]
        for state in states:
            scheduler.enqueue(state)
        while scheduler.active_count or scheduler.waiting_count:
            assert run_round(scheduler)
        assert all(len(s.output_token_ids) == s.max_new_tokens for s in states)
        assert states[0].stats.evictions == 0
        assert manager.group_usage == (0,) * manager.group_count


def test_shared_blocks_are_committed_once_and_survive_a_sharers_eviction():
    # Too small for both prompts unless they share blocks.
    scheduler = Scheduler(make_manager(6, prefix_caching=True), SchedulerConfig())
    older = make_state("older", range(4))
    scheduler.enqueue(older)
    run_round(scheduler)
    younger = make_state("younger", range(4))
    scheduler.enqueue(younger)
    scheduler.admit_waiting(1.0)
    # Three shared blocks, the last prompt block of each, and older's next output.
    assert younger.stats.prefix_hit_tokens == 3
    assert scheduler.committed_blocks == (6,)

    while younger.stats.evictions == 0:
        assert "older" in run_round(scheduler)
    assert older.stats.evictions == 0
    assert scheduler.cache_manager.group_usage == (older.cache.cached_seq_len,)


def test_waiting_request_fits_once_the_blocks_it_shares_are_computed():
    scheduler = Scheduler(
        make_manager(9, prefix_caching=True),
        SchedulerConfig(prefill_chunk_size=2, max_queue_bypasses=8),
    )
    source = make_state("source", range(5))
    head = make_state("head", range(100, 109))
    sharer = make_state("sharer", range(5))
    for state in (source, head, sharer):
        scheduler.enqueue(state)
    run_round(scheduler)
    assert sharer.status == RequestStatus.WAITING
    while sharer.status == RequestStatus.WAITING:
        run_round(scheduler)
    assert head.status == RequestStatus.WAITING
    assert source.status == RequestStatus.ACTIVE and source.stats.evictions == 0


@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
@pytest.mark.parametrize("max_requests", [None, 8])
def test_burst_computes_a_shared_prefix_once(execution_mode, max_requests):
    scheduler = Scheduler(
        make_manager(100, max_requests, prefix_caching=True),
        SchedulerConfig(prefill_chunk_size=8, execution_mode=execution_mode),
    )
    states = [
        make_state(str(i), [*range(12), 100 + i, 200], max_new_tokens=1)
        for i in range(4)
    ]
    for state in states:
        scheduler.enqueue(state)
    processed = 0
    while scheduler.active_count or scheduler.waiting_count:
        processed += sum(run_round(scheduler).values())
    assert [state.stats.prefix_hit_tokens for state in states] == [0, 12, 12, 12]
    assert processed == 14 + 3 * 2


def test_waiting_ends_when_the_leading_request_is_gone():
    scheduler = Scheduler(
        make_manager(100, prefix_caching=True), SchedulerConfig(prefill_chunk_size=4)
    )
    leader = make_state("leader", range(12))
    follower = make_state("follower", range(12))
    scheduler.enqueue(leader)
    scheduler.enqueue(follower)
    assert run_round(scheduler) == {"leader": 4}
    scheduler.release(leader)
    assert run_round(scheduler) == {"follower": 4}
    assert follower.stats.prefix_hit_tokens == 4


def test_short_shared_prefix_does_not_delay_a_request():
    scheduler = Scheduler(make_manager(100, prefix_caching=True), SchedulerConfig())
    for name, start in (("a", 100), ("b", 200)):
        scheduler.enqueue(make_state(name, [1, 2, *range(start, start + 10)]))
    assert run_round(scheduler) == {"a": 12, "b": 12}


def test_readmission_recomputes_only_tokens_missing_from_the_prefix_cache():
    scheduler = Scheduler(make_manager(8, prefix_caching=True), SchedulerConfig())
    state = make_state("evicted", range(5))
    scheduler.enqueue(state)
    run_round(scheduler)
    scheduler._evict(state)
    assert state.stats.recomputed_tokens == 5
    # The sampled token is still unprocessed, so all five cached ones are reusable.
    assert run_round(scheduler) == {"evicted": 1}
    assert state.stats.recomputed_tokens == 0
    assert state.stats.prefix_hit_tokens == 5


def test_partial_prompt_finishes_before_later_ones_start():
    scheduler = Scheduler(
        FakeCacheManager(), SchedulerConfig(max_round_tokens=6, max_forward_tokens=6)
    )
    for name in "abc":
        scheduler.enqueue(make_state(name, prompt=range(8)))
    scheduler.admit_waiting(1.0)

    served = []
    for _ in range(4):
        (plan,) = scheduler.plan_round()
        served.append({item.state.request_id: item.token_count for item in plan.work})
        for item in plan.work:
            item.state.cache.cached_seq_len += item.token_count
            if item.sample:
                item.state.status = RequestStatus.FINISHED
    assert served == [{"a": 6}, {"a": 2, "b": 4}, {"b": 4, "c": 2}, {"c": 6}]


def test_decoders_rotate_through_one_slot():
    manager = FakeCacheManager()
    scheduler = Scheduler(
        manager,
        SchedulerConfig(
            max_active_requests=8,
            max_prefill_requests=8,
            max_batch_requests=1,
            max_round_tokens=1,
            max_forward_tokens=1,
            prefill_chunk_size=1,
        ),
    )
    decoders = [make_state(f"decode-{index}", output=(5,)) for index in range(3)]
    for state in decoders:
        scheduler.enqueue(state)
    scheduler.admit_waiting(1.0)
    for state in decoders:
        state.cache.cached_seq_len = len(state.prompt_token_ids)

    served = []
    for _ in range(4):
        plan = scheduler.plan_round()[0]
        served.append(plan.work[0].state.request_id)
        plan.work[0].state.cache.cached_seq_len += plan.work[0].token_count
    assert served == ["decode-0", "decode-1", "decode-2", "decode-0"]


@pytest.mark.parametrize(
    "limits",
    [
        {"max_round_tokens": 1},
        {"max_forward_tokens": 1},
        {"max_batch_requests": 1},
        {"max_round_tokens": 1, "execution_mode": "split"},
    ],
)
def test_decode_and_prefill_alternate_when_a_round_fits_only_one(limits):
    scheduler = Scheduler(
        FakeCacheManager(), SchedulerConfig(prefill_chunk_size=1, **limits)
    )
    decoder = make_state("decoder", output=(5,))
    prefill = make_state("prefill", prompt=(3, 4, 6))
    scheduler.enqueue(decoder)
    scheduler.enqueue(prefill)
    scheduler.admit_waiting(1.0)
    decoder.cache.cached_seq_len = len(decoder.prompt_token_ids)

    served = []
    for _ in range(4):
        (plan,) = scheduler.plan_round()
        (item,) = plan.work
        served.append(item.state.request_id)
        item.state.cache.cached_seq_len += item.token_count
    assert served == ["prefill", "decoder", "prefill", "decoder"]


@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
def test_arriving_long_prompts_do_not_delay_decode_or_exceed_prefill_limit(
    execution_mode,
):
    scheduler = Scheduler(
        FakeCacheManager(),
        SchedulerConfig(
            max_round_tokens=16,
            max_forward_tokens=16,
            max_prefill_tokens=6,
            prefill_chunk_size=4,
            execution_mode=execution_mode,
        ),
    )
    decoder = make_state("decoder", output=(5,))
    scheduler.enqueue(decoder)
    scheduler.admit_waiting(0.0)
    decoder.cache.cached_seq_len = len(decoder.prompt_token_ids)

    prompts = [make_state(f"long-{i}", prompt=range(40)) for i in range(3)]
    for round_index in range(8):
        if round_index < len(prompts):
            scheduler.enqueue(prompts[round_index])
        scheduler.admit_waiting(float(round_index))
        work = [item for plan in scheduler.plan_round() for item in plan.work]
        assert sum(item.state is decoder for item in work) == 1
        prefill_counts = [item.token_count for item in work if item.is_prefill]
        # The first round has one prompt, so its per-request chunk is the limit.
        assert sum(prefill_counts) == (4 if round_index == 0 else 6)
        assert max(prefill_counts) <= 4
        for item in work:
            item.state.cache.cached_seq_len += item.token_count
    # Later arrivals only get what the oldest prompt's full chunks leave over.
    assert prompts[0].cache.cached_seq_len == 8 * 4


def test_split_forwards_enforce_forward_and_round_budgets_separately():
    manager = FakeCacheManager()
    scheduler = Scheduler(
        manager,
        SchedulerConfig(
            max_active_requests=4,
            max_prefill_requests=2,
            max_batch_requests=2,
            max_round_tokens=6,
            max_forward_tokens=2,
            prefill_chunk_size=2,
            execution_mode="split",
        ),
    )
    states = [
        make_state("decode-a", output=(1,)),
        make_state("decode-b", output=(1,)),
        make_state("prefill-a", prompt=(1, 2, 3, 4)),
        make_state("prefill-b", prompt=(4, 3, 2, 1)),
    ]
    for state in states[:2]:
        scheduler.enqueue(state)
        scheduler.admit_waiting(1.0)
        state.cache.cached_seq_len = len(state.prompt_token_ids)
    for state in states[2:]:
        scheduler.enqueue(state)
    scheduler.admit_waiting(2.0)

    plans = scheduler.plan_round()
    assert [plan.kind for plan in plans] == [ForwardKind.DECODE, ForwardKind.PREFILL]
    assert all(plan.token_count <= 2 for plan in plans)
    assert all(len(plan.work) <= 2 for plan in plans)
    assert sum(plan.token_count for plan in plans) <= 6


@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
def test_prefill_limit_applies_only_while_a_decoder_is_ready(execution_mode):
    scheduler = Scheduler(
        FakeCacheManager(),
        SchedulerConfig(
            max_round_tokens=16,
            max_forward_tokens=16,
            max_prefill_tokens=4,
            prefill_chunk_size=8,
            execution_mode=execution_mode,
        ),
    )
    first, second = (make_state(name, prompt=range(40)) for name in "ab")
    scheduler.enqueue(first)
    scheduler.enqueue(second)
    scheduler.admit_waiting(1.0)

    def prefill_tokens():
        return sum(
            item.token_count
            for plan in scheduler.plan_round()
            for item in plan.work
            if item.is_prefill
        )

    assert prefill_tokens() == 16
    first.cache.cached_seq_len = len(first.prompt_token_ids)
    assert prefill_tokens() == 4


def test_prefill_limit_applies_on_a_prefill_turn_while_a_decoder_waits():
    scheduler = Scheduler(
        FakeCacheManager(),
        SchedulerConfig(max_batch_requests=1, max_prefill_tokens=4),
    )
    decoder = make_state("decoder", output=(5,))
    prefill = make_state("prefill", prompt=range(40))
    scheduler.enqueue(decoder)
    scheduler.enqueue(prefill)
    scheduler.admit_waiting(1.0)
    decoder.cache.cached_seq_len = len(decoder.prompt_token_ids)

    (plan,) = scheduler.plan_round()
    assert [(item.state, item.token_count) for item in plan.work] == [(prefill, 4)]


@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
def test_prefill_progresses_when_decoders_saturate_the_round(execution_mode):
    manager = FakeCacheManager()
    scheduler = Scheduler(
        manager,
        SchedulerConfig(
            max_active_requests=3,
            max_prefill_requests=3,
            max_batch_requests=2,
            max_round_tokens=2,
            max_forward_tokens=2,
            prefill_chunk_size=4,
            execution_mode=execution_mode,
        ),
    )
    decoders = [
        make_state("decode-a", output=(1,)),
        make_state("decode-b", output=(1,)),
    ]
    prefill = make_state("prefill", prompt=(1, 2, 3, 4))
    for state in (*decoders, prefill):
        scheduler.enqueue(state)
    scheduler.admit_waiting(1.0)
    for state in decoders:
        state.cache.cached_seq_len = len(state.prompt_token_ids)

    served = []
    for _ in range(3):
        work = [item for plan in scheduler.plan_round() for item in plan.work]
        served.append([(item.state.request_id, item.token_count) for item in work])
        for item in work:
            item.state.cache.cached_seq_len += item.token_count
    assert served == [
        [("decode-a", 1), ("prefill", 1)],
        [("decode-b", 1), ("prefill", 1)],
        [("decode-a", 1), ("prefill", 1)],
    ]
