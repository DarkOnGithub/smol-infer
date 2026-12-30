import pytest
import torch
from transformers import PretrainedConfig

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.engine_config import EngineConfig
from smol_infer.config.sampling_params import SamplingParams
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import ForwardKind, GenerationEngine, RequestStatus
from smol_infer.model import Qwen3_5
from smol_infer.telemetry import Telemetry
from tests.forward import single_forward

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


@pytest.fixture(scope="module", autouse=True)
def single_threaded_reference():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_model(layer_types, tie_word_embeddings=True, head_dim=4):
    config = PretrainedConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        partial_rotary_factor=0.5,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=3,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=tie_word_embeddings,
    )
    with torch.random.fork_rng():
        torch.manual_seed(29)
        return Qwen3_5(config=EngineConfig(config), prefix="").eval()


def make_manager(model, blocks=16, block_size=2, prefix_caching=False):
    return CacheManager(
        model.cache_layers(),
        CacheConfig(
            num_blocks=blocks,
            block_size=block_size,
            enable_prefix_caching=prefix_caching,
        ),
        device=next(model.parameters()).device,
    )


def isolated_greedy(model, prompt, count):
    tokens = []
    logits = []
    device = next(model.parameters()).device
    for _ in range(count):
        sequence = torch.tensor(prompt + tokens, dtype=torch.long, device=device)
        positions = torch.arange(sequence.numel(), device=device)
        hidden = single_forward(model, sequence, positions)
        next_logits = model.compute_logits(hidden[-1])
        logits.append(next_logits.detach().clone())
        top_values = torch.topk(next_logits, 2).values
        assert top_values[0] > top_values[1]
        tokens.append(int(next_logits.argmax(dim=-1).item()))
    return tokens, logits


@pytest.mark.parametrize(
    "layer_types",
    [
        ["full_attention"],
        ["linear_attention"],
        ["linear_attention", "full_attention"],
    ],
    ids=["full", "recurrent", "hybrid"],
)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
@torch.inference_mode()
def test_chunked_generation_matches_isolated_logits_and_greedy_tokens(
    layer_types, device, execution_mode
):
    model = make_model(layer_types).to(device)
    manager = make_manager(model)
    prompt = [2, 7, 11, 3, 5]
    expected_tokens, expected_logits = isolated_greedy(model, prompt, 4)
    observed_logits = []
    compute_logits = model.compute_logits

    def record_logits(hidden):
        logits = compute_logits(hidden)
        observed_logits.append(logits.detach().clone())
        return logits

    model.compute_logits = record_logits
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=2,
            max_prefill_requests=2,
            max_batch_requests=2,
            max_round_tokens=4,
            max_forward_tokens=4,
            prefill_chunk_size=2,
            max_seq_len=len(prompt) + 4,
            execution_mode=execution_mode,
        ),
        telemetry=Telemetry(),
    )
    state = engine.submit("one", prompt, 4)
    emitted = []
    while engine.has_pending:
        emitted.extend(engine.step())

    assert [output.request_id for output in emitted] == ["one"] * 4
    assert [output.token_id for output in emitted] == expected_tokens
    assert state.output_token_ids == expected_tokens
    assert state.status == RequestStatus.FINISHED
    assert state.cache is None
    assert len(observed_logits) == 4
    records = engine.telemetry.forwards
    assert all(record.execution_duration > 0 for record in records)
    for record in records:
        host = record.host
        assert host.dispatch > 0 and host.wait >= 0 and host.commit > 0
        assert host.reserve + host.prepare + host.dispatch <= record.duration
    # Cache telemetry accounts for every block the request ever held.
    allocated = tuple(map(sum, zip(*(r.cache.blocks_allocated for r in records))))
    assert allocated == engine.telemetry.peak_group_usage
    assert allocated == records[-1].cache.group_usage
    for actual, expected in zip(observed_logits, expected_logits):
        torch.testing.assert_close(actual.squeeze(0), expected, atol=3e-5, rtol=3e-5)
    assert [record.kind for record in records[:3]] == [
        ForwardKind.PREFILL,
        ForwardKind.PREFILL,
        ForwardKind.PREFILL,
    ]
    assert [record.token_count for record in records] == [2, 2, 1, 1, 1, 1]
    assert len(state.stats.output_timestamps) == 4
    engine.close()


@torch.inference_mode()
def test_execution_duration_excludes_retirement_poll_delay(monkeypatch):
    model = make_model(["full_attention"])
    manager = make_manager(model)
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=1,
            max_prefill_requests=1,
            max_round_tokens=4,
            max_forward_tokens=4,
            prefill_chunk_size=4,
            max_seq_len=8,
        ),
        telemetry=Telemetry(),
    )
    engine.submit("timed", [1, 2, 3], 1)
    assert engine.submit_forward()
    submitted = engine._inflight
    assert submitted is not None
    monkeypatch.setattr(
        "smol_infer.engine.generation.generation.perf_counter",
        lambda: submitted.started_at + 100.0,
    )

    engine.retire_forward(wait=True)

    record = engine.telemetry.forwards[-1]
    assert 0 < record.execution_duration < 100.0
    assert record.duration == pytest.approx(100.0)
    engine.close()


def make_pressured_engine(model, blocks, execution_mode="mixed", prefix_caching=False):
    return GenerationEngine(
        model,
        make_manager(model, blocks=blocks, prefix_caching=prefix_caching),
        SchedulerConfig(
            max_active_requests=4,
            max_prefill_requests=4,
            max_batch_requests=4,
            max_round_tokens=8,
            max_forward_tokens=8,
            prefill_chunk_size=3,
            max_seq_len=16,
            execution_mode=execution_mode,
        ),
    )


PRESSURE_PROMPTS = [[2, 7, 11, 3], [5, 1, 9], [4, 8, 12, 6, 10], [13, 2]]


# CPU only: recomputing uses other batch shapes, so accelerator rounding may differ.
@pytest.mark.parametrize(
    "layer_types",
    [["full_attention"], ["linear_attention", "full_attention"]],
    ids=["full", "hybrid"],
)
@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
@torch.inference_mode()
def test_evicted_requests_match_isolated_greedy_tokens(layer_types, execution_mode):
    model = make_model(layer_types)
    engine = make_pressured_engine(model, blocks=8, execution_mode=execution_mode)
    states = [
        engine.submit(str(index), prompt, 8)
        for index, prompt in enumerate(PRESSURE_PROMPTS)
    ]
    emitted = []
    first_admissions = {}
    while engine.has_pending:
        emitted.extend(engine.step())
        for state in states:
            if state.stats.admitted_at is not None:
                first_admissions.setdefault(state.request_id, state.stats.admitted_at)

    assert states[0].stats.evictions == 0
    assert any(state.stats.evictions and state.output_token_ids for state in states)
    for state, prompt in zip(states, PRESSURE_PROMPTS):
        expected, _ = isolated_greedy(model, prompt, 8)
        assert state.status == RequestStatus.FINISHED
        assert state.output_token_ids == expected
        # Tokens emitted before an eviction are not published again.
        published = [o.token_id for o in emitted if o.request_id == state.request_id]
        assert published == expected
        assert state.stats.admitted_at == first_admissions[state.request_id]
    assert engine.group_usage == (0,) * len(engine.group_usage)
    engine.close()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "layer_types",
    [
        ["full_attention"],
        ["linear_attention"],
        ["linear_attention", "full_attention"],
    ],
    ids=["full", "recurrent", "hybrid"],
)
@torch.inference_mode()
def test_prefix_hits_match_cold_logits_while_sources_keep_decoding(layer_types, device):
    model = make_model(layer_types).to(device)
    shared = [2, 7, 11, 3, 5, 9, 4]
    prompts = [shared + suffix for suffix in ([1, 6, 8], [12, 6, 8], [13, 14], [15])]
    # A repeated prompt whose length is a whole number of blocks.
    prompts.append(prompts[0])
    engine = GenerationEngine(
        model,
        make_manager(model, blocks=64, prefix_caching=True),
        SchedulerConfig(prefill_chunk_size=16, max_seq_len=32),
        # Each step must only compute the logits of its own outputs.
        overlap=False,
    )
    observed = []
    compute_logits = model.compute_logits

    def record_logits(hidden):
        logits = compute_logits(hidden)
        observed.append(logits.detach().clone())
        return logits

    states = []
    for index, prompt in enumerate(prompts):
        states.append(engine.submit(str(index), prompt, 12))
        model.compute_logits = record_logits
        while not states[-1].output_token_ids:
            engine.step()
        model.compute_logits = compute_logits
        # Decoders come first in a forward, so the new prompt is the last row.
        _, (expected,) = isolated_greedy(model, prompt, 1)
        torch.testing.assert_close(observed[-1][-1], expected, atol=3e-5, rtol=3e-5)
    while engine.has_pending:
        engine.step()

    hits = [state.stats.prefix_hit_tokens for state in states]
    if layer_types == ["full_attention"]:
        assert hits == [0, 6, 6, 6, 8]
    elif layer_types == ["linear_attention"]:
        # Without KV blocks nothing reveals where prompts diverge.
        assert hits == [0, 0, 0, 0, 8]
    else:
        # The second prompt saves the state at the branch that later ones reuse.
        assert hits == [0, 0, 6, 6, 8]
    if device == "cpu":
        for state, prompt in zip(states, prompts):
            assert state.output_token_ids == isolated_greedy(model, prompt, 12)[0]
    engine.close()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "layer_types",
    [
        ["full_attention"],
        ["linear_attention"],
        ["linear_attention", "full_attention"],
    ],
    ids=["full", "recurrent", "hybrid"],
)
@torch.inference_mode()
def test_burst_follow_up_and_marked_prefixes_are_fully_reused(layer_types, device):
    model = make_model(layer_types).to(device)
    engine = GenerationEngine(
        model,
        make_manager(model, blocks=64, prefix_caching=True),
        SchedulerConfig(prefill_chunk_size=16, max_seq_len=48),
        # Each step must only compute the logits of its own outputs.
        overlap=False,
    )
    rows = []
    compute_logits = model.compute_logits

    def record_logits(hidden):
        logits = compute_logits(hidden)
        rows.extend(logits.detach().clone())
        return logits

    model.compute_logits = record_logits

    def run(prompts, new_tokens, **options):
        """Generate, checking each request's first logits against a cold run."""
        states = [
            engine.submit(f"{index}", prompt, new_tokens, **options)
            for index, prompt in enumerate(prompts)
        ]
        while engine.has_pending:
            before = {state.request_id: len(state.output_token_ids) for state in states}
            rows.clear()
            outputs = engine.step()
            for row, output in zip(list(rows), outputs):
                if before[output.request_id] == 0:
                    prompt = prompts[int(output.request_id)]
                    _, (cold,) = isolated_greedy(model, prompt, 1)
                    torch.testing.assert_close(row, cold, atol=3e-5, rtol=3e-5)
        return states

    shared = [2, 7, 11, 3, 5, 9]
    burst = run([shared + [i, 20] for i in (12, 13, 14)], 9)
    assert [state.stats.prefix_hit_tokens for state in burst] == [0, 6, 6]

    # Eight generated tokens were processed, so the last block ends the answer.
    answered = [*burst[0].prompt_token_ids, *burst[0].output_token_ids]
    (follow_up,) = run([[*answered, 21, 22]], 1)
    assert follow_up.stats.prefix_hit_tokens == 16

    marked = [4, 8, 15, 16, 23]
    run([[*marked, 1, 2, 3, 6]], 1, cache_breakpoints=(len(marked),))
    (reader,) = run([[*marked, 10, 11, 12]], 1)
    assert reader.stats.prefix_hit_tokens == 4
    engine.close()


@pytest.mark.parametrize("breakpoint", [0, 4, -1, 1.5])
def test_cache_breakpoints_must_lie_within_the_prompt(breakpoint):
    model = make_model(["full_attention"])
    engine = GenerationEngine(model, make_manager(model), SchedulerConfig())
    with pytest.raises(ValueError, match="cache_breakpoints"):
        engine.submit("id", [1, 2, 3], 1, cache_breakpoints=[breakpoint])
    engine.close()


# CPU only: hits change batch shapes too.
@pytest.mark.parametrize(
    "layer_types",
    [["full_attention"], ["linear_attention", "full_attention"]],
    ids=["full", "hybrid"],
)
@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
@torch.inference_mode()
def test_prefix_caching_under_eviction_and_reclaim_matches_isolated_tokens(
    layer_types, execution_mode
):
    model = make_model(layer_types)
    engine = make_pressured_engine(
        model, blocks=9, execution_mode=execution_mode, prefix_caching=True
    )
    prompts = [[2, 7, 11, 3, 5], *PRESSURE_PROMPTS, [2, 7, 11, 3, 9, 1]] * 2
    states = [
        engine.submit(str(index), prompt, 8) for index, prompt in enumerate(prompts)
    ]
    while engine.has_pending:
        engine.step()

    assert any(state.stats.evictions for state in states)
    assert any(state.stats.prefix_hit_tokens for state in states)
    for state, prompt in zip(states, prompts):
        assert state.output_token_ids == isolated_greedy(model, prompt, 8)[0]
    assert engine.group_usage == (0,) * len(engine.group_usage)
    engine.close()


# CPU only, for the same reason.
@pytest.mark.parametrize("execution_mode", ["mixed", "split"])
@torch.inference_mode()
def test_seeded_requests_match_alone_and_under_eviction(execution_mode):
    model = make_model(["linear_attention", "full_attention"])
    # The first request stays greedy among sampled ones. The toy model puts nearly
    # all probability on one token, so sampling needs high temperatures to show.
    params = [
        SamplingParams(temperature=0.0, top_p=0.5, seed=1),
        SamplingParams(temperature=8.0, seed=7),
        SamplingParams(temperature=12.0, top_p=0.8, seed=7),
        SamplingParams(temperature=6.0, top_p=0.9, seed=8),
    ]
    expected = []
    for prompt, sampling in zip(PRESSURE_PROMPTS, params):
        engine = make_pressured_engine(model, blocks=16, execution_mode=execution_mode)
        state = engine.submit("alone", prompt, 8, sampling=sampling)
        while engine.has_pending:
            engine.step()
        expected.append(state.output_token_ids)
        engine.close()

    engine = make_pressured_engine(model, blocks=8, execution_mode=execution_mode)
    states = [
        engine.submit(str(index), prompt, 8, sampling=sampling)
        for index, (prompt, sampling) in enumerate(zip(PRESSURE_PROMPTS, params))
    ]
    # Fail one forward that samples, so its draws are repeated.
    engine.step()
    compute_logits = model.compute_logits

    def fail_once(_hidden):
        model.compute_logits = compute_logits
        raise RuntimeError("injected sampling failure")

    model.compute_logits = fail_once
    with pytest.raises(RuntimeError, match="injected sampling failure"):
        while engine.has_pending:
            engine.step()
    while engine.has_pending:
        engine.step()

    assert any(state.stats.evictions and state.output_token_ids for state in states)
    assert [state.output_token_ids for state in states] == expected
    greedy = [isolated_greedy(model, prompt, 8)[0] for prompt in PRESSURE_PROMPTS]
    assert expected[0] == greedy[0]
    assert all(tokens != other for tokens, other in zip(expected[1:], greedy[1:]))
    engine.close()


@torch.inference_mode()
def test_evicted_waiting_request_can_be_cancelled():
    engine = make_pressured_engine(make_model(["full_attention"]), blocks=8)
    states = [
        engine.submit(str(index), prompt, 8)
        for index, prompt in enumerate(PRESSURE_PROMPTS)
    ]
    evicted = None
    while evicted is None:
        engine.step()
        evicted = next(
            (
                s
                for s in states
                if s.stats.evictions and s.status == RequestStatus.WAITING
            ),
            None,
        )
    tokens = list(evicted.output_token_ids)

    engine.cancel(evicted.request_id)
    while engine.has_pending:
        engine.step()

    assert evicted.status == RequestStatus.CANCELLED
    assert evicted.output_token_ids == tokens
    assert all(s.status == RequestStatus.FINISHED for s in states if s is not evicted)
    assert engine.group_usage == (0,)
    engine.close()


@torch.inference_mode()
def test_zero_output_and_impossible_capacity_are_rejected_without_allocation():
    model = make_model(["linear_attention", "full_attention"])
    manager = make_manager(model, blocks=2, block_size=2)
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(max_active_requests=2, max_prefill_requests=2, max_seq_len=32),
    )

    zero = engine.submit("zero", [], 0)
    impossible = engine.submit("large", [1, 2, 3], 8)
    too_long = engine.submit("too-long", [1, 2], 31)
    empty_prompt = engine.submit("empty", [], 1)
    assert zero.status == RequestStatus.FINISHED and zero.cache is None
    assert impossible.status == RequestStatus.REJECTED and impossible.cache is None
    assert too_long.status == RequestStatus.REJECTED
    assert too_long.rejection_reason == "request exceeds max_seq_len"
    assert empty_prompt.status == RequestStatus.REJECTED
    assert not engine.has_pending
    assert engine.group_usage == (0, 0)
    engine.close()


@torch.inference_mode()
def test_stop_token_is_emitted_and_finishes_request():
    model = make_model(["full_attention"])
    manager = make_manager(model)
    prompt = [4, 8, 12]
    expected, _ = isolated_greedy(model, prompt, 1)
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=1,
            max_prefill_requests=1,
            max_seq_len=12,
            prefill_chunk_size=2,
            max_round_tokens=2,
            max_forward_tokens=2,
        ),
    )
    state = engine.submit("stop", prompt, 5, stop_token_ids=expected)
    while engine.has_pending:
        engine.step()
    assert state.output_token_ids == expected
    assert state.status == RequestStatus.FINISHED
    engine.close()


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_submitted_cancellation_holds_capacity_until_forward_retires(device):
    model = make_model(["linear_attention", "full_attention"]).to(device)
    manager = make_manager(model)
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=2,
            max_prefill_requests=2,
            max_round_tokens=4,
            max_forward_tokens=4,
            prefill_chunk_size=4,
            max_seq_len=16,
        ),
    )
    state = engine.submit("cancel-me", [1, 4, 9], 3)
    assert engine.submit_forward()
    cache = state.cache
    usage = engine.group_usage
    assert cache is not None
    assert usage != (0, 0)

    engine.cancel(state.request_id)
    assert state.status == RequestStatus.CANCELLED
    assert state.cache is cache
    assert engine.group_usage == usage
    assert engine.retire_forward(wait=True) == []
    assert state.cache is None
    assert engine.group_usage == (0, 0)
    assert state.output_token_ids == []
    engine.close()


@torch.inference_mode()
def test_waiting_and_partially_prefilled_requests_can_be_cancelled():
    model = make_model(["full_attention"])
    manager = make_manager(model)
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=1,
            max_prefill_requests=1,
            max_seq_len=12,
            prefill_chunk_size=1,
            max_round_tokens=1,
            max_forward_tokens=1,
        ),
    )
    active = engine.submit("active", [1, 2, 3], 2)
    waiting = engine.submit("waiting", [4, 5], 2)
    assert engine.submit_forward()
    engine.cancel(waiting.request_id)
    assert waiting.status == RequestStatus.CANCELLED and waiting.cache is None
    engine.retire_forward(wait=True)
    assert active.cache is not None
    assert active.cache.cached_seq_len == 1
    engine.cancel(active.request_id)
    assert active.status == RequestStatus.CANCELLED and active.cache is None
    assert engine.group_usage == (0,)
    assert not engine.has_pending
    engine.close()


@torch.inference_mode()
def test_ended_requests_are_forgotten_and_their_ids_reusable():
    model = make_model(["full_attention"])
    engine = GenerationEngine(
        model,
        make_manager(model),
        SchedulerConfig(max_active_requests=1, max_prefill_requests=1, max_seq_len=8),
    )
    assert engine.submit("id", [1], 0).status == RequestStatus.FINISHED
    assert engine.submit("id", [1], 99).status == RequestStatus.REJECTED

    finished = engine.submit("id", [1, 2], 2)
    with pytest.raises(ValueError, match="already in use"):
        engine.submit("id", [1, 2], 2)
    while engine.has_pending:
        engine.step()
    assert finished.status == RequestStatus.FINISHED
    assert len(finished.output_token_ids) == 2
    engine.cancel("id")
    assert finished.status == RequestStatus.FINISHED

    submitted = engine.submit("id", [1, 2], 2)
    waiting = engine.submit("waiting", [3], 1)
    assert engine.submit_forward()
    engine.cancel("waiting")
    engine.cancel("id")
    engine.cancel("id")
    # The forward still uses the cache, so the ID stays taken until it retires.
    with pytest.raises(ValueError, match="already in use"):
        engine.submit("id", [1, 2], 2)
    engine.retire_forward(wait=True)
    assert submitted.status == waiting.status == RequestStatus.CANCELLED

    assert not engine.scheduler.states
    assert engine.group_usage == (0,)
    engine.close()


@torch.inference_mode()
def test_new_short_request_joins_an_active_decode_and_finishes_first():
    model = make_model(["full_attention"])
    manager = make_manager(model, blocks=16, block_size=2)
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=3,
            max_prefill_requests=3,
            max_batch_requests=3,
            max_round_tokens=4,
            max_forward_tokens=4,
            prefill_chunk_size=3,
            max_seq_len=12,
        ),
    )
    older = engine.submit("older", [1, 2], 5)
    engine.step()
    engine.step()
    assert len(older.output_token_ids) == 2

    short = engine.submit("short", [3, 5, 7], 1)
    emitted = engine.step()
    assert short.status == RequestStatus.FINISHED
    assert older.status == RequestStatus.ACTIVE
    assert {output.request_id for output in emitted} == {"older", "short"}
    assert len(older.output_token_ids) == 3
    assert len(short.output_token_ids) == 1
    while engine.has_pending:
        engine.step()
    engine.close()


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_split_steps_retire_decode_before_prefill_and_finish_short_request(device):
    model = make_model(["full_attention"]).to(device)
    engine = GenerationEngine(
        model,
        make_manager(model),
        SchedulerConfig(
            max_active_requests=4,
            max_prefill_requests=4,
            max_batch_requests=4,
            max_round_tokens=4,
            max_forward_tokens=4,
            prefill_chunk_size=2,
            max_seq_len=32,
            execution_mode="split",
        ),
    )
    older = engine.submit("older", [1, 2], 8)
    engine.step()
    assert older.status == RequestStatus.ACTIVE
    assert len(older.output_token_ids) == 1

    long_prefill = engine.submit("long", list(range(10, 22)), 3)
    short = engine.submit("short", [3, 5, 7], 1)
    short_outputs = []
    for _ in range(4):
        if short.status == RequestStatus.FINISHED:
            break
        old_output_count = len(older.output_token_ids)
        old_cache_length = older.cache.cached_seq_len
        prefill_cache_length = (
            long_prefill.cache.cached_seq_len if long_prefill.cache is not None else 0
        )

        outputs = engine.step()
        short_outputs.extend(
            output for output in outputs if output.request_id == "short"
        )

        assert sum(output.request_id == "older" for output in outputs) == 1
        assert len(older.output_token_ids) == old_output_count + 1
        assert older.cache.cached_seq_len == old_cache_length + 1
        assert long_prefill.cache.cached_seq_len > prefill_cache_length

    assert short.status == RequestStatus.FINISHED
    assert short.output_token_ids
    assert len(short_outputs) == 1
    assert older.status == RequestStatus.ACTIVE
    assert long_prefill.status == RequestStatus.ACTIVE
    engine.close()


@pytest.mark.parametrize(
    "layer_types", [["linear_attention"], ["linear_attention", "full_attention"]]
)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_failed_partial_forward_does_not_commit_or_publish_and_retries(
    layer_types, device
):
    model = make_model(layer_types).to(device)
    manager = make_manager(model)
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=1,
            max_prefill_requests=1,
            max_round_tokens=4,
            max_forward_tokens=4,
            prefill_chunk_size=4,
            max_seq_len=12,
        ),
    )
    prompt = [3, 6, 12]
    expected, _ = isolated_greedy(model, prompt, 2)
    state = engine.submit("retry", prompt, 2)
    original_forward = model.forward

    def fail_after_forward(*args, **kwargs):
        original_forward(*args, **kwargs)
        raise RuntimeError("injected partial-forward failure")

    model.forward = fail_after_forward
    assert engine.submit_forward()
    with pytest.raises(RuntimeError, match="injected partial-forward failure"):
        engine.retire_forward(wait=True)
    assert state.cache is not None
    assert state.cache.cached_seq_len == 0
    assert state.output_token_ids == []

    model.forward = original_forward
    while engine.has_pending:
        engine.step()
    assert state.output_token_ids == expected
    assert state.status == RequestStatus.FINISHED
    engine.close()


@torch.inference_mode()
def test_unknown_device_completion_holds_cache_until_later_stream_wait():
    model = make_model(["full_attention"])
    manager = make_manager(model)
    released = []
    release = manager.release

    def record_release(cache):
        released.append(cache)
        release(cache)

    manager.release = record_release
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=1,
            max_prefill_requests=1,
            max_seq_len=8,
            max_round_tokens=2,
            max_forward_tokens=2,
        ),
    )
    state = engine.submit("unknown", [1, 2], 2)
    assert engine.submit_forward()
    submitted = engine._inflight
    assert submitted is not None
    submitted.error = RuntimeError("event record failed")
    submitted.completion_unknown = True

    class RetryableStream:
        calls = 0

        def synchronize(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("completion has not been confirmed")

    stream = RetryableStream()
    submitted.stream = stream
    cache = state.cache
    usage = engine.group_usage
    with pytest.raises(RuntimeError, match="completion has not been confirmed"):
        engine.retire_forward(wait=True)
    assert engine._inflight is submitted
    assert state.cache is cache
    assert engine.group_usage == usage
    assert released == []

    with pytest.raises(RuntimeError, match="event record failed"):
        engine.close()
    assert stream.calls == 2
    assert state.status == RequestStatus.CANCELLED
    assert state.cache is None
    assert state.output_token_ids == []
    assert engine.group_usage == (0,)
    assert released == [cache]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
@pytest.mark.parametrize(
    "layer_types",
    [["full_attention"], ["linear_attention"], ["linear_attention", "full_attention"]],
    ids=["full", "recurrent", "hybrid"],
)
def test_replayed_forwards_match_launched_forwards(layer_types, prefix_caching):
    model = make_model(layer_types).to("cuda")
    # Batches shrink as requests finish and regrow as waiting ones join. The
    # longest histories outgrow the first recorded block count. The short requests
    # join later in mixed forwards, which share a graph despite their token counts.
    requests = [([2, 7, 11, 3, 5], 40), ([4, 9], 6), ([1] * 9, 12), ([8, 6, 3], 30)]
    requests += [([3 + n, 7, 12, 5, 9, 2][: 2 + n % 5], 2) for n in range(8)]

    def generate(device_graphs):
        engine = GenerationEngine(
            model,
            make_manager(model, blocks=96, prefix_caching=prefix_caching),
            SchedulerConfig(max_active_requests=3, max_seq_len=64),
            telemetry=Telemetry(),
            device_graphs=device_graphs,
        )
        states = [
            engine.submit(str(index), prompt, count)
            for index, (prompt, count) in enumerate(requests)
        ]
        while engine.has_pending:
            engine.step()
        engine.close()
        return [state.output_token_ids for state in states], engine

    expected, _ = generate(device_graphs=False)
    actual, engine = generate(device_graphs=True)
    assert actual == expected
    assert len(engine.runner.decode_graphs) > 1
    # One launch, one recording, and the rest are replays.
    mixed = [r for r in engine.telemetry.forwards if r.kind == ForwardKind.MIXED]
    assert len({r.token_counts for r in mixed if r.token_count <= 16}) > 2
    assert len(engine.runner.prefill_graphs) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_one_decode_graph_fits_any_history_when_attention_reads_in_place():
    # FlashInfer needs half precision and head sizes that are multiples of 64.
    model = make_model(["full_attention"], head_dim=64).to("cuda", torch.float16)

    def generate(device_graphs):
        engine = GenerationEngine(
            model,
            make_manager(model, blocks=96),
            SchedulerConfig(max_seq_len=128),
            device_graphs=device_graphs,
        )
        outputs = []
        # From one block to more than any earlier request used, and back.
        for prompt, count in [([2, 7], 20), ([5] * 60, 60), ([4, 9, 1], 8)]:
            state = engine.submit("request", prompt, count)
            while engine.has_pending:
                engine.step()
            outputs.append(state.output_token_ids)
        engine.close()
        return outputs, engine

    expected, _ = generate(device_graphs=False)
    actual, engine = generate(device_graphs=True)
    assert actual == expected
    assert len(engine.runner.decode_graphs) == 1


def run_overlapped(engine):
    """Run to the end, returning how many steps left a forward in flight."""
    count = 0
    while engine.has_pending:
        engine.step()
        count += engine._inflight is not None
    return count


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
@pytest.mark.parametrize("blocks", [96, 24], ids=["roomy", "evicting"])
@pytest.mark.parametrize(
    "layer_types",
    [["full_attention"], ["linear_attention"], ["linear_attention", "full_attention"]],
    ids=["full", "recurrent", "hybrid"],
)
def test_overlapped_forwards_match_waiting_ones(layer_types, blocks, prefix_caching):
    model = make_model(layer_types, tie_word_embeddings=False).to("cuda")
    shared = [2, 7, 11, 3]
    requests = [
        (shared + [5], 20, None),
        ([4, 9], 1, None),
        (shared + [6, 1, 8, 8, 12], 14, SamplingParams(1.0, 0.9, 3)),
        (shared + [5, 13], 17, SamplingParams(0.8, 1.0, 4)),
        ([8, 6, 3], 24, None),
    ]

    def generate(overlap, stops):
        engine = GenerationEngine(
            model,
            make_manager(model, blocks=blocks, prefix_caching=prefix_caching),
            SchedulerConfig(
                max_active_requests=4, max_batch_requests=3, max_seq_len=32
            ),
            overlap=overlap,
        )
        states = [
            engine.submit(
                str(index), prompt, count, stop, sampling=sampling or SamplingParams()
            )
            for index, ((prompt, count, sampling), stop) in enumerate(
                zip(requests, stops)
            )
        ]
        overlapped = run_overlapped(engine)
        assert not any(engine.group_usage)
        assert not engine.scheduler.states
        engine.close()
        assert (overlapped > 0) == overlap
        return [state.output_token_ids for state in states], states

    unstopped = [()] * len(requests)
    expected, states = generate(False, unstopped)
    if blocks == 24 and "full_attention" in layer_types:
        assert any(state.stats.evictions for state in states)
    assert generate(True, unstopped)[0] == expected
    # Only the host notices stop tokens, after the next forward was launched.
    stops = [tokens[len(tokens) // 2 :][:1] for tokens in expected]
    assert generate(True, stops)[0] == generate(False, stops)[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_ending_or_failing_with_two_forwards_in_flight(monkeypatch):
    model = make_model(["linear_attention", "full_attention"]).to("cuda")
    prompts = [[3, 6, 12], [5, 1, 9, 2]]
    expected = [isolated_greedy(model, prompt, 12)[0] for prompt in prompts]
    engine = GenerationEngine(model, make_manager(model), SchedulerConfig())
    kept, cancelled = (
        engine.submit(str(index), prompt, 12) for index, prompt in enumerate(prompts)
    )
    for _ in range(3):
        engine.step()
    engine.cancel("1")
    # The forward in flight still uses its blocks.
    assert cancelled.cache is not None
    engine.step()
    assert cancelled.cache is None
    assert cancelled.output_token_ids == expected[1][:3]

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    with monkeypatch.context() as patch:
        patch.setattr(engine.runner.decode_graphs, "run", fail)
        # Submitted ahead, so it only fails once it is its turn to retire.
        engine.step()
        with pytest.raises(RuntimeError, match="injected failure"):
            engine.step()
    assert engine._inflight is None
    run_overlapped(engine)
    assert kept.output_token_ids == expected[0]

    # A launch that raises must not lose or repeat the forward before it.
    again = engine.submit("again", prompts[1], 12)
    engine.step()
    with monkeypatch.context() as patch:
        patch.setattr(engine.runner, "submit", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            engine.step()
    run_overlapped(engine)
    assert again.output_token_ids == expected[1]
    engine.close()
    assert not any(engine.group_usage)
