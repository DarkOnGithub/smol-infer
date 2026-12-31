"""Speculative decoding must only change speed, never the output."""

import pytest
import torch

from smol_infer.config.sampling_params import GREEDY, SamplingParams
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.context import CacheContext
from smol_infer.engine.generation import (
    GenerationEngine,
    MTPDrafter,
    RequestStatus,
)
from tests.engine.test_generation import DEVICES, make_manager, make_model

LAYER_TYPES = [
    pytest.param(["full_attention"], id="full"),
    pytest.param(["linear_attention"], id="recurrent"),
    pytest.param(["linear_attention", "full_attention"], id="hybrid"),
]
PROMPTS = [[2, 7, 11, 3, 5], [4], [9, 9, 1, 30, 12, 6, 8, 21, 2], [2, 7, 11, 3, 8]]
OUTPUTS = [24, 17, 30, 21]


def make_target(layer_types, device="cpu"):
    # With tied embeddings, random weights just repeat the last token.
    model = make_model(layer_types, tie_word_embeddings=False)
    model.model_config.mtp_num_hidden_layers = 1
    with torch.random.fork_rng():
        torch.manual_seed(5)
        model.add_mtp()
    return model.to(device)


class ScriptedDrafter(MTPDrafter):
    """Replace the head's guesses with known outputs, some of them made wrong.

    A random head is almost never right, so it cannot test accepted drafts.
    """

    def __init__(self, num_tokens, outputs, noisy):
        super().__init__(num_tokens)
        self.outputs = outputs
        self.noisy = noisy

    def draft(self, states, last_tokens, sampling):
        drafts = super().draft(states, last_tokens, sampling)
        for row, state in enumerate(states):
            output = self.outputs.get(tuple(state.prompt_token_ids))
            if output is None:
                continue
            start = len(state.output_token_ids)
            for index in range(self.num_tokens):
                position = start + index
                # Requests are cut off at different lengths in the same round.
                wrong = self.noisy and (position + row) % 5 == 0
                drafts[row, index] = output[position] ^ wrong
        return drafts


def make_drafter(kind, target, num_tokens=3, sampling=GREEDY):
    if kind == "mtp":
        return MTPDrafter(num_tokens)
    # The last drafts can go past a request's length.
    states = generate(target, sampling=sampling, extra_tokens=num_tokens)
    outputs = {
        tuple(prompt): state.output_token_ids for prompt, state in zip(PROMPTS, states)
    }
    return ScriptedDrafter(num_tokens, outputs, noisy=kind == "noisy")


def generate(
    model,
    drafter=None,
    *,
    blocks=64,
    prefix_caching=False,
    sampling=GREEDY,
    stop_ids=(),
    device_graphs=True,
    prompts=PROMPTS,
    extra_tokens=0,
    **config,
):
    manager = make_manager(model, blocks, prefix_caching=prefix_caching)
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(**config),
        device_graphs=device_graphs,
        drafter=drafter,
    )
    states = [
        engine.submit(
            str(index), prompt, count + extra_tokens, stop_ids, sampling=sampling
        )
        for index, (prompt, count) in enumerate(zip(prompts, OUTPUTS))
    ]
    emitted = {state.request_id: [] for state in states}
    while engine.has_pending:
        for output in engine.step():
            emitted[output.request_id].append(output.token_id)
    for state in states:
        assert state.status == RequestStatus.FINISHED
        assert emitted[state.request_id] == state.output_token_ids
    assert not any(engine.group_usage)
    return states


def tokens(states):
    return [state.output_token_ids for state in states]


@pytest.mark.parametrize("layer_types", LAYER_TYPES)
@pytest.mark.parametrize("kind", ["exact", "noisy", "mtp"])
@pytest.mark.parametrize("num_tokens", [1, 3])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_outputs_match_plain_decoding(layer_types, kind, num_tokens, device):
    model = make_target(layer_types, device)
    expected = generate(model)
    states = generate(model, make_drafter(kind, model, num_tokens))
    assert tokens(states) == tokens(expected)
    drafted = sum(state.stats.drafted_tokens for state in states)
    accepted = sum(state.stats.accepted_tokens for state in states)
    if kind == "exact":
        assert accepted == drafted
    elif kind == "noisy":
        # Both outcomes occur, so states were rewound and kept.
        assert 0 < accepted < drafted


@pytest.mark.parametrize("kind", ["noisy", "mtp"])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_recurrent_layers_without_a_decode_can_be_rewound(kind, device, monkeypatch):
    """As for Hugging Face models, whose modules only take whole batches."""
    run_recurrent = CacheContext.run_recurrent

    def without_decode(self, layer, step, *inputs, decode=None):
        return run_recurrent(self, layer, step, *inputs)

    model = make_target(["linear_attention", "full_attention"], device)
    expected = tokens(generate(model))
    reference = generate(model, make_drafter(kind, model))
    monkeypatch.setattr(CacheContext, "run_recurrent", without_decode)
    states = generate(model, make_drafter(kind, model))
    assert tokens(states) == expected
    assert [s.stats.accepted_tokens for s in states] == [
        s.stats.accepted_tokens for s in reference
    ]


@pytest.mark.parametrize("layer_types", LAYER_TYPES)
@pytest.mark.parametrize("kind", ["noisy", "mtp"])
@torch.inference_mode()
def test_sampled_outputs_match_plain_decoding(layer_types, kind):
    model = make_target(layer_types)
    sampling = SamplingParams(temperature=0.8, top_p=0.9, seed=3)
    drafter = make_drafter(kind, model, sampling=sampling)
    states = generate(model, drafter, sampling=sampling)
    assert tokens(states) == tokens(generate(model, sampling=sampling))
    assert tokens(states) != tokens(generate(model))


@pytest.mark.parametrize("layer_types", LAYER_TYPES)
@pytest.mark.parametrize("kind", ["noisy", "mtp"])
@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
@torch.inference_mode()
def test_outputs_survive_eviction_and_prefix_reuse(layer_types, kind, prefix_caching):
    model = make_target(layer_types)
    # Two prompts share their first blocks, and all four cannot fit together.
    states = generate(
        model,
        make_drafter(kind, model),
        blocks=24,
        prefix_caching=prefix_caching,
        prefill_chunk_size=3,
    )
    assert tokens(states) == tokens(generate(model))
    if "full_attention" in layer_types:
        assert any(state.stats.evictions for state in states)


@pytest.mark.parametrize("layer_types", LAYER_TYPES)
@torch.inference_mode()
def test_later_turns_reuse_accepted_tokens(layer_types):
    """Published blocks must hold accepted tokens only, with matching states."""
    model = make_target(layer_types)
    manager = make_manager(model, 64, prefix_caching=True)
    engine = GenerationEngine(
        model, manager, SchedulerConfig(), drafter=make_drafter("noisy", model)
    )
    first = engine.submit("first", PROMPTS[2], 30)
    while engine.has_pending:
        engine.step()
    follow_up = PROMPTS[2] + first.output_token_ids + [3]
    second = engine.submit("second", follow_up, 12)
    while engine.has_pending:
        engine.step()
    assert second.stats.prefix_hit_tokens > len(PROMPTS[2])
    (expected,) = generate(model, prompts=[follow_up])
    assert second.output_token_ids == expected.output_token_ids[:12]


@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
@torch.inference_mode()
def test_accepted_stop_token_ends_the_output(prefix_caching):
    model = make_target(["linear_attention", "full_attention"])
    expected = generate(model)
    # Cut each round at a different place, including inside accepted drafts.
    for index in range(1, 9):
        stop = expected[0].output_token_ids[index]
        states = generate(
            model,
            make_drafter("exact", model),
            stop_ids=[stop],
            prefix_caching=prefix_caching,
        )
        assert tokens(states) == tokens(generate(model, stop_ids=[stop]))


@torch.inference_mode()
def test_prefill_limit_does_not_block_oldest_decoder_under_pressure():
    model = make_target(["full_attention"])
    engine = GenerationEngine(
        model,
        make_manager(model, blocks=8, block_size=1),
        SchedulerConfig(max_forward_tokens=3, max_round_tokens=4, max_prefill_tokens=1),
        drafter=make_drafter("exact", model, num_tokens=2),
    )
    oldest = engine.submit("oldest", [4], 5)
    younger = engine.submit("younger", [2, 7], 4)
    engine.step()  # Both prompts fit in one prefill.
    engine.step()  # The oldest accepts both drafts, leaving two free blocks.
    assert len(oldest.output_token_ids) == 4
    assert younger.cache.cached_seq_len == 2

    # The younger decoder rotates in but cannot fit. The oldest must be
    # allowed its full three-token decode after evicting the younger request.
    engine.step()
    assert oldest.status == RequestStatus.FINISHED
    assert younger.stats.evictions == 1
    engine.close()


@pytest.mark.parametrize("kind", ["noisy", "mtp"])
@torch.inference_mode()
def test_cancelled_and_failed_forwards_leave_other_requests_intact(kind, monkeypatch):
    model = make_target(["linear_attention", "full_attention"])
    expected = tokens(generate(model))
    engine = GenerationEngine(
        model,
        make_manager(model, 64),
        SchedulerConfig(),
        drafter=make_drafter(kind, model),
    )
    states = [
        engine.submit(str(index), prompt, count)
        for index, (prompt, count) in enumerate(zip(PROMPTS, OUTPUTS))
    ]
    for _ in range(3):
        engine.step()
    assert engine.submit_forward()
    engine.cancel("1")
    engine.retire_forward(wait=True)

    # The target fails after the drafter already ran.
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise RuntimeError("forward failed")

        patch.setattr(model, "forward", fail)
        assert engine.submit_forward()
        with pytest.raises(RuntimeError, match="forward failed"):
            engine.retire_forward(wait=True)
    while engine.has_pending:
        engine.step()
    assert states[1].status == RequestStatus.CANCELLED
    for index in (0, 2, 3):
        assert states[index].output_token_ids == expected[index]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("layer_types", LAYER_TYPES)
@pytest.mark.parametrize("kind", ["noisy", "mtp"])
@torch.inference_mode()
def test_recorded_verification_and_rewinds_match_launched_ones(layer_types, kind):
    model = make_target(layer_types, "cuda")
    recorded = make_drafter(kind, model)
    states = generate(model, recorded)
    launched = generate(model, make_drafter(kind, model), device_graphs=False)
    assert tokens(states) == tokens(launched)
    # Rewinding at the wrong length would mostly show up as fewer agreements.
    assert [s.stats.accepted_tokens for s in states] == [
        s.stats.accepted_tokens for s in launched
    ]
    assert len(recorded._steps) > 0


@torch.inference_mode()
def test_impossible_configurations_are_rejected():
    model = make_model(["full_attention"])
    manager = make_manager(model)
    with pytest.raises(ValueError, match="MTP head"):
        GenerationEngine(model, manager, SchedulerConfig(), drafter=MTPDrafter())
    target = make_target(["full_attention"])
    with pytest.raises(ValueError, match="no room for drafts"):
        GenerationEngine(
            target,
            make_manager(target),
            SchedulerConfig(max_forward_tokens=3),
            drafter=MTPDrafter(3),
        )
