"""Assistants must draft like Hugging Face's, and never change the output."""

from copy import deepcopy
from itertools import chain

import pytest
import torch
from transformers import (
    Gemma4AssistantConfig,
    Gemma4AssistantForCausalLM,
    Gemma4TextConfig,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.sampling_params import GREEDY, SamplingParams
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.engine.generation.drafting import AssistantDrafter
from smol_infer.model import ForwardContext, TransformersModel
from tests.model.hf.test_gemma4 import (
    CONFIGS,
    DEVICES,
    WINDOW,
    build,
    build_random,
    exact_norm,
    random_tokens,
    requires_cuda,
)
from tools.hf import adapt_from_hf

BLOCK_SIZE = 4
CLUSTERS, TOP_CLUSTERS = 8, 3
PROMPTS = [random_tokens(length).tolist() for length in (3, 21, 9, 38)]
# The last two share their first blocks.
PROMPTS[2] = PROMPTS[3][:9]
OUTPUTS = [24, 11, 30, 19]


def build_assistant(name, device="cpu", dtype=torch.float32):
    target = CONFIGS[name]
    shared = ("vocab_size", "head_dim", "global_head_dim", "sliding_window")
    shared += ("num_key_value_heads", "num_global_key_value_heads", "attention_k_eq_v")
    text = Gemma4TextConfig(
        **{key: target[key] for key in shared if key in target},
        hidden_size=32,
        intermediate_size=48,
        # Like E2B's, it may have fewer query heads than its target.
        num_attention_heads=2,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        num_hidden_layers=3,
        num_kv_shared_layers=3,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        max_position_embeddings=256,
    )
    config = Gemma4AssistantConfig(
        text_config=text,
        backbone_hidden_size=target["hidden_size"],
        use_ordered_embeddings=name == "e2b",
        num_centroids=CLUSTERS,
        centroid_intermediate_top_k=TOP_CLUSTERS,
    )
    assistant = build_random(Gemma4AssistantForCausalLM, config, device, dtype)
    if assistant.masked_embedding is not None:
        generator = torch.Generator().manual_seed(7)
        order = torch.randperm(target["vocab_size"], generator=generator)
        assistant.masked_embedding.token_ordering.copy_(order)
    return assistant


def adapt(hf, assistant):
    """Adapt copies that share their weights, so that both stay usable."""
    tensors = chain(
        *((*model.parameters(), *model.buffers()) for model in (hf, assistant))
    )
    shared = {id(tensor): tensor for tensor in tensors}
    return TransformersModel(deepcopy(hf, shared), deepcopy(assistant, shared))


def make_manager(model, blocks=64, prefix_caching=False):
    return CacheManager(
        model.cache_layers(),
        CacheConfig(
            num_blocks=blocks,
            block_size=BLOCK_SIZE,
            enable_prefix_caching=prefix_caching,
        ),
        device=next(model.parameters()).device,
    )


def reference_steps(hf, assistant, known, num_tokens, visible=WINDOW):
    """Draft greedily as Hugging Face's generation does, returning all logits.

    The target has processed all ``known`` tokens but the last. Sliding layers see
    ``visible`` tokens of that, up to one fewer than HF's own mask would allow.
    """
    known = known[None]
    output = hf.model(
        input_ids=known[:, :-1], use_cache=False, return_shared_kv_states=True
    )
    states = dict(output.shared_kv_states)
    states["sliding_attention"] = tuple(
        state[:, :, -visible:] for state in states["sliding_attention"]
    )
    hidden = output.last_hidden_state[:, -1:]
    token = known[:, -1:]
    position = torch.tensor([[known.shape[1] - 1]], device=known.device)
    steps = []
    for _ in range(num_tokens):
        embeddings = hf.get_input_embeddings()(token)
        result = assistant(
            inputs_embeds=torch.cat((embeddings, hidden), dim=-1),
            position_ids=position,
            shared_kv_states=states,
        )
        hidden = result.last_hidden_state
        token = result.logits.argmax(-1)
        steps.append(result.logits[0, 0])
    return torch.stack(steps)


def visible_tokens(history):
    """Return how many tokens the engine leaves in the assistant's window.

    The target's reservation comes first, and drops blocks that its next token cannot
    see. That can take the oldest token that the assistant would have seen.
    """
    dropped = max(0, history - WINDOW + 1) // BLOCK_SIZE * BLOCK_SIZE
    return min(WINDOW, history - dropped)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CONFIGS)
@torch.inference_mode()
def test_logits_match_hf_at_every_step(name, device, monkeypatch):
    monkeypatch.setattr(Gemma4RMSNorm, "forward", exact_norm)
    hf = build(name, device, torch.float64)
    assistant = build_assistant(name, device, torch.float64)
    model = adapt(hf, assistant)
    # Histories below, at, and past the window, and one of a single token.
    sequences = [random_tokens(n, device) for n in (2, 6, WINDOW + 1, 23, 41)]
    lengths = [len(tokens) - 1 for tokens in sequences]

    manager = make_manager(model)
    requests = [manager.create_request_cache() for _ in sequences]
    metadata = tuple(map(manager.reserve, requests, lengths))
    hidden = model(
        torch.cat([tokens[:-1] for tokens in sequences]),
        torch.cat([torch.arange(length, device=device) for length in lengths]),
        forward_context=ForwardContext(cache=manager.create_cache_context(metadata)),
    )
    for request, length in zip(requests, lengths):
        request.advance(length)

    hidden = torch.stack([states[-1] for states in hidden.split(lengths)])
    tokens = torch.stack([tokens[-1] for tokens in sequences])
    positions = torch.tensor(lengths, device=device)
    context = manager.create_cache_context(tuple(map(manager.peek, requests)))
    steps = []
    for _ in range(4):
        hidden = model.forward_mtp(
            tokens, positions, hidden, forward_context=ForwardContext(cache=context)
        )
        logits = model.compute_mtp_logits(hidden)
        tokens = logits.argmax(-1)
        steps.append(logits)

    for row, known in enumerate(sequences):
        actual = torch.stack([logits[row] for logits in steps])
        expected = reference_steps(hf, assistant, known, 4)
        scored = actual.isfinite()
        if name == "e2b":
            # HF gives tokens of other clusters a low score instead of none.
            num_scored = TOP_CLUSTERS * actual.shape[1] // CLUSTERS
            assert (scored.sum(1) == num_scored).all()
            lowest = expected.amin(1, keepdim=True).expand_as(expected)
            assert torch.equal(expected[~scored], lowest[~scored])
        else:
            assert scored.all()
        torch.testing.assert_close(actual[scored], expected[scored], atol=1e-9, rtol=0)


class SpyDrafter(AssistantDrafter):
    """Remember the assistant's guesses, then optionally verify others instead.

    A random assistant is almost never right, so known outputs take its place, some
    of them made wrong. ``rounds`` holds each request's known tokens and guesses.
    """

    def __init__(self, num_tokens, outputs=None, noisy=False):
        super().__init__(num_tokens)
        self.outputs = outputs
        self.noisy = noisy
        self.rounds = []

    def draft(self, states, last_tokens, sampling):
        drafts = super().draft(states, last_tokens, sampling)
        for state, guesses in zip(states, drafts.tolist()):
            self.rounds.append((state.known_tokens(0, state.known_length), guesses))
        if self.outputs is None:
            return drafts
        rows = []
        for row, state in enumerate(states):
            start = len(state.output_token_ids)
            output = self.outputs[state.prompt_token_ids]
            rows.append(
                [
                    # Requests are cut off at different lengths in the same round.
                    output[index] ^ (self.noisy and (index + row) % 5 == 0)
                    for index in range(start, start + self.num_tokens)
                ]
            )
        return torch.tensor(rows, device=drafts.device)


def generate(
    model,
    drafter=None,
    *,
    blocks=64,
    prefix_caching=False,
    sampling=GREEDY,
    extra_tokens=0,
    device_graphs=True,
):
    engine = GenerationEngine(
        model,
        make_manager(model, blocks, prefix_caching),
        SchedulerConfig(prefill_chunk_size=11, max_seq_len=80),
        device_graphs=device_graphs,
        drafter=drafter,
    )
    try:
        states = [
            engine.submit(str(index), prompt, count + extra_tokens, sampling=sampling)
            for index, (prompt, count) in enumerate(zip(PROMPTS, OUTPUTS))
        ]
        while engine.has_pending:
            engine.step()
        assert not any(engine.group_usage)
    finally:
        engine.close()
    return states


def make_drafter(kind, model, num_tokens=3, sampling=GREEDY):
    if kind == "assistant":
        return SpyDrafter(num_tokens)
    # The last drafts can go past a request's length.
    states = generate(model, sampling=sampling, extra_tokens=num_tokens)
    outputs = {state.prompt_token_ids: state.output_token_ids for state in states}
    return SpyDrafter(num_tokens, outputs, noisy=kind == "noisy")


def outputs_of(states):
    return [state.output_token_ids for state in states]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("kind", ["assistant", "exact", "noisy"])
@torch.inference_mode()
def test_outputs_match_plain_decoding(name, kind, device):
    model = adapt(build(name, device), build_assistant(name, device))
    states = generate(model, make_drafter(kind, model))
    assert outputs_of(states) == outputs_of(generate(model))
    drafted = sum(state.stats.drafted_tokens for state in states)
    accepted = sum(state.stats.accepted_tokens for state in states)
    if kind == "exact":
        assert accepted == drafted
    elif kind == "noisy":
        assert 0 < accepted < drafted


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CONFIGS)
@torch.inference_mode()
def test_engine_drafts_like_hf_after_every_round(name, device):
    """Wrong states or positions would otherwise only lower the acceptance."""
    hf, assistant = build(name, device), build_assistant(name, device)
    model = adapt(hf, assistant)
    drafter = make_drafter("noisy", model)
    generate(model, drafter)
    assert drafter.rounds
    for known, guesses in drafter.rounds:
        visible = visible_tokens(len(known) - 1)
        tokens = torch.tensor(known, device=device)
        logits = reference_steps(hf, assistant, tokens, len(guesses), visible)
        assert guesses == logits.argmax(-1).tolist()


@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
@pytest.mark.parametrize("kind", ["assistant", "noisy"])
@torch.inference_mode()
def test_outputs_survive_eviction_and_prefix_reuse(kind, prefix_caching):
    model = adapt(build("e2b"), build_assistant("e2b"))
    # All four requests cannot fit together.
    states = generate(
        model, make_drafter(kind, model), blocks=20, prefix_caching=prefix_caching
    )
    assert outputs_of(states) == outputs_of(generate(model))
    assert any(state.stats.evictions for state in states)


@pytest.mark.parametrize("top_p", [1.0, 0.9])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_sampled_outputs_match_plain_decoding(device, top_p):
    model = adapt(build("e2b", device), build_assistant("e2b", device))
    sampling = SamplingParams(temperature=0.8, top_p=top_p, seed=3)
    drafter = make_drafter("noisy", model, sampling=sampling)
    states = generate(model, drafter, sampling=sampling)
    assert outputs_of(states) == outputs_of(generate(model, sampling=sampling))
    assert outputs_of(states) != outputs_of(generate(model))


@requires_cuda
@pytest.mark.parametrize("temperature", [0.0, 0.8])
@torch.inference_mode()
def test_recorded_rounds_draft_the_same_tokens(temperature):
    model = adapt(build("e2b", "cuda"), build_assistant("e2b", "cuda"))
    sampling = SamplingParams(temperature=temperature, seed=3)
    recorded, launched = (
        make_drafter("noisy", model, sampling=sampling) for _ in range(2)
    )
    generate(model, recorded, sampling=sampling)
    generate(model, launched, sampling=sampling, device_graphs=False)
    assert recorded.rounds == launched.rounds
    assert any(map(len, recorded._rounds.values()))
    assert not any(map(len, launched._rounds.values()))


@requires_cuda
@torch.inference_mode()
def test_bfloat16_drafts_follow_hf_up_to_rounding():
    # FlashInfer only runs in half precision.
    exact, hf = (
        (build("26b", "cuda", dtype), build_assistant("26b", "cuda", dtype))
        for dtype in (torch.float32, torch.bfloat16)
    )
    drafter = SpyDrafter(3)
    generate(adapt(*hf), drafter)
    margins, rounding = [], 0.0
    for known, guesses in drafter.rounds:
        visible = visible_tokens(len(known) - 1)
        tokens = torch.tensor(known, device="cuda")
        logits, reference = (
            reference_steps(*models, tokens, 1, visible)[0].float()
            for models in (hf, exact)
        )
        margins.append((logits.max() - logits[guesses[0]]).item())
        rounding = max(rounding, (logits - reference).abs().max().item())
    # Tokens whose logits are closer than HF's own rounding error are ties.
    assert max(margins) <= 2 * rounding


@torch.inference_mode()
def test_models_without_an_assistant_are_rejected():
    model = adapt_from_hf(build("e2b"))
    with pytest.raises(ValueError, match="assistant drafting"):
        generate(model, AssistantDrafter())
