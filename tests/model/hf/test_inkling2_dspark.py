"""Inkling 2's drafting head, against vLLM's formulas written out for one request."""

import json
from copy import deepcopy
from dataclasses import dataclass

import pytest
import torch
from safetensors.torch import save_file

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.sampling_params import GREEDY, SamplingParams
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.engine.generation.drafting import BlockDrafter
from smol_infer.model import TransformersModel
from smol_infer.model.hf.inkling2.dspark import Inkling2DraftHead
from smol_infer.model.hf.inkling2.weights import load_inkling2_head
from tests.model.hf.test_inkling2_loop import (
    CONFIG,
    DEVICES,
    assert_greedy_under_hf,
    make_prompts,
    reference,  # noqa: F401
    requires_cuda,
    to_bfloat16,
)

HIDDEN, HEAD_DIM, WINDOW, DRAFTS = CONFIG.hidden_size, 64, 6, 7
HEAD_CONFIG = {
    "hidden_size": HIDDEN,
    "num_hidden_layers": 3,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": HEAD_DIM,
    "intermediate_size": 96,
    "q_bias": False,
    "o_bias": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1e4,
    "local_layer_ids": [0, 2],
    "sliding_window_size": WINDOW,
    "block_size": DRAFTS + 1,
    "markov_rank": 8,
    "markov_head_type": "rnn_hidden",
    # A layer before the loop, one in each later pass, and the output.
    "target_layer_ids": [1, 7, 13, 16],
}
# Longer and shorter than the window. The first and last start with the same tokens.
PROMPTS = [prompt.tolist() for prompt in make_prompts(30, 13, 4)]
PROMPTS.append(PROMPTS[0][:14] + PROMPTS[1])
OUTPUTS = [26, 17, 30, 21]


@pytest.fixture(scope="module")
def head():
    with torch.random.fork_rng():
        torch.manual_seed(6)
        module = Inkling2DraftHead(HEAD_CONFIG, CONFIG.vocab_size).eval()
        for name, parameter in module.named_parameters():
            if "norm" in name:
                parameter.data = 1 + torch.randn_like(parameter) / 5
            elif parameter.ndim == 1 or name == "fuse_weight":
                parameter.data = torch.randn_like(parameter)
            else:
                size = parameter.shape[-1]
                parameter.data = torch.randn_like(parameter) * size**-0.5
    return module


def rms_norm(x, weight):
    x = x.float()
    x = x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    return (x * weight.float()).to(weight.dtype)


def rotate(x, positions):
    """Rotate ``[..., tokens, dim]``, pairing the halves of ``dim``."""
    steps = torch.arange(0, HEAD_DIM, 2, device=x.device) / HEAD_DIM
    angles = positions[:, None] * 1e4**-steps
    first, second = x.float().chunk(2, dim=-1)
    rotated = (
        first * angles.cos() - second * angles.sin(),
        second * angles.cos() + first * angles.sin(),
    )
    return torch.cat(rotated, dim=-1).to(x.dtype)


@torch.inference_mode()
def draft_by_definition(target, weights, tokens, drafts):
    """Return ``[drafts, vocab]`` logits after ``tokens``, each given earlier drafts.

    ``target`` is an untouched HF model, and ``weights`` the head's state dict.
    """
    device = target.device
    committed = len(tokens) - 1
    # The input of every run of a layer, in order.
    inputs = []
    hooks = [
        layer.register_forward_pre_hook(lambda _, args: inputs.append(args[0][0]))
        for layer in target.model.layers
    ]
    ids = torch.tensor(tokens, device=device)
    output = target.model(input_ids=ids[None, :-1], use_cache=False)
    for hook in hooks:
        hook.remove()
    assert len(inputs) == HEAD_CONFIG["target_layer_ids"][-1]
    states = [inputs[index] for index in HEAD_CONFIG["target_layer_ids"][:-1]]
    states = torch.stack([*states, output.last_hidden_state[0]]).float()
    mixes = weights["fuse_weight"].float().softmax(-1)

    def mix(row, norm):
        return rms_norm((mixes[row][:, None, None] * states).sum(0), weights[norm])

    masks = weights["mask_embed"].expand(DRAFTS, -1)
    x = torch.cat((target.model.embed_tokens(ids[-1:]), masks))
    positions = torch.arange(committed + DRAFTS + 1, device=device)
    for index in range(HEAD_CONFIG["num_hidden_layers"]):
        layer = {
            name.removeprefix(f"layers.{index}."): weight
            for name, weight in weights.items()
            if name.startswith(f"layers.{index}.")
        }

        def project(name, value, layer=layer):
            return value @ layer[f"{name}.weight"].T

        context = mix(index, f"layers.{index}.dflare_norm.weight")
        normed = rms_norm(x, layer["input_layernorm.weight"])
        keys = torch.cat(
            [
                rms_norm(
                    project(f"self_attn.k_proj{suffix}", value),
                    layer[f"self_attn.k_norm{suffix}.weight"],
                )
                for suffix, value in (("_ctx", context), ("", normed))
            ]
        )
        values = torch.cat(
            (
                project("self_attn.v_proj_ctx", context),
                project("self_attn.v_proj", normed),
            )
        )
        query = project("self_attn.q_proj", normed).unflatten(-1, (2, HEAD_DIM))
        query = rms_norm(query, layer["self_attn.q_norm.weight"]).transpose(0, 1)
        query = rotate(query, positions[committed:])
        logits = query.float() @ rotate(keys, positions).float().T * HEAD_DIM**-0.5
        if index in HEAD_CONFIG["local_layer_ids"]:
            # The block, and this many tokens before it.
            logits[..., positions < committed - WINDOW] = -torch.inf
        attended = (logits.softmax(-1) @ values.float()).to(x.dtype)
        x = x + project("self_attn.o_proj", attended.transpose(0, 1).flatten(1))
        normed = rms_norm(x, layer["post_attention_layernorm.weight"])
        gate = torch.nn.functional.silu(project("mlp.gate_proj", normed))
        x = x + project("mlp.down_proj", gate * project("mlp.up_proj", normed))
    hidden = rms_norm(x, weights["norm.weight"])[1:]

    context = mix(-1, "markov_head.dflare_norm.weight")[-1]
    state = torch.zeros(HEAD_CONFIG["markov_rank"], device=device, dtype=x.dtype)
    results = []
    for row, previous in zip(hidden, [tokens[-1], *drafts]):
        embedded = weights["markov_head.markov_w1.weight"][previous]
        gates = weights["markov_head.rnn_proj.weight"] @ torch.cat(
            (state, embedded, row, context)
        )
        gates = (gates + weights["markov_head.rnn_proj.bias"]).float()
        keep, update, latent = gates.chunk(3)
        keep = keep.sigmoid()
        state = (keep * state + (1 - keep) * update.tanh()).to(x.dtype)
        correction = weights["markov_head.hidden_out.weight"] @ latent.tanh().to(
            x.dtype
        )
        correction = correction + weights["markov_head.hidden_out.bias"]
        logits = (target.lm_head(row) + target.lm_head(correction)).float()
        results.append(30 * torch.tanh(logits / 30))
    return torch.stack(results)


@dataclass
class Draft:
    tokens: list[int]
    # Those that the head chose, and the logits it chose them from.
    drafts: list[int]
    logits: torch.Tensor


class RecordingDrafter(BlockDrafter):
    """Remember what the head computed, and optionally propose known outputs instead.

    A random head is almost never right, so it cannot test accepted drafts. ``noisy``
    makes some of ``outputs`` wrong.
    """

    def __init__(self, outputs=None, noisy=False):
        super().__init__(DRAFTS)
        self.outputs = outputs or {}
        self.noisy = noisy
        self.records = []

    def attach(self, model, cache_manager, *, device_graphs):
        super().attach(model, cache_manager, device_graphs=device_graphs)
        self.logits = []
        step = self.head.step

        def recording_step(*args):
            state, logits = step(*args)
            self.logits.append(logits)
            return state, logits

        self.step = recording_step

    def draft(self, states, last_tokens, sampling):
        self.logits.clear()
        original, self.head.step = self.head.step, self.step
        drafts = super().draft(states, last_tokens, sampling)
        self.head.step = original
        logits = torch.stack(self.logits, dim=1)
        for row, state in enumerate(states):
            tokens = [*state.prompt_token_ids, *state.output_token_ids]
            self.records.append(Draft(tokens, drafts[row].tolist(), logits[row]))
            output = self.outputs.get(tuple(state.prompt_token_ids))
            if output is None:
                continue
            start = len(state.output_token_ids)
            for index in range(DRAFTS):
                # Requests are cut off at different lengths in the same round.
                wrong = self.noisy and (start + index + row) % 5 == 0
                drafts[row, index] = output[start + index] ^ wrong
        return drafts


def make_model(reference, head, device="cpu"):  # noqa: F811
    # Both are taken over, so give away copies.
    return TransformersModel(deepcopy(reference).to(device), deepcopy(head).to(device))


def generate(
    model,
    drafter=None,
    *,
    blocks=128,
    prefix_caching=False,
    sampling=GREEDY,
    extra_tokens=0,
):
    manager = CacheManager(
        model.cache_layers(),
        CacheConfig(
            num_blocks=blocks,
            block_size=4,
            max_requests=4,
            enable_prefix_caching=prefix_caching,
        ),
        device=model.model.device,
    )
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(max_active_requests=4, prefill_chunk_size=11),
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


def make_drafter(kind, model, sampling=GREEDY):
    if kind == "head":
        return RecordingDrafter()
    # The last drafts can go past a request's length.
    states = generate(model, sampling=sampling, extra_tokens=DRAFTS)
    outputs = {
        tuple(prompt): state.output_token_ids for prompt, state in zip(PROMPTS, states)
    }
    return RecordingDrafter(outputs, noisy=kind == "noisy")


def tokens(states):
    return [state.output_token_ids for state in states]


@pytest.mark.parametrize("kind", ["head", "exact", "noisy"])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_drafts_and_outputs_match_references(reference, head, kind, device):  # noqa: F811
    model = make_model(reference, head, device)
    drafter = make_drafter(kind, model)
    states = generate(model, drafter)
    assert tokens(states) == tokens(generate(model))
    drafted = sum(state.stats.drafted_tokens for state in states)
    accepted = sum(state.stats.accepted_tokens for state in states)
    if kind == "exact":
        assert accepted == drafted
    elif kind == "noisy":
        assert 0 < accepted < drafted

    assert len(drafter.records) >= len(PROMPTS)
    weights = head.state_dict()
    for record in drafter.records:
        expected = draft_by_definition(
            reference, weights, record.tokens, record.drafts[:-1]
        )
        torch.testing.assert_close(record.logits.cpu(), expected, atol=2e-4, rtol=2e-4)
        assert record.drafts == record.logits.argmax(-1).tolist()


@pytest.mark.parametrize("kind", ["head", "noisy"])
@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
@torch.inference_mode()
def test_outputs_and_drafts_survive_eviction_and_prefix_reuse(
    reference,  # noqa: F811
    head,
    kind,
    prefix_caching,
):
    model = make_model(reference, head)
    drafter = make_drafter(kind, model)
    # All four requests cannot fit together.
    states = generate(model, drafter, blocks=26, prefix_caching=prefix_caching)
    assert tokens(states) == tokens(generate(model))
    assert any(state.stats.evictions for state in states)
    # Reused entries must be the head's own, for the same tokens.
    weights = head.state_dict()
    for record in drafter.records:
        expected = draft_by_definition(
            reference, weights, record.tokens, record.drafts[:-1]
        )
        torch.testing.assert_close(record.logits, expected, atol=2e-4, rtol=2e-4)


@torch.inference_mode()
def test_sampled_outputs_match_plain_decoding(reference, head):  # noqa: F811
    model = make_model(reference, head)
    sampling = SamplingParams(temperature=0.8, top_p=0.9, seed=3)
    states = generate(model, make_drafter("noisy", model, sampling), sampling=sampling)
    assert tokens(states) == tokens(generate(model, sampling=sampling))


@requires_cuda
@torch.inference_mode()
def test_bfloat16_drafts_are_as_exact_as_the_definition(reference, head):  # noqa: F811
    """Runs FlashInfer's kernels, and device graphs once shapes repeat."""
    exact = deepcopy(reference).cuda()
    rounded = to_bfloat16(reference).cuda()
    rounded_head = deepcopy(head).to("cuda", torch.bfloat16)
    model = make_model(rounded, rounded_head, "cuda")
    drafter = make_drafter("noisy", model)
    states = generate(model, drafter)
    assert_greedy_under_hf(rounded, exact, PROMPTS, tokens(states))
    assert len(drafter._blocks) > 0

    exact_weights = {name: x.cuda() for name, x in head.state_dict().items()}
    rounded_weights = rounded_head.state_dict()
    ours, rounding = [], []
    for record in drafter.records:
        inputs = record.tokens, record.drafts[:-1]
        expected = draft_by_definition(exact, exact_weights, *inputs)
        other = draft_by_definition(rounded, rounded_weights, *inputs)
        ours.append((record.logits - expected).abs().mean())
        rounding.append((other - expected).abs().mean())
    assert torch.stack(ours).mean() <= 1.5 * torch.stack(rounding).mean()


def test_heads_load_from_checkpoints(tmp_path, reference, head):  # noqa: F811
    config = json.dumps({"mtp_config": HEAD_CONFIG})
    (tmp_path / "config.json").write_text(config)
    weights = {name: x.bfloat16() for name, x in head.state_dict().items()}
    save_file(weights, tmp_path / "mtp.safetensors")
    loaded = load_inkling2_head(str(tmp_path), reference)
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, weights[name].float(), rtol=0, atol=0)

    save_file({"mask_embed": weights["mask_embed"]}, tmp_path / "mtp.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_inkling2_head(str(tmp_path), reference)


def test_drafters_must_match_the_head(reference, head):  # noqa: F811
    model = make_model(reference, head)
    with pytest.raises(ValueError, match="7 tokens"):
        generate(model, BlockDrafter(3))
    plain = TransformersModel(deepcopy(reference))
    with pytest.raises(ValueError, match="block head"):
        generate(plain, BlockDrafter())
