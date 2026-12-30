from copy import deepcopy
from functools import partial
from itertools import chain

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    Qwen4ForCausalLM,
    Qwen4MoeForCausalLM,
    Qwen4MoeTextConfig,
    Qwen4TextConfig,
)
from transformers.modeling_layers import MtpModel
from transformers.models.qwen4 import modeling_qwen4
from transformers.models.qwen4_moe import modeling_qwen4_moe

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine, MTPDrafter
from smol_infer.model import ForwardContext, TransformersModel
from smol_infer.model.hf.qwen4.adapter import NGramTable
from smol_infer.model.hf.qwen4.weights import load_qwen4, load_qwen4_mtp
from smol_infer.telemetry import kernel_records
from tests.engine.test_speculation import PROMPTS, generate, make_drafter
from tests.engine.test_speculation import tokens as output_tokens
from tests.forward import single_forward, single_mtp_forward
from tools.hf import adapt_from_hf

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]
VOCAB, EOS = 96, 5
BUDGET = 8
L, F = "linear_attention", "full_attention"
SIZES = {
    "vocab_size": VOCAB,
    "hidden_size": 64,
    "num_hidden_layers": 5,
    "layer_types": [L, L, F, L, F],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    # FlashInfer's sparse attention has no other head size.
    "head_dim": 256,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 6,
    "output_gate_type": "sigmoid",
    "hc_count": 4,
    "hc_lowrank": 8,
    "indexer_n_heads": 4,
    "indexer_head_dim": 128,
    "indexer_budget": BUDGET,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [11, 11, 10],
    },
    "eos_token_id": EOS,
    # The default is so small that layers would hardly change the logits.
    "initializer_range": 0.2,
}
MOE_SIZES = {
    **SIZES,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 32,
    "num_experts": 6,
    "num_experts_per_tok": 2,
    "ple_layer_ids": [2],
    "ple_embed_dim": 64,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 50,
    "make_ngram_vocab_size_divisible_by": 8,
}
CASES = {
    "moe": (Qwen4MoeForCausalLM, Qwen4MoeTextConfig, MOE_SIZES),
    "dense": (Qwen4ForCausalLM, Qwen4TextConfig, SIZES | {"intermediate_size": 96}),
}
# Chunks end inside and at the end of groups of four, next to requests that decode.
CHUNK_SIZES = [
    [13, 9, *[1] * 12],
    [5],
    [1, 3, 10, *[1] * 9],
    [24],
    [2, 11, 4, *[1] * 11],
]


@pytest.fixture(autouse=True)
def reference_breaks_ties(monkeypatch):
    """Let Hugging Face prefer the earliest of equally good groups, like we do.

    Its default leaves the choice to ``topk``, which gives no guarantee.
    """
    for module in (modeling_qwen4, modeling_qwen4_moe):
        select = partial(module.select_topk_indices, deterministic=True)
        monkeypatch.setattr(module, "select_topk_indices", select)


def build(name="moe", device="cpu", dtype=torch.float32, **changes):
    """Return a random HF model in which every weight matters."""
    model_type, config_type, sizes = CASES[name]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        model = model_type(config_type(**sizes | changes))
        with torch.no_grad():
            for key, parameter in model.named_parameters():
                # These start as zeros or ones.
                if "norm" in key or "ple.conv1d" in key:
                    parameter.add_(torch.randn_like(parameter) * 0.2)
    return model.to(device, dtype).eval()


def random_tokens(length, device="cpu"):
    """Return tokens of which about every eighth ends a text."""
    generator = torch.Generator().manual_seed(length)
    tokens = torch.randint(0, VOCAB, (length,), generator=generator)
    ends = torch.rand(length, generator=generator) < 1 / 8
    return tokens.masked_fill(ends, EOS).to(device)


def create_manager(model, device):
    return CacheManager(
        model.cache_layers(), CacheConfig(num_blocks=64, block_size=4), device=device
    )


def run(model, manager, metadata, tokens, spans, rewindable=False):
    """Process the tokens in ``spans`` and return logits and the cache context."""
    context = manager.create_cache_context(metadata, rewindable=rewindable)
    device = tokens[0].device
    hidden = model(
        torch.cat([row[span.start : span.stop] for row, span in zip(tokens, spans)]),
        torch.tensor([p for span in spans for p in span], device=device),
        forward_context=ForwardContext(cache=context),
    )
    return model.compute_logits(hidden), context


def packed_logits(model, sequences, chunk_sizes):
    """Process each sequence in chunks, with the i-th chunks of all in one pack."""
    manager = create_manager(model, sequences[0].device)
    requests = [manager.create_request_cache() for _ in sequences]
    outputs = [[] for _ in sequences]
    done = [0] * len(sequences)
    for step in range(max(map(len, chunk_sizes))):
        active = [i for i, sizes in enumerate(chunk_sizes) if step < len(sizes)]
        sizes = [chunk_sizes[i][step] for i in active]
        metadata = tuple(
            manager.reserve(requests[i], size) for i, size in zip(active, sizes)
        )
        spans = [range(done[i], done[i] + size) for i, size in zip(active, sizes)]
        logits, _ = run(model, manager, metadata, [sequences[i] for i in active], spans)
        for i, size, part in zip(active, sizes, logits.split(sizes)):
            requests[i].advance(size)
            outputs[i].append(part)
            done[i] += size
    return [torch.cat(chunks) for chunks in outputs]


def assert_close(actual, expected):
    """Compare float32 logits with those that Hugging Face computed on the CPU.

    Its CUDA kernels are no reference: flash-linear-attention multiplies float32
    inputs in TF32. Nor is float64, because Hugging Face runs the delta rule, norms,
    and index scores of this model in float32 whatever its dtype is, as we do. So the
    CUDA tolerance has to cover rounding across devices, of which 8e-5 was seen.
    On the CPU, changing Hugging Face's weights by one bit moves its logits as much.
    Attending to the wrong groups changes logits by more than 1e-2, as
    ``test_reference_is_sensitive_to`` checks.
    """
    assert expected.device.type == "cpu"
    tolerance = 1e-4 if actual.device.type == "cpu" else 2e-4
    torch.testing.assert_close(actual.cpu(), expected, atol=tolerance, rtol=tolerance)


def assert_matches(actual, hf, tokens):
    assert_close(actual, hf(input_ids=tokens[None].cpu(), use_cache=False).logits[0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
@torch.inference_mode()
def test_logits_match_hf_at_every_token(name, device):
    hf = build(name)
    model = adapt_from_hf(build(name, device))
    for length in (1, 3, 4, BUDGET + 4, 41):
        tokens = random_tokens(length, device)
        hidden = single_forward(model, tokens, torch.arange(length, device=device))
        assert_matches(model.compute_logits(hidden), hf, tokens)

    sequences = [random_tokens(sum(sizes), device) for sizes in CHUNK_SIZES]
    for actual, tokens in zip(packed_logits(model, sequences, CHUNK_SIZES), sequences):
        assert_matches(actual, hf, tokens)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"indexer_budget": 400}, id="budget"),
        pytest.param({"eos_token_id": VOCAB - 1}, id="eos"),
    ],
)
@torch.inference_mode()
def test_reference_is_sensitive_to(change):
    """Guard the comparisons above against a model where these make no difference."""
    tokens = random_tokens(41)[None]
    logits, changed = (
        build(**changes)(input_ids=tokens, use_cache=False).logits
        for changes in ({}, change)
    )
    assert (logits - changed).abs().max() > 1e-2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kept", range(1, 7))
@torch.inference_mode()
def test_shortened_forwards_leave_no_trace(kept, device):
    hf = build()
    model = adapt_from_hf(build(device=device))
    tokens = random_tokens(30, device)
    # The rejected tokens finish a group and start another.
    rejected = tokens.clone()
    rejected[14 + kept :] = (rejected[14 + kept :] + 1) % VOCAB
    manager = create_manager(model, device)
    request = manager.create_request_cache()

    def forward(sequence, span, rewindable=False):
        metadata = manager.reserve(request, len(span))
        logits, context = run(
            model, manager, (metadata,), [sequence], [span], rewindable
        )
        return logits, metadata, context

    first, *_ = forward(tokens, range(14))
    request.advance(14)
    second, metadata, context = forward(rejected, range(14, 21), rewindable=True)
    calls = context.take_recurrent_calls()
    context.load_state_lengths((manager.shorten(request, metadata, kept),))
    context.rewind(calls)
    request.advance(kept)
    third, *_ = forward(tokens, range(14 + kept, 30))
    assert_matches(torch.cat((first, second[:kept], third)), hf, tokens)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@torch.inference_mode()
def test_ngram_table_can_stay_on_the_host(dtype):
    hf = build(device="cuda", dtype=dtype)
    sequences = [random_tokens(sum(sizes), "cuda") for sizes in CHUNK_SIZES]
    expected = packed_logits(adapt_from_hf(hf), sequences, CHUNK_SIZES)
    hf.model.layers[1].ple.ple_embedding.ngram_embedding.to("cpu")
    # Everything else runs the same kernels on the same inputs.
    for actual, logits in zip(
        packed_logits(adapt_from_hf(hf), sequences, CHUNK_SIZES), expected
    ):
        assert torch.equal(actual, logits)


@requires_cuda
@pytest.mark.parametrize("host_table", [False, True], ids=["table", "host-table"])
@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
def test_bfloat16_generation_is_greedy_under_hf(prefix_caching, host_table):
    exact = build()
    hf = build(device="cuda", dtype=torch.bfloat16)
    if host_table:
        hf.model.layers[1].ple.ple_embedding.ngram_embedding.to("cpu")
    model = adapt_from_hf(hf)
    assert model.supports_device_graphs
    shared = random_tokens(16).tolist()
    prompts = [random_tokens(length).tolist() for length in (3, 21, 40)]
    prompts += [shared + prompts[0], shared + prompts[1]]
    new_tokens = 24
    engine = GenerationEngine(
        model,
        CacheManager(
            model.cache_layers(),
            CacheConfig(
                num_blocks=128, block_size=4, enable_prefix_caching=prefix_caching
            ),
            device="cuda",
        ),
        SchedulerConfig(
            max_active_requests=5,
            max_prefill_requests=5,
            max_batch_requests=5,
            prefill_chunk_size=11,
            max_seq_len=80,
        ),
    )
    try:
        with torch.profiler.profile() as profiler:
            states = [
                engine.submit(str(index), prompt, new_tokens)
                for index, prompt in enumerate(prompts)
            ]
            while engine.has_pending:
                engine.step()
    finally:
        engine.close()
    names = {record.name for record in kernel_records(profiler)}
    assert {
        "sparse_paged_attention.flashinfer.run",
        "gated_delta_decode.triton",
        "moe_experts.triton",
    } <= names

    for prompt, state in zip(prompts, states):
        output = torch.tensor(state.output_token_ids, device="cuda")
        assert len(output) == new_tokens
        tokens = torch.tensor(prompt, device="cuda")
        tokens = torch.cat((tokens, output[:-1]))[None]
        with torch.inference_mode():
            logits, reference = (
                reference_model(
                    input_ids=tokens.to(reference_model.device), use_cache=False
                )
                .logits[0, len(prompt) - 1 :]
                .to("cuda", torch.float32)
                for reference_model in (hf, exact)
            )
        # Tokens whose logits are closer than HF's own rounding error are ties.
        rounding = (logits - reference).abs().max()
        chosen = logits.gather(1, output[:, None])[:, 0]
        assert (logits.max(dim=1).values - chosen <= 2 * rounding).all()


def _to_fp8(weight):
    """Quantize the last two dimensions in blocks of 128, and return the values."""
    rows, columns = weight.shape[-2:]
    blocks = (-(-rows // 128), -(-columns // 128))
    generator = torch.Generator().manual_seed(0)
    scale = torch.rand(*weight.shape[:-2], *blocks, generator=generator)
    scale = scale * 0.01 + 0.01
    expanded = scale.repeat_interleave(128, -2).repeat_interleave(128, -1)
    expanded = expanded[..., :rows, :columns]
    codes = (weight / expanded).to(torch.float8_e4m3fn)
    return codes, scale, codes.float() * expanded


def _checkpoint_weights(model, head):
    """Yield weights under the names that Qwen gives them."""
    for name, tensor in model.state_dict().items():
        yield name.replace("model.", "model.language_model.", 1), tensor
    if head is None:
        yield "mtp.fc_hidden.weight", torch.ones(2)
        return
    names = {
        "e_proj": "fc_embedding",
        "h_proj": "fc_hidden",
        "enorm": "pre_fc_norm_embedding",
        "hnorm": "pre_fc_norm_hidden",
        "mtp_block": "layers.0",
    }
    for name, tensor in head.layers[0].state_dict().items():
        module, _, rest = name.partition(".")
        yield f"mtp.{names.get(module, module)}.{rest}", tensor


def _save_checkpoint(model, path, quantized, head=None):
    """Write a model like Qwen does, updating it to the values that FP8 can hold."""
    tensors = {"model.visual.pos_embed.weight": torch.ones(2)}
    for name, tensor in _checkpoint_weights(model, head):
        if "ngram_embedding.weight" in name:
            if quantized:
                scale = torch.tensor([0.0123])  # Not exact in bfloat16.
                codes = (tensor / scale).to(torch.float8_e4m3fn)
                tensor.copy_(codes.float() * scale)
                tensors[name.replace(".weight", ".weight_scale")] = scale
            else:
                codes = tensor
            for index, shard in enumerate(codes.chunk(4)):
                shard_name = name.replace(".weight", f".shard_{index}.weight")
                tensors[shard_name] = shard.clone()
        elif quantized and "mlp.experts." in name:
            codes, scale, values = _to_fp8(tensor)
            tensor.copy_(values)
            prefix, _, projection = name.rpartition(".")
            parts = projection.removesuffix("_proj").split("_")
            for expert in range(len(codes)):
                for part, part_codes, part_scale in zip(
                    parts,
                    codes[expert].chunk(len(parts)),
                    scale[expert].chunk(len(parts)),
                ):
                    key = f"{prefix}.{expert}.{part}_proj.weight"
                    tensors[key] = part_codes.clone()
                    tensors[f"{key}_scale_inv"] = part_scale.clone()
        else:
            tensors[name] = tensor.clone()
    names = sorted(tensors)
    for index, start in enumerate(range(0, len(names), 40)):
        file = path / f"model-{index}.safetensors"
        save_file({name: tensors[name] for name in names[start : start + 40]}, file)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quantized", [False, True], ids=["dense", "fp8"])
@torch.inference_mode()
def test_checkpoints_load_without_unpacking(quantized, device, tmp_path):
    hf = build()
    _save_checkpoint(hf, tmp_path, quantized)
    loaded = load_qwen4(str(tmp_path), hf.config, torch.device(device), torch.float32)
    embedding = loaded.model.layers[1].ple.ple_embedding.ngram_embedding
    assert embedding.weight.device.type == "cpu"
    if quantized:
        assert embedding.weight.dtype == torch.float8_e4m3fn
        assert not isinstance(
            loaded.model.layers[0].mlp.experts.down_proj, torch.Tensor
        )
    model = TransformersModel(loaded)
    sequences = [random_tokens(sum(sizes), device) for sizes in CHUNK_SIZES]
    for actual, tokens in zip(packed_logits(model, sequences, CHUNK_SIZES), sequences):
        assert_matches(actual, hf, tokens)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_fp8_table_lookups_round_once_to_bfloat16(device, tmp_path):
    hf = build()
    _save_checkpoint(hf, tmp_path, quantized=True)
    device = torch.device(device)
    loaded = load_qwen4(str(tmp_path), hf.config, device, torch.bfloat16)
    expected, actual = (x.model.layers[1].ple.ple_embedding for x in (hf, loaded))

    # Hugging Face's forward, which the adapter runs once, uses the module itself.
    rows = torch.arange(expected.ngram_embedding.num_embeddings)
    values = expected.ngram_embedding(rows).bfloat16()
    torch.testing.assert_close(actual.ngram_embedding(rows), values, rtol=0, atol=0)

    history = torch.arange(80).view(2, 40) * 7 % 50
    features = NGramTable(expected, torch.device("cpu"), torch.float32).embed(history)
    device = loaded.model.embed_tokens.weight.device
    table = NGramTable(actual, device, torch.bfloat16)
    torch.testing.assert_close(
        table.embed(history.to(device)).cpu(), features.bfloat16(), rtol=0, atol=0
    )

    model = TransformersModel(loaded)
    logits = packed_logits(model, [random_tokens(5, device)], [[5]])[0]
    assert logits.isfinite().all()


def build_with_mtp(device="cpu"):
    """Return a random HF model and an MTP head for it."""
    hf = build(num_mtp_layers=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        head = MtpModel(hf, 1)
        with torch.no_grad():
            for parameter in head.layers.parameters():
                parameter.copy_(0.2 * torch.randn(parameter.shape))
    # HF normalizes each stream by itself here, see ``adapt_mtp``.
    head.layers[0].hnorm.group_size = None
    return hf.to(device), head.to(device).eval()


def adapt_with_mtp(hf, head):
    """Like ``adapt_from_hf``, for a model and its head."""
    shared = {
        id(x): x
        for module in (hf, head)
        for x in chain(module.parameters(), module.buffers())
    }
    return TransformersModel(*deepcopy((hf, head), shared))


def run_and_catch_streams(mixer, forward):
    """Return the result of ``forward`` and the residual streams that it mixed."""
    caught = []
    hook = mixer.register_forward_pre_hook(lambda _, args: caught.append(args[0][0]))
    try:
        return forward(), caught[0]
    finally:
        hook.remove()


def hf_streams(hf, tokens):
    return run_and_catch_streams(
        hf.model.hyper_connection_mixer,
        lambda: hf(input_ids=tokens[None], use_cache=False),
    )[1]


def hf_mtp(head, tokens, previous):
    """Return HF's logits and streams of the head after each of ``tokens``."""
    mixed, streams = run_and_catch_streams(
        head.layers[0].hyper_connection_mixer,
        lambda: head.forward_layer(
            0,
            previous[None],
            torch.arange(len(tokens))[None],
            # HF's cache starts at a request's second token, which would shift the
            # index groups against those of the model.
            None,
            input_ids=tokens[None],
        ),
    )
    return head.shared_head(mixed[0]), streams


def shift_streams(streams):
    """Return the streams before each token, which are unknown for the first."""
    return torch.cat((torch.zeros_like(streams[:1]), streams[:-1]))


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_mtp_logits_match_hf_at_every_token(device):
    hf, head = build_with_mtp()
    model = adapt_with_mtp(*build_with_mtp(device))
    for length in (1, 4, BUDGET + 4, 41):
        tokens = random_tokens(length)
        previous = shift_streams(hf_streams(hf, tokens))
        hidden = single_mtp_forward(
            model,
            tokens.to(device),
            torch.arange(length, device=device),
            previous.to(device),
        )
        expected, _ = hf_mtp(head, tokens, previous)
        assert_close(model.compute_mtp_logits(hidden), expected)


class RecordingDrafter(MTPDrafter):
    """Keep the head's logits of every draft, and what they were drafted from."""

    def __init__(self, num_tokens):
        super().__init__(num_tokens)
        # Request ID, committed tokens, drafts, and ``[num_tokens, vocab]`` logits.
        self.rounds = []

    def draft(self, states, last_tokens, sampling):
        run, logits = self._steps.run, []

        def record(*args):
            result = run(*args)
            logits.append(result.outputs[0].clone())
            return result

        self._steps.run = record
        try:
            drafts = super().draft(states, last_tokens, sampling)
        finally:
            self._steps.run = run
        for row, state in enumerate(states):
            step_logits = torch.stack([step[row] for step in logits])
            length = state.cache.cached_seq_len
            self.rounds.append((state.request_id, length, drafts[row], step_logits))
        return drafts


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_mtp_logits_match_hf_at_every_draft(device):
    """Each draft continues from the head's own streams of the one before."""
    hf, head = build_with_mtp()
    drafter = RecordingDrafter(3)
    # Evicted requests would start over, so leave room for all of them.
    states = generate(adapt_with_mtp(*build_with_mtp(device)), drafter, blocks=96)
    sequences = {
        state.request_id: torch.tensor([*prompt, *state.output_token_ids])
        for prompt, state in zip(PROMPTS, states)
    }
    streams = {name: hf_streams(hf, tokens) for name, tokens in sequences.items()}
    assert {name for name, *_ in drafter.rounds} == set(sequences)
    # Some are drafted from more history than the budget of the head's attention.
    assert any(length > 3 * BUDGET for _, length, *_ in drafter.rounds)
    for name, length, drafts, logits in drafter.rounds:
        # The last known token is an input, but the model has not processed it.
        tokens = sequences[name][: length + 1]
        previous = shift_streams(streams[name][: length + 1])
        for draft, actual in zip(drafts.cpu(), logits):
            expected, new_streams = hf_mtp(head, tokens, previous)
            assert_close(actual, expected[-1])
            tokens = torch.cat((tokens, draft[None]))
            previous = torch.cat((previous, new_streams[-1:]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
@pytest.mark.parametrize("kind", ["exact", "noisy", "mtp"])
@torch.inference_mode()
def test_drafting_does_not_change_the_output(kind, prefix_caching, device):
    model = adapt_with_mtp(*build_with_mtp(device))
    expected = output_tokens(generate(model))
    states = generate(model, make_drafter(kind, model), prefix_caching=prefix_caching)
    assert output_tokens(states) == expected
    drafted = sum(state.stats.drafted_tokens for state in states)
    accepted = sum(state.stats.accepted_tokens for state in states)
    if kind == "exact":
        assert accepted == drafted > 0
    elif kind == "noisy":
        assert 0 < accepted < drafted


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quantized", [False, True], ids=["dense", "fp8"])
@torch.inference_mode()
def test_mtp_heads_load_from_checkpoints(quantized, device, tmp_path):
    hf, head = build_with_mtp()
    _save_checkpoint(hf, tmp_path, quantized, head)
    loaded = load_qwen4(str(tmp_path), hf.config, torch.device(device), torch.float32)
    loaded_head = load_qwen4_mtp(str(tmp_path), loaded)
    down = loaded_head.layers[0].mtp_block.mlp.experts.down_proj
    assert isinstance(down, torch.Tensor) != quantized
    model = TransformersModel(loaded, loaded_head)
    tokens = random_tokens(30)
    previous = shift_streams(hf_streams(hf, tokens))
    hidden = single_mtp_forward(
        model,
        tokens.to(device),
        torch.arange(30, device=device),
        previous.to(device),
    )
    expected, _ = hf_mtp(head, tokens, previous)
    assert_close(model.compute_mtp_logits(hidden), expected)


@torch.inference_mode()
def test_checkpoints_without_an_mtp_head_are_rejected(tmp_path):
    hf = build()
    _save_checkpoint(hf, tmp_path, quantized=False)
    loaded = load_qwen4(str(tmp_path), hf.config, torch.device("cpu"), torch.float32)
    with pytest.raises(ValueError, match="no MTP head"):
        load_qwen4_mtp(str(tmp_path), loaded)


def test_incomplete_checkpoints_are_rejected(tmp_path):
    hf = build()
    save_file(
        {"lm_head.weight": hf.lm_head.weight.data.clone()}, tmp_path / "x.safetensors"
    )
    with pytest.raises(ValueError, match="has no weights for"):
        load_qwen4(str(tmp_path), hf.config, torch.device("cpu"), torch.float32)
