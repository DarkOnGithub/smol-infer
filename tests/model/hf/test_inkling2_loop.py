import json
from copy import deepcopy

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
from transformers.core_model_loading import Inkling2LoopDequantizeExperts

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.kernels.quantized import BlockFloatWeight
from smol_infer.model import ForwardContext, TransformersModel
from smol_infer.model.hf.inkling2.adapter import install_experts
from smol_infer.model.hf.inkling2.weights import load_inkling2
from tools.hf import adapt_from_hf
from tools.inkling2 import quantize_mxfp8, quantize_nvfp4

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]
VOCAB = 90
# Two layers before the loop, four in it, and two after, with both attention types
# in each. Prompts are longer than the window, the bias, and the position from
# which queries are scaled.
CONFIG = Inkling2LoopTextConfig(
    vocab_size=96,
    unpadded_vocab_size=VOCAB,
    hidden_size=64,
    num_hidden_layers=8,
    layer_types=["hybrid_sliding", "hybrid"] * 4,
    num_attention_heads=6,
    num_key_value_heads=2,
    head_dim=64,  # FlashInfer needs a multiple of this.
    swa_num_attention_heads=3,
    swa_num_key_value_heads=1,
    swa_head_dim=64,
    sliding_window_size=8,
    d_rel=4,
    rel_extent=6,
    log_scaling_n_floor=10,
    log_scaling_alpha=0.5,
    qk_l2_clip_threshold=7.0,
    rel_l2_clip_threshold=2.0,
    n_layers_per_attn_res_block=2,
    loop_layer_index_start=2,
    loop_layer_index_end=6,
    loop_num_passes=3,
    loop_gate_rank=8,
    moe_intermediate_size=64,
    n_routed_experts=5,
    num_experts_per_tok=2,
    route_scale=2.0,
    eos_token_id=None,
)


@pytest.fixture(scope="module")
def reference():
    """A float32 model in which every parameter has an effect.

    Transformers initializes the queries of block attention, the dynamic taps, and
    the router's bias to zero.
    """
    with torch.random.fork_rng():
        torch.manual_seed(5)
        model = Inkling2LoopForCausalLM(CONFIG).eval()
        for name, parameter in model.named_parameters():
            if name.endswith(("norm.weight", "scale")):
                parameter.data = 1 + torch.randn_like(parameter) / 5
            elif "sconv" in name or "convolution" in name or "query" in name:
                parameter.data = torch.randn_like(parameter) / 3
            else:
                size = parameter.shape[-1]
                parameter.data = torch.randn_like(parameter) * size**-0.5
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.copy_(torch.randn_like(buffer) / 10)
    return model


def make_prompts(*lengths):
    generator = torch.Generator().manual_seed(1)
    return [
        torch.randint(1, VOCAB, (length,), generator=generator) for length in lengths
    ]


def hf_logits(model, tokens):
    return model(input_ids=tokens[None], use_cache=False).logits[0]


def forward(model, manager, requests, caches, counts, **options):
    """Add ``counts[i]`` tokens to each request in one packed forward."""
    active = [index for index, count in enumerate(counts) if count]
    metadata = [manager.reserve(caches[index], counts[index]) for index in active]
    ranges = [
        torch.arange(item.previous_seq_len, item.total_seq_len) for item in metadata
    ]
    tokens = torch.cat([requests[i][span] for i, span in zip(active, ranges)])
    context = manager.create_cache_context(metadata, **options)
    device = model.model.device
    hidden = model(
        tokens.to(device),
        torch.cat(ranges).to(device),
        forward_context=ForwardContext(cache=context),
    )
    parts = model.compute_logits(hidden).split([counts[index] for index in active])
    return dict(zip(active, parts)), metadata, context


def make_manager(model, num_requests):
    return CacheManager(
        model.cache_layers(),
        CacheConfig(num_blocks=64, block_size=4, max_requests=num_requests),
        device=model.model.device,
    )


# Tokens that each of three requests adds per forward.
SCHEDULES = {
    "whole": [[40, 0, 0], [0, 23, 0], [0, 0, 5]],
    "packed": [[40, 23, 5]],
    # Uneven chunks, some shorter than the convolutions, then decoding.
    "chunked": [[3, 1, 0], [17, 2, 1], [1, 9, 1], *[[1, 1, 1]] * 3, [16, 8, 0]],
    "decode": [[18, 1, 2], *[[1, 1, 1]] * 3, *[[1, 1, 0]] * 19],
}


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_logits_match_hf(reference, device, schedule):
    prompts = make_prompts(40, 23, 5)
    expected = [hf_logits(reference, prompt) for prompt in prompts]
    model = adapt_from_hf(deepcopy(reference).to(device))
    manager = make_manager(model, 3)
    caches = [manager.create_request_cache() for _ in prompts]
    outputs = [[] for _ in prompts]
    for counts in SCHEDULES[schedule]:
        logits, _, _ = forward(model, manager, prompts, caches, counts)
        for index, part in logits.items():
            outputs[index].append(part.cpu())
            caches[index].advance(counts[index])
    for parts, wanted in zip(outputs, expected):
        actual = torch.cat(parts)
        assert len(actual) > 0
        torch.testing.assert_close(actual, wanted[: len(actual)], atol=2e-4, rtol=2e-4)


@torch.inference_mode()
def test_rejected_tokens_leave_no_trace(reference):
    prompts = make_prompts(30, 21)
    model = adapt_from_hf(reference)
    manager = make_manager(model, 2)
    caches = [manager.create_request_cache() for _ in prompts]
    forward(model, manager, prompts, caches, [20, 12])
    for cache, count in zip(caches, [20, 12]):
        cache.advance(count)

    drafts = [prompt.clone() for prompt in prompts]
    kept = [3, 1]
    for draft, start, count in zip(drafts, [20, 12], kept):
        draft[start + count :] = 7
    _, metadata, context = forward(
        model, manager, drafts, caches, [5, 5], rewindable=True
    )
    calls = context.take_recurrent_calls()
    shortened = [
        manager.shorten(cache, item, count)
        for cache, item, count in zip(caches, metadata, kept)
    ]
    context.load_state_lengths(shortened)
    context.rewind(calls)
    for cache, count in zip(caches, kept):
        cache.advance(count)

    logits, _, _ = forward(model, manager, prompts, caches, [7, 8])
    for index, start in enumerate([23, 13]):
        wanted = hf_logits(reference, prompts[index])[start:][: len(logits[index])]
        torch.testing.assert_close(logits[index], wanted, atol=2e-4, rtol=2e-4)


def randomize_experts(layer, weight_format, generator):
    """Give ``layer`` new experts, and return them as a checkpoint stores them.

    Transformers unpacks the quantized ones into the layer's dense weights.
    """

    def random_bytes(low, high, *shape):
        return torch.randint(low, high, shape, generator=generator).to(torch.uint8)

    suffixes = ["", "_scale", "_amax", "_outer_scale_denominator"]
    tensors = {}
    for source, target in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
        experts, rows, columns = getattr(layer.mlp.experts, target).shape
        if weight_format == "nvfp4":
            scale = random_bytes(0x30, 0x48, experts, rows, columns // 16)
            parts = [
                random_bytes(0, 256, experts, rows, columns // 2),
                scale.view(torch.float8_e4m3fn),
                torch.rand(experts, generator=generator) + 0.5,
                torch.tensor([20.0]),
            ]
        elif weight_format == "mxfp8":
            codes = random_bytes(0, 0x50, experts, rows, columns)
            parts = [
                codes.view(torch.float8_e4m3fn),
                random_bytes(120, 124, experts, rows, columns // 32),
            ]
        else:
            parts = [torch.randn(experts, rows, columns, generator=generator) / 8]
        names = [f"mlp.experts.{source}{suffix}" for suffix in suffixes]
        stored = dict(zip(names, parts))
        weight = Inkling2LoopDequantizeExperts().convert(
            stored, names, [target], model=layer.mlp.experts, full_layer_name=target
        )[target]
        if source == "w13_weight":
            # Rows alternate between the gate and up projections.
            weight = torch.cat((weight[:, ::2], weight[:, 1::2]), dim=1)
        setattr(layer.mlp.experts, target, torch.nn.Parameter(weight))
        tensors.update(stored)
    return tensors


@torch.inference_mode()
def test_quantized_experts_match_transformers(reference):
    """Checkpoints mix NVFP4 and MXFP8 layers."""
    # Adapted models are copies, so changing one leaves the other's weights alone.
    model = adapt_from_hf(reference)
    dense = adapt_from_hf(reference)
    generator = torch.Generator().manual_seed(2)
    for index, layer in enumerate(dense.model.model.layers):
        weight_format = ("nvfp4", "mxfp8")[index % 2]
        tensors = randomize_experts(layer, weight_format, generator)
        install_experts(model.model.model, index, tensors.get)

    prompts = make_prompts(20)
    outputs = []
    for each in (model, dense):
        manager = make_manager(each, 1)
        caches = [manager.create_request_cache()]
        outputs.append(forward(each, manager, prompts, caches, [20])[0][0])
    torch.testing.assert_close(*outputs, atol=2e-4, rtol=2e-4)


# Names within a layer, from the header of the published checkpoint.
PUBLISHED_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "q_input_layernorm.weight": "q_input_norm.weight",
    "k_input_layernorm.weight": "k_input_norm.weight",
    "v_input_layernorm.weight": "v_input_norm.weight",
    "post_attention_layernorm.weight": "mlp_norm.weight",
    "post_attention_convolution.conv1d.weight": "attn_sconv.weight",
    "post_mlp_convolution.conv1d.weight": "mlp_sconv.weight",
    "mlp.gate.weight": "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias": "mlp.gate.bias",
    "self_attn.q_proj.linear.weight": "attn.wq_du.weight",
    "self_attn.q_proj.norm.scale": "attn.q_l2_clip.scale",
    "self_attn.k_proj.linear.weight": "attn.wk_dv.weight",
    "self_attn.k_proj.sconv.conv1d.weight": "attn.k_sconv.weight",
    "self_attn.k_proj.sconv.static_weight": "attn.k_sconv.static_w",
    "self_attn.k_proj.sconv.weight_proj.weight": "attn.k_sconv.weight_proj",
    "self_attn.v_proj.linear.weight": "attn.wv_dv.weight",
    "self_attn.v_proj.sconv.conv1d.weight": "attn.v_sconv.weight",
    "self_attn.v_proj.sconv.static_weight": "attn.v_sconv.static_w",
    "self_attn.v_proj.sconv.weight_proj.weight": "attn.v_sconv.weight_proj",
    "self_attn.o_proj.linear.weight": "attn.wo_ud.weight",
    "self_attn.o_proj.gate_proj.weight": "attn.gate_attn.weight",
    "self_attn.sink_proj.weight": "attn.attn_sink_proj.weight",
    "self_attn.relative_position_bias.linear.weight": "attn.wr_du.weight",
    "self_attn.relative_position_bias.norm.scale": "attn.rel_l2_clip.scale",
    "self_attn.relative_position_bias.proj": "attn.rel_logits_proj.proj",
    **{
        f"{ours}_message_gate.{name}_proj.weight": f"controllers.{theirs}.{kind}_weight"
        for ours, theirs in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp"))
        for name, kind in (
            ("down", "down"),
            ("forget_gate", "forget"),
            ("message_gate", "gain"),
        )
    },
}


def publish(model):
    """Return the weights of ``model`` in the published layout, without experts."""
    state = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if ".mlp.experts." not in name
    }
    head = state.pop("lm_head.weight")
    padding = head.new_zeros(CONFIG.vocab_size - VOCAB, head.shape[1])
    messages = state.pop("model.message_input.query")
    tensors = {
        "unembed.weight": torch.cat((head, padding)),
        "embed.weight": state.pop("model.embed_tokens.weight"),
        "embed_norm.weight": state.pop("model.embed_tokens.embed_norm.weight"),
        "norm.weight": state.pop("model.norm.weight"),
        "attn_res.output_query": state.pop("model.final_input.query"),
        # Queries for the query, key, value, and MLP inputs of each looped layer.
        "middle_cycle_cross_pass_queries": messages[:, [0, 3]].flatten(0, 1),
        "middle_cycle_cross_pass_kv_queries": messages[:, 1:3].flatten(0, 1),
    }
    for name, tensor in state.items():
        _, _, index, name = name.split(".", 3)
        if name == "attention_input.query":
            # The first layer has none.
            published = f"attn_res.attn_queries.{int(index) - 1}"
        elif name == "mlp_input.query":
            published = f"attn_res.mlp_queries.{index}"
        else:
            published = f"layers.{index}.{PUBLISHED_NAMES[name]}"
        tensors[published] = tensor
    return {f"model.llm.{name}": x.contiguous() for name, x in tensors.items()}


def write_checkpoint(path, reference, formats):
    """Write a checkpoint whose layers have experts of ``formats``, in turns.

    Returns a model with the same weights, unpacked by Transformers.
    """
    dense = deepcopy(reference)
    generator = torch.Generator().manual_seed(2)
    tensors = publish(dense)
    for index, layer in enumerate(dense.model.layers):
        weight_format = formats[index % len(formats)]
        experts = randomize_experts(layer, weight_format, generator)
        tensors.update(
            {f"model.llm.layers.{index}.{name}": x for name, x in experts.items()}
        )
    # Neither is part of the text model.
    tensors["model.visual.proj_in.weight"] = torch.ones(2, 2)
    save_file({"fuse_weight": torch.ones(2)}, path / "mtp.safetensors")
    names = sorted(tensors)
    shards = {"model-00001-of-00002.safetensors": names[::2]}
    shards["model-00002-of-00002.safetensors"] = names[1::2]
    for file, members in shards.items():
        save_file({name: tensors[name] for name in members}, path / file)
    weight_map = {name: file for file, members in shards.items() for name in members}
    index = json.dumps({"weight_map": weight_map})
    (path / "model.safetensors.index.json").write_text(index)
    return dense


def load(path, dtype=torch.float32):
    return load_inkling2(str(path), deepcopy(CONFIG), torch.device("cpu"), dtype)


@pytest.mark.parametrize("formats", [("nvfp4", "mxfp8"), ("dense",)], ids="-".join)
@torch.no_grad()
def test_published_checkpoints_match_unpacked_weights(tmp_path, reference, formats):
    dense = write_checkpoint(tmp_path, reference, formats)
    loaded = load(tmp_path)
    for layer in loaded.model.layers:
        for weight in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
            assert isinstance(weight, BlockFloatWeight) == (formats != ("dense",))
    prompts = make_prompts(20)
    # Also probes the loaded model with Transformers' own forward.
    model = TransformersModel(loaded)
    manager = make_manager(model, 1)
    with torch.inference_mode():
        caches = [manager.create_request_cache()]
        logits = forward(model, manager, prompts, caches, [20])[0][0]
    expected = hf_logits(dense, prompts[0])
    torch.testing.assert_close(logits, expected, atol=2e-4, rtol=2e-4)


def test_loading_keeps_the_float32_modules_of_transformers(tmp_path, reference):
    write_checkpoint(tmp_path, reference, ("nvfp4", "mxfp8"))
    model = load(tmp_path, torch.bfloat16)
    tensors = [*model.named_parameters(), *model.named_buffers()]
    for name, tensor in tensors:
        keeps = any(module in name for module in model._keep_in_fp32_modules_strict)
        assert tensor.dtype == (torch.float32 if keeps else torch.bfloat16), name


@pytest.mark.parametrize("change", ["missing", "unexpected"])
def test_incomplete_or_unknown_weights_are_rejected(tmp_path, reference, change):
    write_checkpoint(tmp_path, reference, ("nvfp4", "mxfp8"))
    shard = tmp_path / "model-00001-of-00002.safetensors"
    # Loaded tensors can still map the file, which is about to be overwritten.
    tensors = {name: tensor.clone() for name, tensor in load_file(shard).items()}
    if change == "missing":
        del tensors["model.llm.attn_res.attn_queries.0"]
    else:
        tensors["model.llm.layers.0.attn.extra.weight"] = torch.ones(2)
    save_file(tensors, shard)
    with pytest.raises(ValueError, match=change):
        load(tmp_path)


@pytest.mark.parametrize("weight_format", ["nvfp4", "mxfp8"])
def test_reduced_checkpoints_round_experts_as_published(reference, weight_format):
    """Transformers must read about the same weights as were quantized."""
    experts = deepcopy(reference.model.layers[0].mlp.experts)
    quantize = quantize_nvfp4 if weight_format == "nvfp4" else quantize_mxfp8
    # Codes can be a whole step of 1/6 of a block's largest value off, and MXFP8's
    # have three bits after the leading one.
    block, error = (16, 0.2) if weight_format == "nvfp4" else (32, 0.07)
    for source, target in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
        dense = getattr(experts, target).detach()
        suffixes = ["", "_scale", "_amax", "_outer_scale_denominator"]
        names = [f"mlp.experts.{source}{suffix}" for suffix in suffixes]
        parts = quantize(dense)
        assert list(parts) == suffixes[: len(parts)]
        unpacked = Inkling2LoopDequantizeExperts().convert(
            dict(zip(names, parts.values())),
            names,
            [target],
            model=experts,
            full_layer_name=target,
        )[target]
        limits = dense.unflatten(-1, (-1, block)).abs().amax(-1, keepdim=True) * error
        distance = (unpacked - dense).abs().unflatten(-1, (-1, block))
        assert (distance <= limits).all()


def to_bfloat16(reference):
    """Copy a float32 model, rounded except where Transformers needs float32."""
    model = deepcopy(reference)
    for name, parameter in model.named_parameters():
        if not any(kept in name for kept in reference._keep_in_fp32_modules_strict):
            parameter.data = parameter.data.bfloat16()
    return model


@torch.inference_mode()
def assert_greedy_under_hf(hf, exact, prompts, outputs):
    """Check that ``hf`` finds no better tokens than ``outputs``.

    Tokens whose logits are closer than its own rounding error, measured against the
    float32 model ``exact``, are ties.
    """
    for prompt, output in zip(prompts, outputs):
        tokens = torch.tensor([*prompt, *output[:-1]], device=hf.device)
        logits, wanted = (
            hf_logits(model, tokens)[len(prompt) - 1 :].float() for model in (hf, exact)
        )
        rounding = (logits - wanted).abs().max()
        chosen = logits.gather(1, torch.tensor(output, device=hf.device)[:, None])
        assert (logits.amax(1, keepdim=True) - chosen <= 2 * rounding).all()


@requires_cuda
def test_bfloat16_generation_is_greedy_under_hf(reference):
    """Runs the optimized kernels, and device graphs once shapes repeat."""
    exact = deepcopy(reference).cuda()
    hf = to_bfloat16(reference).cuda()
    prompts = [prompt.tolist() for prompt in make_prompts(30, 13, 4)]
    new_tokens = 24
    model = adapt_from_hf(hf)
    engine = GenerationEngine(
        model,
        CacheManager(
            model.cache_layers(),
            CacheConfig(num_blocks=64, block_size=4, max_requests=3),
        ),
        SchedulerConfig(max_active_requests=3, prefill_chunk_size=11, max_seq_len=64),
    )
    try:
        states = [
            engine.submit(str(index), prompt, new_tokens)
            for index, prompt in enumerate(prompts)
        ]
        while engine.has_pending:
            engine.step()
    finally:
        engine.close()
    outputs = [state.output_token_ids for state in states]
    assert [len(output) for output in outputs] == [new_tokens] * 3
    assert_greedy_under_hf(hf, exact, prompts, outputs)
