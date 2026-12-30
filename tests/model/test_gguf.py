import struct
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import (
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    GPTNeoXConfig,
    Lfm2Config,
    Lfm2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    NemotronConfig,
    NemotronForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    PretrainedConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from smol_infer.components.quantized import QuantizedEmbedding, QuantizedLinear
from smol_infer.config.engine_config import EngineConfig
from smol_infer.kernels.quantized import QuantizedStack
from smol_infer.model import Qwen3_5, TransformersModel
from smol_infer.model.gguf import GGUFFile, GGUFSource, GGUFTensor, load_gguf_weights
from smol_infer.model.gguf.blocks import BLOCK_TYPES
from smol_infer.model.hf.gguf import load_hf_gguf
from smol_infer.model.hf.gguf_sources import _converted_source
from tests.forward import single_forward
from tools.hf import adapt_from_hf

F32, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q3_K = 0, 2, 3, 6, 7, 8, 11
Q4_K, Q5_K, Q6_K = 12, 13, 14


def write_gguf(path, tensors, architecture="qwen35"):
    """Write ``{name: (type_id, shape, bytes)}``, with shapes in PyTorch order."""

    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()

    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 2)
    header += string("general.architecture") + struct.pack("<I", 8)
    header += string(architecture)
    # An array of strings, such as a vocabulary, must be skipped correctly.
    header += string("tokens") + struct.pack("<IIQ", 9, 8, 2) + string("a") + string("")
    data = b""
    for name, (type_id, shape, content) in tensors.items():
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack(f"<{len(shape)}Q", *reversed(shape))
        header += struct.pack("<IQ", type_id, len(data))
        data += content + bytes(-len(content) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def raw(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def quantize_q8_0(weight):
    blocks = weight.unflatten(1, (-1, 32))
    scale = (blocks.abs().amax(-1, keepdim=True) / 127).half()
    codes = (blocks / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return raw(torch.cat((scale.view(torch.int8), codes), dim=-1))


def round_q8_0(weight):
    blocks = weight.unflatten(-1, (-1, 32))
    scale = (blocks.abs().amax(-1, keepdim=True) / 127).half().float()
    # Padding embeddings are zero, and so is their scale.
    codes = (blocks / scale).nan_to_num().round().clamp(-127, 127)
    return (codes * scale).flatten(-2)


def quantize_q4_0(weight):
    blocks = weight.unflatten(1, (-1, 32))
    scale = (blocks.abs().amax(-1, keepdim=True) / 7).half()
    codes = ((blocks / scale.float()).round() + 8).clamp(0, 15).to(torch.uint8)
    packed = codes[..., :16] | (codes[..., 16:] << 4)
    return raw(torch.cat((scale.view(torch.uint8), packed), dim=-1))


def encode_block(type_id, generator):
    """Encode one random block bit by bit, and return the weights it stands for."""

    def integers(high, count, low=0):
        return torch.randint(low, high, (count,), generator=generator).tolist()

    d, m = 0.0078125, 0.015625  # Exact in float16.
    if type_id == Q4_1:
        codes = integers(16, 32)
        data = struct.pack("<ee", d, -m)
        data += bytes(codes[i] | codes[i + 16] << 4 for i in range(16))
        return data, [d * code - m for code in codes]

    if type_id in (Q5_0, Q5_1):
        codes = integers(32, 32)
        data = struct.pack("<e", d) + struct.pack("<e", -m) * (type_id == Q5_1)
        data += struct.pack("<I", sum((code >> 4) << i for i, code in enumerate(codes)))
        data += bytes(codes[i] & 15 | (codes[i + 16] & 15) << 4 for i in range(16))
        shift = 16 * d if type_id == Q5_0 else m
        return data, [d * code - shift for code in codes]

    if type_id == Q6_K:
        codes, scales = integers(64, 256), integers(128, 16, low=-128)
        low, high = bytearray(128), bytearray(64)
        for i, code in enumerate(codes):
            half, column = divmod(i, 128)
            low[half * 64 + column % 64] |= (code & 15) << (4 * (column // 64))
            high[half * 32 + column % 32] |= (code >> 4) << (2 * (column // 32))
        data = bytes(low + high) + struct.pack("<16be", *scales, d)
        return data, [d * scales[i // 16] * (q - 32) for i, q in enumerate(codes)]

    bits = 4 if type_id == Q4_K else 5
    codes = integers(2**bits, 256)
    scales, minimums = integers(64, 8), integers(64, 8)
    packed = bytearray(12)
    for i in range(4):
        packed[i] = scales[i] | (scales[i + 4] >> 4) << 6
        packed[i + 4] = minimums[i] | (minimums[i + 4] >> 4) << 6
        packed[i + 8] = scales[i + 4] & 15 | (minimums[i + 4] & 15) << 4
    low, high = bytearray(128), bytearray(32)
    for i, code in enumerate(codes):
        low[i // 64 * 32 + i % 32] |= (code & 15) << (4 * (i // 32 % 2))
        high[i % 32] |= (code >> 4) << (i // 32)
    data = struct.pack("<ee", d, m) + bytes(packed)
    data += bytes(high) * (type_id == Q5_K) + bytes(low)
    weights = [
        d * scales[i // 32] * code - m * minimums[i // 32]
        for i, code in enumerate(codes)
    ]
    return data, weights


@pytest.mark.parametrize("type_id", [Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K])
def test_decodes_block_layout(type_id):
    generator = torch.Generator().manual_seed(type_id)
    rows, expected = [], []
    block = BLOCK_TYPES[type_id]
    for _ in range(2):
        blocks = [
            encode_block(type_id, generator) for _ in range(512 // block.block_weights)
        ]
        rows.append(b"".join(data for data, _ in blocks))
        expected.append([x for _, weights in blocks for x in weights])
    data = torch.frombuffer(bytearray(b"".join(rows)), dtype=torch.uint8)
    decoded = block.decode(data.view(2, -1, block.block_bytes))

    def expand(values):
        return values.float().repeat_interleave(512 // values.shape[1], dim=1)

    actual = (decoded.codes.float() - block.zero_point) * expand(decoded.scale)
    if decoded.offset is not None:
        actual += expand(decoded.offset)
    # Products of two scale factors round to float16.
    torch.testing.assert_close(actual, torch.tensor(expected), rtol=2e-3, atol=2e-3)


def make_config():
    return PretrainedConfig(
        vocab_size=48,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.5,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=16,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=True,
    )


def convert(model, *, joined, quantize=None):
    """Convert like llama.cpp's ``conversion/qwen.py``, which this must mirror."""
    config = model.model_config
    keys, values = config.linear_num_key_heads, config.linear_num_value_heads
    split = 2 * keys * config.linear_key_head_dim

    def tile(tensor, dim=0):
        grouped = tensor.unflatten(dim, (keys, values // keys, -1))
        return grouped.transpose(dim, dim + 1).flatten(dim, dim + 2)

    tensors = {}

    def add(name, tensor):
        tensor = tensor.detach().float()
        if quantize is not None and tensor.ndim == 2 and "conv1d" not in name:
            type_id, encode = quantize
            tensors[name] = (type_id, tensor.shape, encode(tensor))
        else:
            tensors[name] = (F32, tensor.shape, raw(tensor))

    language = model.model.language_model
    add("token_embd.weight", language.embed_tokens.weight)
    add("output_norm.weight", language.norm.weight + 1)
    for index, layer in enumerate(language.layers):
        block = f"blk.{index}"
        add(f"{block}.attn_norm.weight", layer.input_layernorm.weight + 1)
        add(
            f"{block}.post_attention_norm.weight",
            layer.post_attention_layernorm.weight + 1,
        )
        for name in ("gate", "up", "down"):
            weight = getattr(layer.mlp, f"{name}_proj").weight
            add(f"{block}.ffn_{name}.weight", weight)
        if not layer.is_linear:
            mixer = layer.self_attn
            for name, module in (
                ("q", mixer.q_proj),
                ("k", mixer.k_proj),
                ("v", mixer.v_proj),
                ("output", mixer.o_proj),
            ):
                add(f"{block}.attn_{name}.weight", module.weight)
            add(f"{block}.attn_q_norm.weight", mixer.q_norm.weight + 1)
            add(f"{block}.attn_k_norm.weight", mixer.k_norm.weight + 1)
            continue
        mixer = layer.linear_attn

        def tile_values(tensor):
            return torch.cat((tensor[:split], tile(tensor[split:])))

        qkv = tile_values(mixer.in_proj_qkv.weight)
        gate = tile(mixer.in_proj_z.weight)
        alpha, beta = tile(mixer.in_proj_a.weight), tile(mixer.in_proj_b.weight)
        if joined:
            add(f"{block}.attn_qkv_gate.weight", torch.cat((qkv, gate)))
            add(f"{block}.ssm_beta_alpha.weight", torch.cat((beta, alpha)))
        else:
            add(f"{block}.attn_qkv.weight", qkv)
            add(f"{block}.attn_gate.weight", gate)
            add(f"{block}.ssm_beta.weight", beta)
            add(f"{block}.ssm_alpha.weight", alpha)
        add(f"{block}.ssm_conv1d.weight", tile_values(mixer.conv1d.weight.squeeze(1)))
        add(f"{block}.ssm_dt.bias", tile(mixer.dt_bias))
        add(f"{block}.ssm_a", -tile(mixer.A_log).exp())
        add(f"{block}.ssm_norm.weight", mixer.norm.weight)
        add(f"{block}.ssm_out.weight", tile(mixer.out_proj.weight, dim=1))
    return tensors


def make_model():
    with torch.random.fork_rng():
        torch.manual_seed(11)
        model = Qwen3_5(config=EngineConfig(make_config()), prefix="")
        # Constant initial values would hide a wrong order.
        for parameter in model.parameters():
            if parameter.ndim == 1:
                parameter.data.uniform_(0.1, 1.0)
    return model.requires_grad_(False).eval()


def load(path):
    with torch.device("meta"):
        model = Qwen3_5(config=EngineConfig(make_config()), prefix="")
    file = GGUFFile(path)
    sources = model.gguf_sources(file)
    load_gguf_weights(model, file, sources, torch.device("cpu"), torch.float32)
    return model.eval()


@pytest.mark.parametrize("joined", [False, True], ids=["separate", "joined"])
def test_dense_file_restores_every_parameter(tmp_path, joined):
    original = make_model()
    write_gguf(tmp_path / "model.gguf", convert(original, joined=joined))
    loaded = load(tmp_path / "model.gguf").state_dict()
    for name, expected in original.state_dict().items():
        assert torch.allclose(loaded[name], expected, atol=1e-6), name


@pytest.mark.parametrize("joined", [False, True], ids=["separate", "joined"])
@pytest.mark.parametrize(
    "quantize, tolerance",
    [((Q8_0, quantize_q8_0), 0.006), ((Q4_0, quantize_q4_0), 0.1)],
    ids=["q8_0", "q4_0"],
)
def test_quantized_file_keeps_matrices_packed(tmp_path, quantize, tolerance, joined):
    original = make_model()
    tensors = convert(original, joined=joined, quantize=quantize)
    write_gguf(tmp_path / "model.gguf", tensors)
    loaded = load(tmp_path / "model.gguf")
    packed = {
        name: module.weight.dequantize(torch.float32)
        for name, module in loaded.named_modules()
        if isinstance(module, (QuantizedLinear, QuantizedEmbedding))
    }
    assert len(packed) == 1 + 3 + 4 + 2 * 3
    mixer = original.model.language_model.layers[0].linear_attn
    loaded_mixer = loaded.model.language_model.layers[0].linear_attn
    for name in ("in_proj_a", "in_proj_b"):  # Too small to be worth packing.
        weight, expected = (getattr(x, name).weight for x in (loaded_mixer, mixer))
        assert (weight - expected).norm() / expected.norm() < tolerance, name
    for name, weight in packed.items():
        expected = original.get_submodule(name).weight
        assert (weight - expected).norm() / expected.norm() < tolerance, name

    tokens = torch.arange(9)
    actual, expected = (
        model.compute_logits(single_forward(model, tokens, tokens))
        for model in (loaded, original)
    )
    assert (actual - expected).norm() / expected.norm() < 4 * tolerance


def test_rejects_unsupported_types_before_loading(tmp_path):
    tensors = convert(make_model(), joined=False)
    _, shape, _ = tensors["blk.0.ffn_up.weight"]
    tensors["blk.0.ffn_up.weight"] = (Q3_K, shape, b"")
    write_gguf(tmp_path / "model.gguf", tensors)
    with pytest.raises(ValueError, match=r"blk\.0\.ffn_up\.weight \(Q3_K\)"):
        load(tmp_path / "model.gguf")


def test_rejects_other_architectures(tmp_path):
    write_gguf(tmp_path / "model.gguf", {}, architecture="llama")
    with pytest.raises(ValueError, match="'llama', expected 'qwen35'"):
        load(tmp_path / "model.gguf")


HF_SIZES = {
    "vocab_size": 48,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
}
HF_CASES = {
    "llama": (LlamaForCausalLM, LlamaConfig(**HF_SIZES, tie_word_embeddings=False)),
    "mistral": (
        MistralForCausalLM,
        MistralConfig(**HF_SIZES, sliding_window=None, tie_word_embeddings=False),
    ),
    "nemotron": (NemotronForCausalLM, NemotronConfig(**HF_SIZES)),
    "phi3": (Phi3ForCausalLM, Phi3Config(**HF_SIZES, pad_token_id=0)),
    "qwen2": (Qwen2ForCausalLM, Qwen2Config(**HF_SIZES, tie_word_embeddings=True)),
    "qwen3": (
        Qwen3ForCausalLM,
        Qwen3Config(**HF_SIZES, head_dim=16, tie_word_embeddings=True),
    ),
    "lfm2": (
        Lfm2ForCausalLM,
        Lfm2Config(
            **HF_SIZES,
            layer_types=["conv", "full_attention"],
            block_auto_adjust_ff_dim=False,
        ),
    ),
}
GEMMA_SIZES = {
    **HF_SIZES,
    "head_dim": 16,
    "global_head_dim": 32,
    "num_hidden_layers": 4,
    "layer_types": ["sliding_attention", "full_attention"] * 2,
    "sliding_window": 4,
    "final_logit_softcapping": 30.0,
    "hidden_size_per_layer_input": 0,
}
GEMMA_CASES = {
    "shared": Gemma4TextConfig(
        **GEMMA_SIZES | {"hidden_size_per_layer_input": 64, "num_kv_shared_layers": 2},
        vocab_size_per_layer_input=48,
    ),
    "moe": Gemma4TextConfig(
        **GEMMA_SIZES,
        attention_k_eq_v=True,
        num_global_key_value_heads=1,
        enable_moe_block=True,
        num_experts=6,
        top_k_experts=2,
        moe_intermediate_size=64,
    ),
}
# As in Google's files.
GEMMA_NAMES = {
    "embed_tokens": "token_embd",
    "embed_tokens_per_layer": "per_layer_token_embd",
    "per_layer_model_projection": "per_layer_model_proj",
    "per_layer_projection_norm": "per_layer_proj_norm",
    "norm": "output_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "post_attention_norm",
    "pre_feedforward_layernorm": "ffn_norm",
    "post_feedforward_layernorm": "post_ffw_norm",
    "pre_feedforward_layernorm_2": "pre_ffw_norm_2",
    "post_feedforward_layernorm_1": "post_ffw_norm_1",
    "post_feedforward_layernorm_2": "post_ffw_norm_2",
    "per_layer_input_gate": "inp_gate",
    "per_layer_projection": "proj",
    "post_per_layer_input_norm": "post_norm",
    "router.proj": "ffn_gate_inp",
    "router.scale": "ffn_gate_inp.scale",
    "router.per_expert_scale": "ffn_down_exps.scale",
    "experts.gate_up_proj": "ffn_gate_up_exps.weight",
    "experts.down_proj": "ffn_down_exps.weight",
    "layer_scalar": "layer_output_scale.weight",
}
# In order, so that longer names come before the ones they contain.
HF_NAMES = [
    ("model.embed_tokens", "token_embd"),
    ("model.embedding_norm", "token_embd_norm"),
    ("model.norm", "output_norm"),
    ("lm_head", "output"),
    ("model.layers", "blk"),
    ("input_layernorm", "attn_norm"),
    ("operator_norm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("self_attn.q_layernorm", "attn_q_norm"),
    ("self_attn.k_layernorm", "attn_k_norm"),
    ("self_attn.qkv_proj", "attn_qkv"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.out_proj", "attn_output"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.gate_up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("feed_forward.w1", "ffn_gate"),
    ("feed_forward.w2", "ffn_down"),
    ("feed_forward.w3", "ffn_up"),
    ("conv.conv", "shortconv.conv"),
    ("conv.in_proj", "shortconv.in_proj"),
    ("conv.out_proj", "shortconv.out_proj"),
]


def convert_hf(model, architecture, quantized):
    """Convert like llama.cpp's converters for these families."""
    tensors = {}
    for name, parameter in model.named_parameters():
        value = parameter.detach().float()
        if architecture == "llama" and (".q_proj." in name or ".k_proj." in name):
            heads = 4 if ".q_proj." in name else 2
            halves = value.unflatten(0, (heads, 2, -1))
            value = halves.transpose(1, 2).flatten(0, 2)
        if architecture == "nemotron" and name.endswith("norm.weight"):
            value = value + 1
        for ours, theirs in HF_NAMES:
            if ours in name:
                name = name.replace(ours, theirs, 1)
                if theirs != "blk":
                    break
        if ".conv.weight" in name:
            value = value.squeeze(1)
        elif quantized and value.ndim == 2:
            tensors[name] = (Q8_0, value.shape, quantize_q8_0(value))
            continue
        tensors[name] = (F32, value.shape, raw(value))
    return tensors


@pytest.mark.parametrize("quantized", [False, True], ids=["dense", "q8_0"])
@pytest.mark.parametrize("case", HF_CASES)
@torch.inference_mode()
def test_hf_models_match_their_gguf_conversion(tmp_path, case, quantized):
    model_type, config = HF_CASES[case]
    architecture = "llama" if case == "mistral" else case
    config = deepcopy(config)
    with torch.random.fork_rng():
        torch.manual_seed(3)
        original = model_type(config).eval()
        for name, parameter in original.named_parameters():
            if name.endswith(".bias"):  # Starts at zero, which would hide a loss.
                parameter.data.normal_(std=0.02)
    path = tmp_path / "model.gguf"
    write_gguf(path, convert_hf(original, architecture, quantized), architecture)
    # Adapting a model changes its config, so the two must not share one.
    loaded = load_hf_gguf(
        deepcopy(config), GGUFFile(path), torch.device("cpu"), torch.float32
    )
    packed = [x for x in loaded.modules() if isinstance(x, QuantizedLinear)]
    assert bool(packed) == quantized

    tokens = torch.arange(9)
    actual, expected = (
        model.compute_logits(single_forward(model, tokens, tokens))
        for model in (TransformersModel(loaded), adapt_from_hf(original))
    )
    error = (actual - expected).norm() / expected.norm()
    assert error < (0.03 if quantized else 1e-5)


def convert_gemma(model, quantized):
    tensors = {}
    for name, value in model.state_dict().items():
        if name == "lm_head.weight":  # Tied.
            continue
        path = name.removeprefix("model.").removesuffix(".weight")
        prefix = ""
        if path.startswith("layers."):
            _, index, path = path.split(".", 2)
            prefix = f"blk.{index}."
        target = prefix + GEMMA_NAMES[path] + ".weight" * name.endswith(".weight")
        value = value.float()
        is_matrix = value.ndim > 1 and "router" not in name
        if quantized and is_matrix:
            data = quantize_q8_0(value.reshape(-1, value.shape[-1]))
            tensors[target] = (Q8_0, value.shape, data)
        else:
            tensors[target] = (F32, value.shape, raw(value))
    return tensors


@pytest.mark.parametrize("quantized", [False, True], ids=["dense", "q8_0"])
@pytest.mark.parametrize("case", GEMMA_CASES)
@torch.inference_mode()
def test_gemma4_matches_its_gguf_conversion(tmp_path, case, quantized):
    config = GEMMA_CASES[case]
    with torch.random.fork_rng():
        torch.manual_seed(3)
        original = Gemma4ForCausalLM(deepcopy(config)).eval()
        for name, value in original.state_dict().items():
            if value.ndim == 1:  # Starts at one, which would hide a loss.
                value += torch.randn_like(value) / 5
            elif quantized and "router" not in name:
                # Rounding can change the choice of experts, so both need it. A tied
                # head comes second, and rounding again changes nothing.
                value.copy_(round_q8_0(value))
    write_gguf(tmp_path / "model.gguf", convert_gemma(original, quantized), "gemma4")
    loaded = load_hf_gguf(
        deepcopy(config),
        GGUFFile(tmp_path / "model.gguf"),
        torch.device("cpu"),
        torch.float32,
    )
    assert isinstance(loaded.get_input_embeddings(), QuantizedEmbedding) == quantized
    if case == "moe":
        experts = loaded.model.layers[0].experts
        assert isinstance(experts.down_proj, QuantizedStack) == quantized

    tokens = torch.arange(9)
    actual, expected = (
        model.compute_logits(single_forward(model, tokens, tokens))
        for model in (TransformersModel(loaded), adapt_from_hf(original))
    )
    error = (actual - expected).norm() / expected.norm()
    assert error < 1e-4


def test_unmapped_hf_model_types_are_rejected(tmp_path):
    write_gguf(tmp_path / "model.gguf", {}, architecture="gptneox")
    file = GGUFFile(tmp_path / "model.gguf")
    with pytest.raises(ValueError, match="'gpt_neox' models from GGUF; supported"):
        load_hf_gguf(GPTNeoXConfig(), file, torch.device("cpu"), torch.float32)


def test_layers_with_their_own_forward_reject_quantized_weights(tmp_path):
    """Our layer would drop the scale, and silently change the output."""

    class ScaledEmbedding(nn.Embedding):
        def forward(self, token_ids):
            return super().forward(token_ids) * 8

    weight = torch.ones(64, 64)
    tensors = {"token_embd.weight": (Q8_0, weight.shape, quantize_q8_0(weight))}
    write_gguf(tmp_path / "model.gguf", tensors)
    file = GGUFFile(tmp_path / "model.gguf")
    model = nn.Sequential(ScaledEmbedding(64, 64, device="meta"))
    sources = {"0.weight": GGUFSource("token_embd.weight")}
    with pytest.raises(ValueError, match=r"'0\.weight' cannot use quantized"):
        load_gguf_weights(model, file, sources, torch.device("cpu"), torch.float32)


@pytest.mark.parametrize(
    "convert", [lambda x: x - 1, lambda x: x.T, lambda x: x.unsqueeze(1)]
)
def test_quantized_matrices_reject_all_but_reordering(convert):
    file = SimpleNamespace(tensors={"x": GGUFTensor("x", (64, 64), Q8_0, 0)})
    with pytest.raises(ValueError, match="quantized x: not a reordering"):
        _converted_source(file, "x", convert)


def test_quantized_matrices_keep_the_order_of_their_conversion():
    file = SimpleNamespace(tensors={"x": GGUFTensor("x", (4, 64), Q8_0, 0)})
    rows, columns = torch.tensor([2, 0, 3, 1]), torch.arange(64).roll(16)
    source = _converted_source(file, "x", lambda x: x[rows][:, columns])
    assert source.rows.equal(rows)
    assert source.columns.equal(columns)
