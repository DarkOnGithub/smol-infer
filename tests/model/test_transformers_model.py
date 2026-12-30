import gc
import weakref

import pytest
import torch
from transformers import (
    GraniteConfig,
    GraniteForCausalLM,
    Lfm2Config,
    Lfm2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Mamba2Config,
    Mamba2ForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3NextConfig,
    Qwen3NextForCausalLM,
)
from transformers.modeling_layers import MtpModel

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import TransformersModel
from smol_infer.telemetry import kernel_records
from tests.forward import single_forward
from tools.hf import adapt_from_hf

SIZES = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
}
DELTA_SIZES = {
    **SIZES,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 6,
}
MOE_SIZES = {
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "num_experts": 4,
    "num_experts_per_tok": 2,
}
CASES = {
    # Recurrent layers other than Qwen's: a state-space model, and convolutions.
    "mamba2": (
        Mamba2ForCausalLM,
        Mamba2Config(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            state_size=4,
            num_heads=8,
            head_dim=8,
            pad_token_id=0,
            bos_token_id=0,
            eos_token_id=0,
        ),
    ),
    "lfm2": (
        Lfm2ForCausalLM,
        Lfm2Config(
            **{key: size for key, size in SIZES.items() if key != "head_dim"},
            layer_types=["conv", "full_attention"],
        ),
    ),
    "llama": (LlamaForCausalLM, LlamaConfig(**SIZES)),
    # Shorter than the prompts, so that blocks leave the window.
    "mistral": (MistralForCausalLM, MistralConfig(**SIZES, sliding_window=4)),
    "qwen3": (Qwen3ForCausalLM, Qwen3Config(**SIZES)),
    "qwen3_5": (Qwen3_5ForCausalLM, Qwen3_5TextConfig(**DELTA_SIZES)),
    "qwen3_5_moe": (
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeTextConfig(**DELTA_SIZES, **MOE_SIZES),
    ),
    # Has the delta rule, but in a block that we do not replace.
    "qwen3_next": (Qwen3NextForCausalLM, Qwen3NextConfig(**DELTA_SIZES, **MOE_SIZES)),
}


def build(model_type, config):
    with torch.random.fork_rng():
        torch.manual_seed(5)
        return model_type(config).eval()


@pytest.mark.parametrize("prefix_caching", [False, True], ids=["plain", "prefix"])
@pytest.mark.parametrize("name", CASES)
def test_concurrent_chunked_generation_matches_hf(name, prefix_caching):
    hf = build(*CASES[name])
    new_tokens = 6
    shared = [3, 17, 42, 8, 25, 9, 31, 2]
    prompts = [shared + [5], shared + [11, 7, 1], [6], [40, 12, 33, 4, 21]]
    expected = [
        hf.generate(
            torch.tensor([prompt]),
            max_new_tokens=new_tokens,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )[0, len(prompt) :].tolist()
        for prompt in prompts
    ]

    model = adapt_from_hf(hf)
    manager = CacheManager(
        model.cache_layers(),
        CacheConfig(num_blocks=64, block_size=2, enable_prefix_caching=prefix_caching),
        device="cpu",
    )
    # Three-token chunks make forwards mix prefill of several lengths with decode.
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=4,
            max_prefill_requests=4,
            max_batch_requests=4,
            prefill_chunk_size=3,
            max_seq_len=32,
        ),
    )
    try:
        states = [
            engine.submit(str(index), prompt, new_tokens)
            for index, prompt in enumerate(prompts)
        ]
        while engine.has_pending:
            engine.step()
        assert [list(state.output_token_ids) for state in states] == expected
    finally:
        engine.close()


@pytest.mark.parametrize("name", CASES)
def test_model_does_not_keep_the_cache_of_a_deleted_engine(name):
    model = adapt_from_hf(build(*CASES[name]))
    manager = CacheManager(
        model.cache_layers(), CacheConfig(num_blocks=8, block_size=2), device="cpu"
    )
    tensors = [
        weakref.ref(tensor)
        for layer in model.cache_layers()
        for tensor in manager.get_cache_tensors(layer).values()
    ]
    engine = GenerationEngine(model, manager, SchedulerConfig(max_seq_len=16))
    engine.submit("request", [3, 17, 42], 3)
    while engine.has_pending:
        engine.step()
    engine.close()
    del engine, manager
    gc.collect()
    assert tensors
    assert all(tensor() is None for tensor in tensors)


def runs_kernel(name, forward):
    with torch.inference_mode(), torch.profiler.profile() as profiler:
        forward()
    return any(name in record.name for record in kernel_records(profiler))


@pytest.mark.parametrize("name", ["qwen3_5", "qwen3_next"])
def test_only_the_adapted_model_uses_our_delta_rule(name):
    # A transformers upgrade could rename its kernels, silently undoing this.
    hf = build(*CASES[name])
    model = adapt_from_hf(hf)
    tokens = torch.arange(5)
    kernel = "gated_delta_rule"
    assert runs_kernel(kernel, lambda: single_forward(model, tokens, tokens))
    assert not runs_kernel(kernel, lambda: hf(input_ids=tokens[None]))


@pytest.mark.parametrize("name", ["qwen3_5", "qwen3_5_moe"])
def test_adapted_qwen_blocks_decode_in_place(name):
    # Without the block's name, this would silently fall back to copying states.
    model = adapt_from_hf(build(*CASES[name]))
    manager = CacheManager(
        model.cache_layers(), CacheConfig(num_blocks=8, block_size=2), device="cpu"
    )
    engine = GenerationEngine(model, manager, SchedulerConfig())
    engine.submit("request", [3, 17, 42], 3)

    def generate():
        while engine.has_pending:
            engine.step()

    assert runs_kernel("gated_delta_decode", generate)


def test_mtp_heads_with_several_layers_are_rejected():
    model_type, config = CASES["llama"]
    config = model_type.config_class(**SIZES, num_mtp_layers=2)
    hf = build(model_type, config)
    with pytest.raises(ValueError, match="one ordinary layer"):
        TransformersModel(hf, MtpModel(hf, 2))


def test_scaled_logits_are_rejected():
    hf = build(GraniteForCausalLM, GraniteConfig(**SIZES, logits_scaling=8.0))
    with pytest.raises(ValueError, match="post-processes its logits"):
        TransformersModel(hf)
