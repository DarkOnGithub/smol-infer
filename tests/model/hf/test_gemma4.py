import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import ForwardContext
from smol_infer.telemetry import kernel_records
from tests.forward import single_forward
from tools.hf import adapt_from_hf

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]
WINDOW = 8
S, F = "sliding_attention", "full_attention"
SIZES = {
    "vocab_size": 96,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    # FlashInfer needs multiples of 64.
    "head_dim": 64,
    "global_head_dim": 128,
    "sliding_window": WINDOW,
    "final_logit_softcapping": 30.0,
    "max_position_embeddings": 256,
    "layer_types": [S, S, F, S, F],
    "num_hidden_layers": 5,
    "hidden_size_per_layer_input": 0,
    # HF's default for experts, grouped_mm, does not support float64 on CUDA.
    "experts_implementation": "eager",
}
LARGE = {
    **SIZES,
    "num_global_key_value_heads": 1,
    "attention_k_eq_v": True,
    "use_bidirectional_attention": "vision",
}
CONFIGS = {
    # The last three layers read the cache of layers 3 and 4.
    "e2b": {
        **SIZES,
        "num_key_value_heads": 1,
        "layer_types": [S, S, F, S, F, S, S, F],
        "num_hidden_layers": 8,
        "num_kv_shared_layers": 3,
        "use_double_wide_mlp": True,
        "hidden_size_per_layer_input": 16,
        "vocab_size_per_layer_input": 96,
    },
    "26b": {
        **LARGE,
        "enable_moe_block": True,
        "num_experts": 6,
        "top_k_experts": 2,
        "moe_intermediate_size": 24,
    },
    "31b": LARGE,
}

# Per request. Chunks end before, at, and past the window, next to requests that
# decode.
CHUNK_SIZES = [
    [13, 9, *[1] * 12],
    [5],
    [1, 3, 10, *[1] * 9],
    [24],
    [2, 11, 5, *[1] * 11],
]


def build_random(model_type, config, device="cpu", dtype=torch.float32):
    """Return a random HF model whose scales are not all one."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        model = model_type(config)
        with torch.no_grad():
            for key, tensor in model.state_dict().items():
                if "norm" in key or "scal" in key:
                    tensor.mul_(torch.rand_like(tensor) + 0.5)
    return model.to(device, dtype).eval()


def build(name, device="cpu", dtype=torch.float32):
    config = Gemma4TextConfig(**CONFIGS[name])
    return build_random(Gemma4ForCausalLM, config, device, dtype)


def random_tokens(length, device="cpu"):
    generator = torch.Generator().manual_seed(length)
    return torch.randint(1, 96, (length,), generator=generator).to(device)


def packed_logits(model, sequences, chunk_sizes):
    """Process each sequence in chunks, with the i-th chunks of all in one pack."""
    device = sequences[0].device
    manager = CacheManager(
        model.cache_layers(), CacheConfig(num_blocks=64, block_size=4), device=device
    )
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
        hidden = model(
            torch.cat([sequences[i][s.start : s.stop] for i, s in zip(active, spans)]),
            torch.tensor([p for span in spans for p in span], device=device),
            forward_context=ForwardContext(
                cache=manager.create_cache_context(metadata)
            ),
        )
        for i, size, logits in zip(
            active, sizes, model.compute_logits(hidden).split(sizes)
        ):
            requests[i].advance(size)
            outputs[i].append(logits)
            done[i] += size
    return [torch.cat(chunks) for chunks in outputs]


def exact_norm(module, x):
    """Compute HF's norm in the dtype of ``x``, where HF always uses float32."""
    normalized = x * (x.pow(2).mean(-1, keepdim=True) + module.variance_epsilon) ** -0.5
    return normalized * module.weight if module.with_scale else normalized


def check_logits(hf, atol):
    """Compare whole prompts and packed chunks with uncached forwards of ``hf``."""
    model = adapt_from_hf(hf)
    device = hf.device

    def assert_matches(actual, tokens):
        expected = hf(input_ids=tokens[None], use_cache=False).logits[0]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)

    for length in (1, WINDOW, 40):
        tokens = random_tokens(length, device)
        hidden = single_forward(model, tokens, torch.arange(length, device=device))
        assert_matches(model.compute_logits(hidden), tokens)

    sequences = [random_tokens(sum(sizes), device) for sizes in CHUNK_SIZES]
    for actual, tokens in zip(packed_logits(model, sequences, CHUNK_SIZES), sequences):
        assert_matches(actual, tokens)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CONFIGS)
@torch.inference_mode()
def test_logits_match_hf_at_every_token(name, device, monkeypatch):
    # In float32, rounding hides small mistakes: HF's own logits for the E2B config
    # differ by up to 7e-5 between CPU and CUDA.
    monkeypatch.setattr(Gemma4RMSNorm, "forward", exact_norm)
    check_logits(build(name, device, torch.float64), atol=1e-9)


@requires_cuda
@torch.inference_mode()
def test_float32_expert_kernel_matches_hf_at_every_token():
    # Float64 runs the reference instead of the Triton kernel. The tolerance is just
    # above the 7e-5 between HF's own runs. Truncating to TF32 gave errors of 1.6e-3.
    check_logits(build("26b", "cuda"), atol=1e-4)


def test_layers_sharing_keys_and_values_allocate_nothing():
    model = adapt_from_hf(build("e2b"))
    assert len(model.cache_layers()) == 5


@torch.inference_mode()
def test_only_the_adapted_model_uses_our_kernels():
    hf = build("26b")
    model = adapt_from_hf(hf)
    tokens = random_tokens(5)

    def kernels(forward):
        with torch.profiler.profile() as profiler:
            forward()
        return {record.name for record in kernel_records(profiler)}

    ours = {"moe_experts.torch", "rms_norm.torch"}
    assert ours <= kernels(lambda: single_forward(model, tokens, torch.arange(5)))
    assert not ours & kernels(lambda: hf(input_ids=tokens[None]))


@requires_cuda
@pytest.mark.parametrize("name", CONFIGS)
def test_bfloat16_generation_is_greedy_under_hf(name):
    exact = build(name, "cuda")
    hf = build(name, "cuda", torch.bfloat16)
    model = adapt_from_hf(hf)
    prompts = [random_tokens(length).tolist() for length in (3, 21, 9, 40)]
    engine = GenerationEngine(
        model,
        CacheManager(
            model.cache_layers(),
            CacheConfig(num_blocks=128, block_size=4),
            device="cuda",
        ),
        SchedulerConfig(
            max_active_requests=4,
            max_prefill_requests=4,
            max_batch_requests=4,
            prefill_chunk_size=11,
            max_seq_len=80,
        ),
    )
    try:
        states = [
            engine.submit(str(index), prompt, 3 * WINDOW)
            for index, prompt in enumerate(prompts)
        ]
        while engine.has_pending:
            engine.step()
    finally:
        engine.close()
    for prompt, state in zip(prompts, states):
        output = torch.tensor(state.output_token_ids, device="cuda")
        assert len(output) == 3 * WINDOW
        tokens = torch.tensor(prompt, device="cuda")
        tokens = torch.cat((tokens, output[:-1]))[None]
        with torch.inference_mode():
            logits, reference = (
                reference_model(input_ids=tokens, use_cache=False)
                .logits[0, len(prompt) - 1 :]
                .float()
                for reference_model in (hf, exact)
            )
        # Tokens whose logits are closer than HF's own rounding error are ties.
        rounding = (logits - reference).abs().max()
        chosen = logits.gather(1, output[:, None])[:, 0]
        assert (logits.max(dim=1).values - chosen <= 2 * rounding).all()
