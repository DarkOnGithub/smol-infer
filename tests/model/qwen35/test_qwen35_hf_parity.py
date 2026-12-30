import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.engine_config import EngineConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import Qwen3_5, load_model
from tests.engine.test_generation import DEVICES
from tests.engine.test_speculation import generate, make_drafter, tokens
from tests.forward import single_forward, single_mtp_forward
from tools.hf import build_from_hf


@pytest.fixture(scope="module", params=[True, False], ids=["tied", "untied"])
def models(request):
    """HF reference and our model, backed by the same weight storage."""
    config = Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "full_attention"] * 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 6,
            "mtp_num_hidden_layers": 1,
            "tie_word_embeddings": request.param,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 0],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 16,
            "num_heads": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        tie_word_embeddings=request.param,
    )
    with torch.random.fork_rng():
        torch.manual_seed(5)
        hf = Qwen3_5ForConditionalGeneration(config).eval()
        # HF zero-initializes norm scales, which would hide a swapped norm.
        with torch.no_grad():
            for name, parameter in hf.named_parameters():
                if "norm" in name:
                    parameter.add_(torch.randn_like(parameter), alpha=0.1)
    return hf, build_from_hf(Qwen3_5, hf)


def test_shares_hf_storage(models):
    hf, model = models
    source = hf.state_dict()
    for name, parameter in model.named_parameters():
        assert parameter.data_ptr() == source[name].data_ptr(), name


@torch.inference_mode()
def test_logits_match_hf(models):
    hf, model = models
    tokens = torch.arange(26).reshape(2, 13) * 7 % 64
    hidden = [single_forward(model, row, torch.arange(13)) for row in tokens]
    torch.testing.assert_close(
        model.compute_logits(torch.stack(hidden)),
        hf(input_ids=tokens).logits,
        rtol=1e-4,
        atol=1e-5,
    )


@torch.inference_mode()
def test_cached_generation_matches_hf(models):
    hf, model = models
    prompt = [3, 17, 42, 8, 25]
    new_tokens = 8
    expected = hf.generate(
        torch.tensor([prompt]),
        max_new_tokens=new_tokens,
        do_sample=False,
        eos_token_id=None,
        pad_token_id=0,
    )[0, len(prompt) :].tolist()
    manager = CacheManager(
        model.cache_layers(),
        CacheConfig(num_blocks=8, block_size=2),
        device=torch.device("cpu"),
    )
    engine = GenerationEngine(
        model,
        manager,
        SchedulerConfig(
            max_active_requests=1,
            max_prefill_requests=1,
            max_seq_len=len(prompt) + new_tokens,
        ),
    )
    try:
        state = engine.submit("request", prompt, new_tokens, set())
        while engine.has_pending:
            engine.step()
        assert list(state.output_token_ids) == expected
    finally:
        engine.close()


@pytest.fixture(scope="module")
def mtp_checkpoint(models, tmp_path_factory):
    """A checkpoint of the reference with random weights for an MTP head."""
    hf, _ = models
    path = tmp_path_factory.mktemp("checkpoint")
    hf.save_pretrained(path)
    with torch.device("meta"):
        native = Qwen3_5(config=EngineConfig(hf.config), prefix="")
        native.add_mtp()
    generator = torch.Generator().manual_seed(7)
    head = {
        f"mtp.{name}": 0.2 * torch.randn(weight.shape, generator=generator)
        for name, weight in native.mtp.state_dict().items()
    }
    file = path / "model.safetensors"
    save_file(load_file(file) | head, file, metadata={"format": "pt"})
    return path


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_adapted_mtp_head_matches_ours(mtp_checkpoint, device):
    native, adapter = (
        load_model(mtp_checkpoint, device, torch.float32, implementation, mtp=True)
        for implementation in ("native", "transformers")
    )
    token_ids = torch.arange(13, device=device) * 7 % 64
    positions = torch.arange(13, device=device)
    previous = torch.randn(13, 32, generator=torch.Generator().manual_seed(3))
    inputs = token_ids, positions, previous.to(device)
    torch.testing.assert_close(
        single_mtp_forward(adapter, *inputs),
        single_mtp_forward(native, *inputs),
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.parametrize("kind", ["noisy", "mtp"])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_adapted_models_can_speculate(mtp_checkpoint, kind, device):
    model = load_model(mtp_checkpoint, device, torch.float32, "transformers", mtp=True)
    states = generate(model, make_drafter(kind, model))
    assert tokens(states) == tokens(generate(model))
    if kind == "noisy":
        # Both outcomes occur, so HF's recurrent layers were rewound.
        accepted = sum(state.stats.accepted_tokens for state in states)
        assert 0 < accepted < sum(state.stats.drafted_tokens for state in states)
