import pytest
import torch
from torch.nn import functional as F
from transformers.core_model_loading import Inkling2LoopDequantizeExperts
from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight

from smol_infer.kernels import use_kernel
from smol_infer.kernels.moe import experts_triton, group_by_expert
from smol_infer.kernels.quantized import block_float_expert_linear, pack_block_float

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
FORMATS = ["fp8", "mxfp8", "nvfp4"]


def random_e4m3(shape, generator):
    """Return all codes but NaN, so including zeros and subnormal numbers."""
    codes = torch.randint(0, 255, shape, generator=generator, dtype=torch.uint8)
    codes[codes == 0x7F] = 0
    return codes.view(torch.float8_e4m3fn)


def dequantize_with_hf(weight, scale, amax=None, denominator=None):
    names = ["weight", "scale", "amax", "denominator"]
    tensors = dict(zip(names, (weight, scale, amax, denominator)))
    tensors = {name: x for name, x in tensors.items() if x is not None}
    return Inkling2LoopDequantizeExperts().convert(tensors, names, ["out"])["out"]


def make_weight(weight_format, experts, rows, columns, device="cpu"):
    """Return a packed stack and the BF16 matrices Transformers unpacks it to."""
    generator = torch.Generator().manual_seed(rows)
    shape = (experts, rows, columns)
    if weight_format == "nvfp4":
        codes = torch.randint(
            0, 256, (*shape[:2], columns // 2), generator=generator, dtype=torch.uint8
        )
        scale = random_e4m3((*shape[:2], columns // 16), generator)
        amax, denominator = (
            torch.rand(experts, generator=generator),
            torch.tensor([7e3]),
        )
        dense = dequantize_with_hf(codes, scale, amax, denominator)
        packed = pack_block_float(
            codes.to(device),
            scale.to(device),
            bits=4,
            scale_columns=16,
            factor=(amax / denominator).to(device),
        )
    elif weight_format == "mxfp8":
        codes = random_e4m3(shape, generator)
        exponents = torch.randint(
            110, 122, (*shape[:2], columns // 32), generator=generator
        ).to(torch.uint8)
        dense = dequantize_with_hf(codes, exponents)
        packed = pack_block_float(
            codes.to(device),
            exponents.view(torch.float8_e8m0fnu).to(device),
            scale_columns=32,
        )
    else:
        codes = random_e4m3(shape, generator)
        blocks = (experts, -(-rows // 128), -(-columns // 128))
        scale = torch.rand(blocks, generator=generator) / 256
        dense = _dequantize_fp8_weight(codes, scale, [128, 128], torch.float32)
        dense = dense.bfloat16()
        packed = pack_block_float(
            codes.to(device), scale.to(device), scale_rows=128, scale_columns=128
        )
    return packed, dense.to(device)


@pytest.mark.parametrize("weight_format", FORMATS)
def test_unpacks_like_transformers(weight_format):
    packed, dense = make_weight(weight_format, 3, 150, 192)
    assert packed.shape == dense.shape
    torch.testing.assert_close(packed.dequantize(torch.bfloat16), dense, rtol=0, atol=0)
    torch.testing.assert_close(
        packed[1].dequantize(torch.bfloat16), dense[1], rtol=0, atol=0
    )


def assert_products_match(actual, x, dense, dtype):
    assert actual.dtype == dtype
    expected = torch.einsum("pc,prc->pr", x.double(), dense.double())
    error = (actual.double() - expected).norm() / expected.norm()
    # BF16 output rounding alone gives about 2e-3.
    assert error < (4e-3 if dtype == torch.bfloat16 else 1e-5)


# 150 rows leave a partial row block. Token counts cover one token, padded blocks,
# several blocks, and unpacking first.
@requires_cuda
@pytest.mark.parametrize("weight_format", FORMATS)
@pytest.mark.parametrize("tokens", [1, 7, 100, 300])
@torch.inference_mode()
def test_linear_matches_unpacked_weights(tokens, weight_format):
    packed, dense = make_weight(weight_format, 2, 150, 576, device="cuda")
    generator = torch.Generator("cuda").manual_seed(tokens)
    x = torch.randn(tokens, 576, generator=generator, device="cuda").bfloat16()
    actual = use_kernel("block_float_linear", "cuda", "triton")(x, packed[1])
    assert actual.dtype == torch.bfloat16
    expected = F.linear(x.float(), dense[1].float())
    error = (actual.float() - expected).norm() / expected.norm()
    assert error < 4e-3


# With one pair per block, blocks have no order. Both numbers of pairs per token
# occur, because only the first of an expert's two matrices reads each token twice.
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight_format", FORMATS)
@pytest.mark.parametrize("size", [1, 16, 64])
@pytest.mark.parametrize("fan_out", [1, 2])
@torch.inference_mode()
def test_expert_linear_matches_unpacked_weights(fan_out, size, weight_format, dtype):
    experts, tokens = 5, 90
    packed, _ = make_weight(weight_format, experts, 150, 576, device="cuda")
    generator = torch.Generator("cuda").manual_seed(size)
    x = torch.randn(tokens, 576, generator=generator, device="cuda").to(dtype)
    # The last expert stays unused.
    choices = torch.randint(
        experts - 1, (tokens * fan_out, 1), generator=generator, device="cuda"
    )
    blocks = group_by_expert(choices, experts, size)
    actual = block_float_expert_linear(x, packed, blocks, fan_out)
    inputs = x.repeat_interleave(fan_out, 0)
    dense = packed.dequantize(dtype)[choices[:, 0]]
    assert_products_match(actual, inputs, dense, dtype)


# Scratch memory for two matrices divides five experts into uneven groups.
@requires_cuda
@pytest.mark.parametrize("weight_format", FORMATS)
@torch.inference_mode()
def test_experts_unpacked_in_groups_match_the_reference(weight_format, monkeypatch):
    experts, tokens, dim, inner = 5, 400, 576, 128
    monkeypatch.setattr(experts_triton, "MAX_SCRATCH_WEIGHTS", 2 * 2 * inner * dim)
    monkeypatch.setattr(experts_triton, "_MIN_UNPACKED_PAIRS", {4: 1, 8: 1})
    gate_up, _ = make_weight(weight_format, experts, 2 * inner, dim, device="cuda")
    down, _ = make_weight(weight_format, experts, dim, inner, device="cuda")
    generator = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(tokens, dim, generator=generator, device="cuda").bfloat16()
    # The third expert stays unused.
    scores = torch.rand(tokens, experts, generator=generator, device="cuda")
    scores[:, 2] = -1
    weights, index = scores.topk(2)
    inputs = (x, index, weights, gate_up, down, lambda gate, up: gate.sigmoid() * up)
    expected = use_kernel("moe_experts", "cuda", "torch")(*inputs).float()
    actual = use_kernel("moe_experts", "cuda", "triton")(*inputs).float()
    assert (actual - expected).norm() / expected.norm() < 1e-2
