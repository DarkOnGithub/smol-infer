import pytest
import torch
from torch.nn import functional as F

from smol_infer.kernels import use_kernel
from smol_infer.kernels.moe import experts_triton, group_by_expert
from smol_infer.kernels.quantized import (
    QuantizedStack,
    pack_weight,
    quantized_expert_linear,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
EXPERTS, TOP_K, DIM, INNER = 7, 2, 100, 40


def activation(gate, up):
    return F.gelu(gate, approximate="tanh") * up


def make_inputs(tokens, device="cpu", dtype=torch.float32):
    """Return kernel inputs where expert 3 is unused and expert 0 is popular."""
    generator = torch.Generator().manual_seed(tokens)
    scores = torch.rand(tokens, EXPERTS, generator=generator)
    scores[:, 0] += 0.7
    scores[:, 3] = -1
    weights, index = scores.topk(TOP_K)
    hidden = torch.randn(tokens, DIM, generator=generator)
    gate_up = torch.randn(EXPERTS, 2 * INNER, DIM, generator=generator) / 10
    down = torch.randn(EXPERTS, DIM, INNER, generator=generator) / 6
    return (
        hidden.to(device, dtype),
        index.to(device),
        weights.to(device),
        gate_up.to(device, dtype),
        down.to(device, dtype),
        activation,
    )


@pytest.mark.parametrize("tokens", [1, 9, 50])
def test_reference_matches_running_every_expert_on_every_token(tokens):
    hidden, index, weights, gate_up, down, _ = inputs = make_inputs(tokens)
    gate, up = torch.einsum("eid,td->tei", gate_up, hidden).chunk(2, dim=-1)
    results = torch.einsum("edi,tei->ted", down, activation(gate, up))
    chosen = results.gather(1, index[..., None].expand(-1, -1, DIM))
    expected = (chosen * weights[..., None]).sum(1)
    actual = use_kernel("moe_experts", "cpu")(*inputs)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("size", [1, 4, 16])
@pytest.mark.parametrize("tokens", [1, 9, 50])
def test_blocks_hold_every_pair_once_with_its_expert(tokens, size):
    index = make_inputs(tokens)[1]
    blocks = group_by_expert(index, EXPERTS, size)
    if size == 1:
        assert torch.equal(blocks.expert, index.flatten())
        return
    found = {}
    for expert, first, count in zip(
        blocks.expert.tolist(), blocks.first.tolist(), blocks.count.tolist()
    ):
        assert 0 <= expert < EXPERTS
        assert 0 <= count <= size
        for pair in blocks.order[first : first + count].tolist():
            assert pair not in found
            found[pair] = expert
    assert [found[pair] for pair in range(index.numel())] == index.flatten().tolist()


def make_stack(experts, rows, columns, bits, generator):
    """Return a random stack of integer weights, in the formats of GGUF files."""
    shape = (experts * rows, columns)
    codes = torch.randint(0, 2**bits, shape, generator=generator, dtype=torch.uint8)
    scale_columns = 32 if bits == 4 else 16
    scales = torch.rand(shape[0], columns // scale_columns, generator=generator)
    weight = pack_weight(
        codes.cuda(), bits, 2 ** (bits - 1), (scales / 100).half().cuda()
    )
    return QuantizedStack(weight, experts)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("tokens", [1, 3, 40, 700])
def test_quantized_stacks_match_their_unpacked_matrices(tokens, bits, dtype):
    generator = torch.Generator().manual_seed(bits)
    _, index, weights, *_ = make_inputs(tokens, "cuda", dtype)
    hidden = torch.randn(tokens, 128, generator=generator).to("cuda", dtype)
    # 80 rows leave the last block of rows incomplete.
    gate_up = make_stack(EXPERTS, 128, 128, bits, generator)
    down = make_stack(EXPERTS, 80, 64, bits, generator)
    dense = [
        torch.stack([x[expert].dequantize(torch.float32) for expert in range(EXPERTS)])
        for x in (gate_up, down)
    ]

    def project(weight, x, expert):
        return x @ weight[expert].T

    expected = torch.zeros(tokens, 80, device="cuda")
    for rank in range(TOP_K):
        for token in range(tokens):
            expert = index[token, rank]
            gate, up = project(dense[0], hidden[token].float(), expert).chunk(2)
            result = project(dense[1], activation(gate, up), expert)
            expected[token] += weights[token, rank] * result
    # All block sizes, whichever the kernel would choose.
    blocks = [group_by_expert(index, EXPERTS, size) for size in (1, 16, 64)]
    for block in blocks:
        gate, up = quantized_expert_linear(hidden, gate_up, block, TOP_K).chunk(2, -1)
        results = quantized_expert_linear(activation(gate, up), down, block, 1)
        actual = (results.float().view(tokens, TOP_K, 80) * weights[..., None]).sum(1)
        error = (actual - expected).norm() / expected.norm()
        assert error < (1e-5 if dtype == torch.float32 else 1e-2)


# Scratch memory for two matrices divides seven experts into uneven groups.
@requires_cuda
@pytest.mark.parametrize("bits", [4, 6, 8])
def test_stacks_unpacked_in_groups_match_unpacking_in_registers(bits, monkeypatch):
    generator = torch.Generator().manual_seed(bits)
    _, index, weights, *_ = make_inputs(700, "cuda", torch.bfloat16)
    hidden = torch.randn(700, 128, generator=generator).cuda().bfloat16()
    gate_up = make_stack(EXPERTS, 128, 128, bits, generator)
    down = make_stack(EXPERTS, 128, 64, bits, generator)
    monkeypatch.setattr(experts_triton, "MAX_SCRATCH_WEIGHTS", 2 * 128 * 128)
    results = []
    for limit in (10**9, 1):
        limits = dict.fromkeys(("planes", "offset", "plain"), limit)
        monkeypatch.setattr(experts_triton, "_MIN_UNPACKED_INTEGER_PAIRS", limits)
        kernel = use_kernel("moe_experts", "cuda", "triton")
        results.append(kernel(hidden, index, weights, gate_up, down, activation))
    expected, actual = (x.float() for x in results)
    assert (actual - expected).norm() / expected.norm() < 5e-3


# Token counts cover single pairs, small blocks, and large ones.
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 3, 40, 700])
def test_triton_matches_the_reference(tokens, dtype):
    inputs = make_inputs(tokens, "cuda", dtype)
    expected = use_kernel("moe_experts", "cuda", "torch")(*inputs)
    actual = use_kernel("moe_experts", "cuda", dtype=dtype)(*inputs)
    assert actual.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    else:
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 4e-3  # BF16 output rounding alone gives about 2e-3.
