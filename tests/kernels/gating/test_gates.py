import pytest
import torch

import smol_infer.kernels.gating  # noqa: F401
from smol_infer.kernels import use_kernel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
TOKENS, DIM = 5, 700  # Not a multiple of the columns per program.


@pytest.fixture(params=[torch.bfloat16, torch.float32])
def dtype(request):
    return request.param


def randn(*shape, dtype, seed=0):
    generator = torch.Generator("cuda").manual_seed(seed)
    return (torch.randn(shape, generator=generator, device="cuda") * 3).to(dtype)


def check(name, *inputs, dtype):
    """Compare the default kernel for ``dtype`` with the reference."""
    expected = use_kernel(name, "cuda", "torch")(*inputs)
    kernel = use_kernel(name, "cuda", dtype=dtype)
    assert kernel is not use_kernel(name, "cuda", "torch")
    actual = kernel(*inputs)
    # Float32 math differs in its last bits, which can flip a rounding to bfloat16.
    rtol = 2**-7 if actual.dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=rtol)


@pytest.mark.parametrize("name", ["sigmoid_gate", "softcapped_swiglu"])
def test_gates_match_the_reference_on_halves_of_a_projection(name, dtype):
    first, second = randn(TOKENS, 2 * DIM, dtype=dtype).chunk(2, dim=-1)
    caps = (4.0, 25.0) if name == "softcapped_swiglu" else ()
    check(name, first, second, *caps, dtype=dtype)


def test_blend_message_matches_the_reference_on_strided_messages(dtype):
    message = randn(TOKENS, 4, DIM, dtype=torch.float32)[:, 1]
    hidden = randn(TOKENS, DIM, dtype=dtype, seed=1)
    forget, accept = (randn(TOKENS, DIM, dtype=torch.float32, seed=s) for s in (2, 3))
    check("blend_message", hidden, message, forget, accept, dtype=dtype)


def test_mix_streams_matches_the_reference(dtype):
    streams = randn(TOKENS, 4 * DIM, dtype=dtype)
    gate = randn(TOKENS, 4 * DIM, dtype=dtype, seed=1)
    check("mix_streams", streams, gate, 4, dtype=dtype)


@pytest.mark.parametrize("queries", [1, 4])
@pytest.mark.parametrize("count", [0, 1, 4])
def test_attend_to_states_matches_the_reference(count, queries, dtype):
    # Messages skip the first states of each token.
    states = randn(TOKENS, 6, DIM, dtype=dtype)[:, 6 - count :]
    last = randn(TOKENS, DIM, dtype=torch.float32, seed=1)
    # Large enough for the weights to differ a lot, in either order.
    query = randn(queries, DIM, dtype=torch.float32, seed=2)
    check("attend_to_states", query, states, last, 1e-6, dtype=dtype)
