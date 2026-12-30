import pytest
import torch

import smol_infer.kernels.norm  # noqa: F401
from smol_infer.kernels import use_kernel

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
DTYPES = [torch.bfloat16, torch.float32]


def randn(shape, dtype, seed=0):
    generator = torch.Generator("cuda").manual_seed(seed)
    return (torch.randn(shape, generator=generator, device="cuda") * 20).to(dtype)


def assert_close(actual, expected):
    # Sums differ in their last float32 bits, which can flip a rounding.
    rtol = 2**-7 if actual.dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=1e-30, rtol=rtol)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize(
    ("shape", "groups"),
    [((1, 5, 4, 32), 1), ((1, 7, 100), 1), ((3, 2816), 1), ((1, 3, 400), 4)],
)
def test_triton_matches_the_reference(shape, groups, gated, dtype):
    x = randn(shape, dtype)
    weight = randn((groups, shape[-1] // groups), dtype, seed=1)
    if groups == 1:
        weight = weight[0]
    gate = randn(shape, dtype, seed=2) / 10 if gated else None
    expected = use_kernel("rms_norm", "cuda", "torch")(x, weight, 1e-6, gate)
    actual = use_kernel("rms_norm", "cuda", "triton")(x, weight, 1e-6, gate)
    assert_close(actual, expected)


def test_groups_are_normalized_separately():
    x = torch.randn(3, 8)
    weight = torch.randn(2, 4)
    expected = torch.cat(
        [
            part * scale / (part.square().mean(-1, keepdim=True) + 1e-6).sqrt()
            for part, scale in zip(x.chunk(2, dim=-1), weight)
        ],
        dim=-1,
    )
    torch.testing.assert_close(use_kernel("rms_norm", "cpu")(x, weight, 1e-6), expected)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scaled", [False, True])
def test_clip_norm_matches_the_reference(scaled, dtype):
    x = randn((6, 3, 100), dtype)
    x[::2] /= 100  # Short enough to be left alone.
    scales = (None, None)
    if scaled:
        scales = randn((3, 100), dtype, seed=1), randn((6,), torch.float32, seed=2)
    expected = use_kernel("clip_norm", "cuda", "torch")(x, 7.0, *scales)
    actual = use_kernel("clip_norm", "cuda", "triton")(x, 7.0, *scales)
    assert_close(actual, expected)
