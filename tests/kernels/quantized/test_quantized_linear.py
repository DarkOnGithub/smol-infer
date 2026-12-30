import pytest
import torch
from torch.nn import functional as F

from smol_infer.kernels import use_kernel
from smol_infer.kernels.quantized import pack_weight

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
# Bits, zero point, columns per scale, and whether groups have offsets.
FORMATS = [(4, 8, 32, False), (4, 0, 32, True), (5, 0, 32, True), (6, 32, 16, False)]
FORMATS += [(8, 0, 32, False)]


def make_weight(rows, columns, bits, zero_point, group, has_offset, device="cpu"):
    """Return a packed weight and the float32 matrix it must equal."""
    generator = torch.Generator().manual_seed(bits)
    if bits == 8:
        codes = torch.randint(
            -128, 128, (rows, columns), generator=generator, dtype=torch.int8
        )
    else:
        codes = torch.randint(
            0, 2**bits, (rows, columns), generator=generator, dtype=torch.uint8
        )

    def per_group(size):
        return torch.rand(rows, columns // size, generator=generator).half() / 64

    scale = per_group(group)
    offset = -per_group(32) if has_offset else None
    dense = (codes.float() - zero_point) * scale.float().repeat_interleave(group, 1)
    if offset is not None:
        dense += offset.float().repeat_interleave(32, 1)
    parts = [None if x is None else x.to(device) for x in (scale, offset)]
    packed = pack_weight(codes.to(device), bits, zero_point, *parts)
    return packed, dense.to(device)


@pytest.mark.parametrize("weight_format", FORMATS)
def test_packing_preserves_weights_and_selected_rows(weight_format):
    packed, dense = make_weight(5, 192, *weight_format)
    assert (packed.rows, packed.columns) == dense.shape
    torch.testing.assert_close(packed.dequantize(torch.float32), dense)
    rows = torch.tensor([3, 0, 3])
    selected = packed.select(rows).dequantize(torch.float32)
    torch.testing.assert_close(selected, dense[rows])


# Few rows split columns across programs; 40 leaves a partial row block. Token
# counts cover one token, padded and exact blocks, several, and unpacking first.
@requires_cuda
@pytest.mark.parametrize("weight_format", FORMATS)
@pytest.mark.parametrize("rows, columns", [(40, 1024), (300, 192)])
@pytest.mark.parametrize("tokens", [1, 16, 33, 200, 300])
def test_triton_matches_dense_matmul(tokens, rows, columns, weight_format):
    packed, dense = make_weight(rows, columns, *weight_format, device="cuda")
    generator = torch.Generator("cuda").manual_seed(tokens)
    x = torch.randn(tokens, columns, generator=generator, device="cuda")
    x = x.to(torch.bfloat16)
    kernel = use_kernel("quantized_linear", "cuda", "triton")
    actual = kernel(x, packed)
    assert actual.dtype == torch.bfloat16
    expected = F.linear(x.float(), dense.bfloat16().float())
    error = (actual.float() - expected).norm() / expected.norm()
    assert error < 4e-3  # BF16 output rounding alone gives about 2e-3.


@requires_cuda
@pytest.mark.parametrize("weight_format", FORMATS)
@pytest.mark.parametrize("columns", [1024, 576])  # Segments of 256 and 64 columns.
def test_int8_activations_stay_close_despite_outliers(columns, weight_format):
    packed, dense = make_weight(300, columns, *weight_format, device="cuda")
    generator = torch.Generator("cuda").manual_seed(columns)
    x = torch.randn(200, columns, generator=generator, device="cuda")
    x[:, 5] *= 30  # Models have such channels; they must not flatten the others.
    x[7] = 0
    x = x.to(torch.bfloat16)
    actual = use_kernel("quantized_linear", "cuda", "triton_int8")(x, packed).float()
    expected = F.linear(x.float(), dense)
    assert (actual[7] == 0).all()
    error = (actual - expected).norm(dim=1) / expected.norm(dim=1).clamp(min=1e-6)
    assert error.mean() < 0.04
