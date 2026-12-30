import pytest
import torch
from torch.nn import functional as F

from smol_infer.kernels import gated_delta_rule, use_kernel

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]


def reference(q, k, v, log_decay, beta, state):
    """The recurrence as defined, one token at a time."""
    q, k = (x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt() for x in (q, k))
    q = q * q.shape[-1] ** -0.5
    outputs = []
    for t in range(q.shape[1]):
        state = state * log_decay[:, t].exp()[..., None, None]
        error = v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        delta = beta[:, t, :, None] * error
        state = state + torch.einsum("bhk,bhv->bhkv", k[:, t], delta)
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    return torch.stack(outputs, dim=1), state


# Lengths around the chunk size cover padding and carrying states over. Strong
# decay makes the inverse decay across a chunk overflow float32.
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_scale", [0.05, 10.0], ids=["weak", "strong"])
@pytest.mark.parametrize("length", [1, 2, 63, 64, 65, 200])
@torch.inference_mode()
def test_matches_token_by_token_recurrence(length, decay_scale, device):
    generator = torch.Generator().manual_seed(length)

    def randn(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    batch, heads, key_dim, value_dim = 2, 3, 8, 5
    inputs = (
        randn(batch, length, heads, key_dim),
        randn(batch, length, heads, key_dim),
        randn(batch, length, heads, value_dim),
        -decay_scale * F.softplus(randn(batch, length, heads)),
        randn(batch, length, heads).sigmoid(),
        randn(batch, heads, key_dim, value_dim),
    )
    expected = reference(*inputs)
    actual = gated_delta_rule(
        *(x.to(device, torch.float32) for x in inputs), output_final_state=True
    )
    for ours, theirs in zip(actual, expected):
        torch.testing.assert_close(ours.cpu(), theirs.float(), atol=1e-5, rtol=1e-5)


# Every size here shares one compilation, which takes up to a minute if uncached.
@requires_cuda
@pytest.mark.parametrize("has_state", [False, True], ids=["new", "continued"])
@pytest.mark.parametrize("length", [1, 2, 63, 64, 65, 200])
@torch.inference_mode()
def test_fla_matches_the_reference_variant(length, has_state):
    generator = torch.Generator("cuda").manual_seed(length)

    def randn(*shape, dtype=torch.float32):
        return torch.randn(shape, generator=generator, device="cuda", dtype=dtype)

    # Fewer key heads than value heads, and unequal sizes to catch a transposed state.
    q, k = (randn(2, length, 2, 8, dtype=torch.float16) for _ in range(2))
    v = randn(2, length, 4, 6, dtype=torch.float16)
    log_decay = -0.05 * F.softplus(randn(2, length, 4))
    beta = randn(2, length, 4).sigmoid()
    state = randn(2, 4, 8, 6) if has_state else None
    original = None if state is None else state.clone()
    actual, expected = (
        use_kernel("gated_delta_rule", "cuda", variant)(
            q, k, v, log_decay, beta, state, output_final_state=True
        )
        for variant in ("fla", "torch")
    )
    for ours, theirs in zip(actual, expected):
        torch.testing.assert_close(ours, theirs, atol=5e-3, rtol=5e-3)
    if state is not None:
        # The caller's committed state must survive an abandoned forward.
        assert torch.equal(state, original)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_triton_decode_matches_the_reference_variant(dtype):
    generator = torch.Generator("cuda").manual_seed(0)

    def randn(*shape, dtype=dtype):
        return torch.randn(shape, generator=generator, device="cuda", dtype=dtype)

    # Views into one tensor, as the model passes them. The value size spans two
    # blocks and fills neither kernel tile exactly.
    q, k, v = randn(3, 5, 2 * 2 * 6 + 4 * 40).split((12, 12, 160), dim=-1)
    q, k, v = q.unflatten(2, (2, 6)), k.unflatten(2, (2, 6)), v.unflatten(2, (4, 40))
    a, b = randn(3, 5, 4), randn(3, 5, 4)
    a[0, 0, 0] = 200.0  # exp(a) overflows float32
    states = randn(8, 4, 6, 40, dtype=torch.float32)
    # Rows to read, rows to write (the last in place), and tokens to keep.
    slots = torch.tensor([[6, 1, 2], [0, 7, 2], [5, 1, 3]], device="cuda")
    A_log, dt_bias = randn(4), randn(4)
    results = []
    for variant in ("triton", "torch"):
        cache = states.clone()
        kernel = use_kernel("gated_delta_decode", "cuda", variant)
        # Free NaNs into the allocator, for uninitialized outputs to pick up.
        poison = [torch.full(v.shape, torch.nan).to(v) for _ in range(8)]
        del poison
        output = kernel(cache, *slots, q, k, v, a, b, A_log, dt_bias)
        # Everything but the write slots stays as it was.
        kept = [1, 3, 4, 5, 6]
        assert torch.equal(cache[kept], states[kept])
        for row, length in enumerate([5, 1, 3]):
            assert output[row, length:].isfinite().all()
            output[row, length:] = 0  # Their values mean nothing.
        results.append((output, cache))
    for ours, theirs in zip(*results):
        rounding = 2 * torch.finfo(ours.dtype).eps
        torch.testing.assert_close(ours, theirs, atol=max(rounding, 1e-5), rtol=1e-5)


@torch.inference_mode()
def test_key_heads_serve_consecutive_value_heads():
    generator = torch.Generator().manual_seed(0)
    q, k = (torch.randn(2, 7, 2, 8, generator=generator) for _ in range(2))
    v = torch.randn(2, 7, 4, 5, generator=generator)
    log_decay = -torch.rand(2, 7, 4, generator=generator)
    beta = torch.rand(2, 7, 4, generator=generator)
    order = [0, 0, 1, 1]
    torch.testing.assert_close(
        gated_delta_rule(q, k, v, log_decay, beta),
        gated_delta_rule(q[:, :, order], k[:, :, order], v, log_decay, beta),
    )
