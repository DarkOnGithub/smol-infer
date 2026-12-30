from math import ceil

import pytest
import torch

from smol_infer.kernels import use_kernel
from smol_infer.kernels.sampling import DRAW_BITS, TOP_P_BITS

ROWS = 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("top_p", [None, 1e-9, 0.5, 0.9, 0.999, 1.0])
# Within one chunk, exactly one, and several with a partial last one.
@pytest.mark.parametrize("vocab", [32, 4096, 50001])
def test_triton_draws_the_same_tokens_as_the_reference(vocab, top_p):
    generator = torch.Generator("cuda").manual_seed(7)
    # From uniform to peaked. Rounding to bfloat16 makes many tokens tie.
    scales = torch.tensor([0, 0.01, 1, 4, 12, 40], device="cuda")
    logits = torch.randn(ROWS, vocab, generator=generator, device="cuda")
    logits *= scales[torch.arange(ROWS, device="cuda") % len(scales), None]
    probs = logits.bfloat16().float().softmax(dim=-1)
    # Drafts pass strided rows.
    draw = torch.randint(
        2**DRAW_BITS, (2 * ROWS, 1), generator=generator, device="cuda"
    )[::2]
    limits = None
    if top_p is not None:
        fractions = [[ceil(top_p * 2**TOP_P_BITS)], [1]] * ROWS
        limits = torch.tensor(fractions, device="cuda")[::2]
    reference, triton = (
        use_kernel("draw_tokens", "cuda", variant)(probs, draw, limits)
        for variant in ("torch", "triton")
    )
    assert triton.tolist() == reference.tolist()
