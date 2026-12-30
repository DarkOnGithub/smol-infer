import pytest
import torch

from smol_infer.config.sampling_params import SamplingParams
from smol_infer.engine.generation.request import (
    RequestState,
    RequestStats,
    RequestStatus,
)
from smol_infer.engine.generation.sampling import sample_tokens, upload_sampling_inputs

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


def make_state(*, position=0, temperature=1.0, top_p=1.0, seed=0):
    return RequestState(
        request_id="request",
        prompt_token_ids=(1,),
        max_new_tokens=100_000,
        stop_token_ids=frozenset(),
        status=RequestStatus.ACTIVE,
        stats=RequestStats(arrived_at=0.0),
        output_token_ids=[0] * position,
        sampling=SamplingParams(temperature=temperature, top_p=top_p, seed=seed),
    )


def sample(logits, states):
    inputs = upload_sampling_inputs(states, logits.device)
    return sample_tokens(logits, inputs).tolist()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_row_result_is_independent_of_other_rows(device, dtype):
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(48, 5000, generator=generator).to(device, dtype) * 3
    states = [
        make_state(
            position=row,
            temperature=(0.0, 0.7, 1.0, 1.5)[row % 4],
            top_p=(1.0, 0.9, 0.3)[row % 3],
            seed=row // 5,
        )
        for row in range(48)
    ]
    batched = sample(logits, states)
    alone = [sample(logits[row : row + 1], [states[row]])[0] for row in range(48)]
    assert batched == alone
    assert batched[::4] == logits[::4].argmax(dim=-1).tolist()
    assert batched != logits.argmax(dim=-1).tolist()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("temperature", "top_p", "expected"),
    [
        (1.0, 1.0, [0.1, 0.4, 0.2, 0.3]),
        (0.5, 1.0, [1 / 30, 16 / 30, 4 / 30, 9 / 30]),
        # 0.4 + 0.3 crosses 0.6, so the other two tokens are excluded.
        (1.0, 0.6, [0.0, 4 / 7, 0.0, 3 / 7]),
        (1.0, 1e-9, [0.0, 1.0, 0.0, 0.0]),
        (1e-38, 1.0, [0.0, 1.0, 0.0, 0.0]),
    ],
)
def test_sampled_frequencies_match_distribution(device, temperature, top_p, expected):
    count = 4000
    logits = torch.tensor([0.1, 0.4, 0.2, 0.3], device=device).log()
    states = [
        make_state(position=position, temperature=temperature, top_p=top_p, seed=11)
        for position in range(count)
    ]
    tokens = torch.tensor(sample(logits.expand(count, -1), states))
    frequencies = tokens.bincount(minlength=4) / count
    expected = torch.tensor(expected)
    # Four standard deviations is at most 0.032.
    torch.testing.assert_close(frequencies, expected, atol=0.032, rtol=0)
    assert (frequencies[expected == 0] == 0).all()
