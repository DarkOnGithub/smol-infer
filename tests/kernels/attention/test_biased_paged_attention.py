import pytest
import torch

from smol_infer.kernels import PagedAttentionSpec, use_kernel

BLOCK_SIZE = 4
DIM = 64  # FlashInfer needs a multiple of this.
EXTENT = 7
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
VARIANTS = [
    pytest.param(("cpu", "torch", torch.float32), id="cpu-torch"),
    pytest.param(
        ("cuda", "flashinfer", torch.bfloat16),
        id="cuda-flashinfer",
        marks=requires_cuda,
    ),
]
# Query and total lengths of packed requests.
PACKS = {
    "first-token": ([1], [1]),
    "decode": ([1, 1, 1], [3, 41, 8]),
    "drafts": ([5, 5], [6, 90]),
    "prompt": ([70], [70]),
    "mixed": ([1, 30, 9, 1], [60, 30, 45, 1]),
    # Long enough for FlashInfer to split a history between programs.
    "long": ([1, 1], [6000, 9]),
}


def make_inputs(spec, query_lens, seq_lens, num_blocks):
    """Return shuffled block tables and run's arguments. Unwritten slots are NaN."""
    generator = torch.Generator().manual_seed(len(query_lens))
    order = torch.randperm(num_blocks, generator=generator).tolist()
    tables = []
    for length in seq_lens:
        count = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
        tables.append(tuple(order.pop() for _ in range(count)))

    def normal(*shape):
        return torch.randn(shape, generator=generator)

    shape = (num_blocks, BLOCK_SIZE, spec.num_kv_heads, DIM)
    key_cache, value_cache = (torch.full(shape, torch.nan) for _ in range(2))
    for table, length in zip(tables, seq_lens):
        for index in range(length):
            slot = table[index // BLOCK_SIZE], index % BLOCK_SIZE
            key_cache[slot] = normal(spec.num_kv_heads, DIM)
            value_cache[slot] = normal(spec.num_kv_heads, DIM)
    tokens, heads = sum(query_lens), spec.num_heads
    arguments = (
        normal(tokens, heads, DIM),
        key_cache,
        value_cache,
        2 * normal(tokens, heads, EXTENT),
        # Near the logarithm of long histories, so that it always matters.
        normal(tokens, heads) + 3,
    )
    arguments = [x.to(spec.device, spec.dtype) for x in arguments]
    return tables, arguments


def attend_token_by_token(spec, tables, query_lens, seq_lens, arguments):
    """Compute every query by itself, from the definition."""
    query, keys, values, bias, sink = (x.cpu().double() for x in arguments)
    groups = spec.num_heads // spec.num_kv_heads
    output = torch.empty_like(query)
    row = 0
    for table, query_len, seq_len in zip(tables, query_lens, seq_lens):
        for position in range(seq_len - query_len, seq_len):
            first = max(0, position + 1 - (spec.window or seq_len))
            past = torch.arange(first, position + 1)
            slots = torch.tensor(table)[past // BLOCK_SIZE], past % BLOCK_SIZE
            for head in range(spec.num_heads):
                key, value = (x[slots][:, head // groups] for x in (keys, values))
                logits = key @ query[row, head] * DIM**-0.5
                near = position - past < EXTENT
                logits[near] += bias[row, head, (position - past)[near]]
                logits = torch.cat((logits, sink[row, head, None]))
                output[row, head] = logits.softmax(0)[:-1] @ value
            row += 1
    return output


@pytest.mark.parametrize("window", [None, 20], ids=["full", "sliding"])
@pytest.mark.parametrize("pack", PACKS)
@pytest.mark.parametrize("backend", VARIANTS)
@torch.inference_mode()
def test_matches_definition(backend, pack, window):
    device, variant, dtype = backend
    query_lens, seq_lens = PACKS[pack]
    spec = PagedAttentionSpec(
        6, 2, DIM, BLOCK_SIZE, dtype, torch.device(device), window=window
    )
    blocks = sum(seq_lens) // BLOCK_SIZE + len(seq_lens) + 3
    tables, arguments = make_inputs(spec, query_lens, seq_lens, blocks)
    expected = attend_token_by_token(spec, tables, query_lens, seq_lens, arguments)
    executor = use_kernel("biased_paged_attention", device, variant)(spec)
    executor.plan(tables, seq_lens, query_lens)
    actual = executor.run(*arguments)
    assert actual.dtype == dtype
    tolerance = 1e-5 if dtype == torch.float32 else 1.5e-2
    torch.testing.assert_close(
        actual.cpu().double(), expected, atol=tolerance, rtol=tolerance
    )


@requires_cuda
@pytest.mark.parametrize("query_len", [1, 3])
@pytest.mark.parametrize(
    ("variant", "dtype"), [("torch", torch.float32), ("flashinfer", torch.bfloat16)]
)
@torch.inference_mode()
def test_recorded_decode_follows_later_plans(variant, dtype, query_len):
    device = torch.device("cuda")
    spec = PagedAttentionSpec(6, 2, DIM, BLOCK_SIZE, dtype, device, window=20)
    base = use_kernel("biased_paged_attention", "cuda", variant)(spec)
    recorded = base.fixed_decode(batch_size=2, query_len=query_len, max_blocks=16)
    query_lens = [query_len] * 2
    tables, arguments = make_inputs(spec, query_lens, [64, 60], 40)
    recorded.plan([table[:2] for table in tables], [6, 3], query_lens)
    recorded.run(*arguments)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = recorded.run(*arguments)
    for lengths in ([3, 57], [64, 5]):
        recorded.plan(tables, lengths, query_lens)
        graph.replay()
        expected = attend_token_by_token(spec, tables, query_lens, lengths, arguments)
        tolerance = 1e-5 if dtype == torch.float32 else 1.5e-2
        torch.testing.assert_close(
            output.cpu().double(), expected, atol=tolerance, rtol=tolerance
        )
