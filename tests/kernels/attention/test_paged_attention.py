import pytest
import torch
from torch.nn import functional as F

from smol_infer.kernels import PagedAttentionSpec, use_kernel

BLOCK_SIZE = 4
DIM = 64
HEADS = 4
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(("cpu", "sdpa", torch.float32), id="cpu-sdpa"),
        pytest.param(
            ("cuda", "sdpa", torch.float16), id="cuda-sdpa", marks=requires_cuda
        ),
        pytest.param(
            ("cuda", "flashinfer", torch.float16),
            id="cuda-flashinfer",
            marks=requires_cuda,
        ),
    ],
)
def backend(request):
    return request.param


@pytest.fixture(scope="module", params=[4, 2], ids=["mha", "gqa"])
def executor(request, backend):
    device, variant, dtype = backend
    spec = PagedAttentionSpec(
        num_heads=HEADS,
        num_kv_heads=request.param,
        head_dim=DIM,
        block_size=BLOCK_SIZE,
        dtype=dtype,
        device=torch.device(device),
    )
    return spec, use_kernel("paged_attention", device, variant)(spec)


@requires_cuda
@pytest.mark.parametrize("variant", ["sdpa", "flashinfer"])
@pytest.mark.parametrize("query_len", [1, 3])
@torch.inference_mode()
def test_recorded_decode_follows_later_plans(variant, query_len):
    device = torch.device("cuda")
    spec = PagedAttentionSpec(HEADS, 2, DIM, BLOCK_SIZE, torch.float16, device)
    base = use_kernel("paged_attention", "cuda", variant)(spec)
    recorded = base.fixed_decode(batch_size=2, query_len=query_len, max_blocks=8)
    query_lens = [query_len] * 2
    generator = torch.Generator(device).manual_seed(0)
    query, key_cache, value_cache = (
        torch.randn(shape, generator=generator, device=device, dtype=spec.dtype)
        for shape in ((2 * query_len, HEADS, DIM), *[(20, BLOCK_SIZE, 2, DIM)] * 2)
    )
    recorded.plan([(3, 1), (7,)], [6, 3], query_lens)
    recorded.run(query, key_cache, value_cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = recorded.run(query, key_cache, value_cache)

    # Longer, shorter, and reordered histories, up to the block limit.
    for tables, lengths in [
        ([(5,), (0, 2, 4, 6)], [3, 15]),
        ([tuple(range(8, 16)), (19, 3)], [32, 5]),
    ]:
        recorded.plan(tables, lengths, query_lens)
        graph.replay()
        base.plan(tables, lengths, query_lens)
        expected = base.run(query, key_cache, value_cache)
        torch.testing.assert_close(output, expected, atol=5e-3, rtol=5e-3)


@requires_cuda
@pytest.mark.parametrize("query_len", [1, 3])
@pytest.mark.parametrize("fixed", [False, True], ids=["launched", "fixed"])
@torch.inference_mode()
def test_plans_can_be_queued_while_the_device_is_busy(query_len, fixed):
    """Consecutive drafts plan one executor again before its last plan was copied."""
    device = torch.device("cuda")
    spec = PagedAttentionSpec(HEADS, 2, DIM, BLOCK_SIZE, torch.float16, device)
    attention = use_kernel("paged_attention", "cuda", "flashinfer")(spec)
    if fixed:
        attention = attention.fixed_decode(1, query_len, max_blocks=200)
    generator = torch.Generator(device).manual_seed(0)
    query, key_cache, value_cache = (
        torch.randn(shape, generator=generator, device=device, dtype=spec.dtype)
        for shape in ((query_len, HEADS, DIM), *[(200, BLOCK_SIZE, 2, DIM)] * 2)
    )
    lengths = [20, 800, 300, 5, 640]

    def attend(length):
        attention.plan([tuple(range(200))], [length], [query_len])
        return attention.run(query, key_cache, value_cache).clone()

    expected = []
    for length in lengths:
        expected.append(attend(length))
        torch.cuda.synchronize()
    work = torch.randn(4096, 4096, device=device)
    queued = []
    for length in lengths:
        work @ work
        queued.append(attend(length))
    for ours, theirs in zip(queued, expected):
        torch.testing.assert_close(ours, theirs)


@pytest.mark.parametrize("fixed", [False, True], ids=["launched", "fixed"])
@torch.inference_mode()
def test_window_hides_older_tokens(backend, fixed):
    device, variant, dtype = backend
    window = 6
    spec = PagedAttentionSpec(
        HEADS, 2, DIM, BLOCK_SIZE, dtype, torch.device(device), window=window
    )
    attention = use_kernel("paged_attention", device, variant)(spec)
    query_lens, seq_lens = ([3, 3], [30, 4]) if fixed else ([1, 5, 20], [30, 5, 20])
    if fixed:
        attention = attention.fixed_decode(2, 3, max_blocks=8)
    generator = torch.Generator().manual_seed(0)
    queries = torch.randn(sum(query_lens), HEADS, DIM, generator=generator)
    key_cache, value_cache = (
        torch.randn(24, BLOCK_SIZE, 2, DIM, generator=generator) for _ in range(2)
    )
    tables = [tuple(range(8 * i, 8 * i + 8)) for i in range(len(seq_lens))]
    attention.plan(tables, seq_lens, query_lens)
    actual = attention.run(
        *(x.to(device, dtype) for x in (queries, key_cache, value_cache))
    )

    expected = []
    for query, table, seq_len in zip(queries.split(query_lens), tables, seq_lens):
        keys, values = (
            cache[list(table)].flatten(0, 1)[:seq_len]
            for cache in (key_cache, value_cache)
        )
        positions = torch.arange(seq_len)
        distance = positions[-len(query) :, None] - positions
        attended = F.scaled_dot_product_attention(
            *(x.transpose(0, 1)[None] for x in (query, keys, values)),
            attn_mask=(distance >= 0) & (distance < window),
            enable_gqa=True,
        )
        expected.append(attended[0].transpose(0, 1))
    tolerance = 1e-5 if dtype == torch.float32 else 5e-3
    torch.testing.assert_close(
        actual.float().cpu(), torch.cat(expected), atol=tolerance, rtol=tolerance
    )


# The executor is shared, so these also cover replanning between batch kinds.
@pytest.mark.parametrize(
    ("query_lens", "seq_lens"),
    [
        pytest.param([1], [1], id="first-token"),
        pytest.param([1, 1, 1], [3, 17, 8], id="decode"),
        pytest.param([70], [70], id="prefill"),
        pytest.param([1, 40, 5, 1], [30, 57, 5, 1], id="mixed"),
        pytest.param([1, 1], [600, 2], id="long-decode"),
    ],
)
@torch.inference_mode()
def test_matches_contiguous_causal_attention(executor, query_lens, seq_lens):
    spec, attention = executor
    generator = torch.Generator().manual_seed(0)
    block_counts = [(length + BLOCK_SIZE - 1) // BLOCK_SIZE for length in seq_lens]
    free_blocks = torch.randperm(
        sum(block_counts) + len(seq_lens), generator=generator
    ).tolist()
    # Unwritten slots stay NaN: reading one would poison the output.
    cache_shape = (len(free_blocks), BLOCK_SIZE, spec.num_kv_heads, DIM)
    layers = [
        (torch.full(cache_shape, float("nan")), torch.full(cache_shape, float("nan")))
        for _ in range(2)
    ]
    # Each table carries one reserved block that is not written yet.
    block_tables = [
        tuple(free_blocks.pop() for _ in range(count + 1)) for count in block_counts
    ]

    attention.plan(block_tables, seq_lens, query_lens)
    for key_cache, value_cache in layers:
        queries, expected = [], []
        for blocks, query_len, seq_len in zip(block_tables, query_lens, seq_lens):
            query = torch.randn(seq_len, HEADS, DIM, generator=generator)
            key = torch.randn(seq_len, spec.num_kv_heads, DIM, generator=generator)
            value = torch.randn(seq_len, spec.num_kv_heads, DIM, generator=generator)
            positions = torch.arange(seq_len)
            slots = torch.tensor(blocks)[positions // BLOCK_SIZE]
            key_cache[slots, positions % BLOCK_SIZE] = key
            value_cache[slots, positions % BLOCK_SIZE] = value
            full = F.scaled_dot_product_attention(
                *(x.transpose(0, 1)[None] for x in (query, key, value)),
                is_causal=True,
                enable_gqa=spec.num_heads != spec.num_kv_heads,
            )[0].transpose(0, 1)
            queries.append(query[-query_len:])
            expected.append(full[-query_len:])

        actual = attention.run(
            *(
                x.to(spec.device, spec.dtype)
                for x in (torch.cat(queries), key_cache, value_cache)
            )
        )

        tolerance = 1e-5 if spec.dtype == torch.float32 else 5e-3
        torch.testing.assert_close(
            actual.float().cpu(), torch.cat(expected), atol=tolerance, rtol=tolerance
        )
