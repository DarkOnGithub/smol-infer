import pytest
import torch

from smol_infer.kernels import use_kernel
from smol_infer.kernels.attention import IndexGroups, SparsePagedAttentionSpec

BLOCK_SIZE = 4
HEADS, KV_HEADS, DIM = 4, 2, 256
INDEX_HEADS, INDEX_DIM = 4, 32
GROUP = 4
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(("cpu", "sdpa", torch.float32, 1e-5), id="cpu-sdpa"),
        pytest.param(("cpu", "sdpa", torch.float64, 1e-12), id="cpu-sdpa-exact"),
        pytest.param(
            ("cuda", "sdpa", torch.bfloat16, 2e-2), id="cuda-sdpa", marks=requires_cuda
        ),
        pytest.param(
            ("cuda", "flashinfer", torch.bfloat16, 2e-2),
            id="cuda-flashinfer",
            marks=requires_cuda,
        ),
    ],
)
def backend(request):
    return request.param


def create(device, variant, dtype, budget, block_size=BLOCK_SIZE):
    spec = SparsePagedAttentionSpec(
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=DIM,
        block_size=block_size,
        dtype=dtype,
        device=torch.device(device),
        groups=IndexGroups(GROUP, budget),
    )
    return use_kernel("sparse_paged_attention", device, variant)(spec)


def pool(means, scale):
    return means * scale


class Request:
    """One request's inputs, and the result of attending token by token."""

    def __init__(self, length, generator, device, dtype):
        def random(*shape):
            values = torch.randn(length, *shape, generator=generator)
            return values.to(device, dtype)

        self.query, self.gate = random(HEADS, DIM), random(HEADS, DIM)
        self.key, self.value = random(KV_HEADS, DIM), random(KV_HEADS, DIM)
        self.index_query = random(INDEX_HEADS, INDEX_DIM)
        self.index_key, self.scale = random(INDEX_DIM), random(1)

    def visible_tokens(self, position, budget):
        complete = (position + 1) // GROUP
        scores = []
        for group in range(complete):
            tokens = slice(group * GROUP, (group + 1) * GROUP)
            mean = self.index_key[tokens].double().mean(0).to(self.key.dtype)
            pooled = mean * self.scale[tokens.stop - 1]
            products = self.index_query[position].double() @ pooled.double()
            scores.append(products.clamp(min=0).sum().item())
        best = sorted(range(complete), key=lambda group: (-scores[group], group))
        tokens = [
            group * GROUP + offset for group in best[:budget] for offset in range(GROUP)
        ]
        return tokens + list(range(complete * GROUP, position + 1))

    def attend(self, position, budget):
        tokens = self.visible_tokens(position, budget)
        repeats = HEADS // KV_HEADS
        keys = self.key[tokens].double().repeat_interleave(repeats, dim=1)
        values = self.value[tokens].double().repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,thd->ht", self.query[position].double(), keys)
        weights = (scores / DIM**0.5).softmax(dim=-1)
        attended = torch.einsum("ht,thd->hd", weights, values)
        return attended * self.gate[position].double().sigmoid()


class Caches:
    """Fragmented blocks for some requests. Unwritten slots stay NaN."""

    def __init__(self, requests, generator, block_size=BLOCK_SIZE):
        self.requests = requests
        counts = [-(-len(request.key) // block_size) + 1 for request in requests]
        free = torch.randperm(sum(counts) + 3, generator=generator).tolist()
        self.tables = [tuple(free.pop() for _ in range(count)) for count in counts]
        first = requests[0]
        self.block_size = block_size
        self.key, self.value, self.index = (
            tensor.new_full(
                (sum(counts) + 3, block_size, *tensor.shape[1:]), float("nan")
            )
            for tensor in (first.key, first.value, first.index_key)
        )

    def forward(self, attention, spans, active=None):
        """Add the tokens in ``spans`` to the ``active`` requests and attend."""
        active = range(len(self.requests)) if active is None else active
        attention.plan(
            [self.tables[index] for index in active],
            [span.stop for span in spans],
            [len(span) for span in spans],
        )
        for index, span in zip(active, spans):
            request = self.requests[index]
            for cache, new in (
                (self.key, request.key),
                (self.value, request.value),
            ):
                for position in span:
                    block = self.tables[index][position // self.block_size]
                    cache[block, position % self.block_size] = new[position]
        return self.attend(attention, spans, active)

    def pack(self, name, spans, active):
        return torch.cat(
            [
                getattr(self.requests[index], name)[span.start : span.stop]
                for index, span in zip(active, spans)
            ]
        )

    def attend(self, attention, spans, active):
        pack = {
            name: self.pack(name, spans, active)
            for name in ("query", "gate", "index_query", "index_key", "scale")
        }
        attention.write_index(self.index, pack["index_key"], pool, pack["scale"])
        return attention.run(
            pack["query"],
            pack["gate"],
            pack["index_query"],
            self.key,
            self.value,
            self.index,
        )

    def expected(self, spans, budget, active=None):
        active = range(len(self.requests)) if active is None else active
        return torch.stack(
            [
                self.requests[index].attend(position, budget)
                for index, span in zip(active, spans)
                for position in span
            ]
        )


def make(lengths, device, dtype, block_size=BLOCK_SIZE):
    generator = torch.Generator().manual_seed(0)
    requests = [Request(length, generator, device, dtype) for length in lengths]
    return Caches(requests, generator, block_size)


@pytest.mark.parametrize("block_size", [1, 4, 6], ids="blocks-of-{}".format)
@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([[37]], id="prompt"),
        pytest.param([[3, 2, 1, 1, 6, 4, 1, 1, 1, 1, 1, 9]], id="chunks"),
        pytest.param(
            [[17, 1, 1, 1, 1, 1], [2, 1, 1, 1, 1, 1], [40, 1, 1, 1, 1, 1]],
            id="decode",
        ),
        pytest.param([[5, 33, 1], [1, 2, 38], [12, 1, 1]], id="mixed"),
    ],
)
@torch.inference_mode()
def test_queries_see_the_best_groups_of_their_own_request(backend, chunks, block_size):
    device, variant, dtype, tolerance = backend
    budget = 3
    attention = create(device, variant, dtype, budget, block_size)
    caches = make([sum(sizes) for sizes in chunks], device, dtype, block_size)
    done = [0] * len(chunks)
    for step in range(len(chunks[0])):
        spans = [range(n, n + sizes[step]) for n, sizes in zip(done, chunks)]
        actual = caches.forward(attention, spans)
        torch.testing.assert_close(
            actual.double(),
            caches.expected(spans, budget),
            atol=tolerance,
            rtol=tolerance,
        )
        done = [span.stop for span in spans]


@torch.inference_mode()
def test_histories_within_the_budget_are_seen_in_full(backend):
    device, variant, dtype, tolerance = backend
    lengths = [27, 6, 13]
    caches = make(lengths, device, dtype)
    spans = [range(length) for length in lengths]
    # Six groups and an unfinished one.
    actual = caches.forward(create(device, variant, dtype, budget=6), spans)
    torch.testing.assert_close(
        actual.double(),
        caches.expected(spans, budget=1000),
        atol=tolerance,
        rtol=tolerance,
    )


@torch.inference_mode()
def test_equal_scores_select_the_earliest_groups(backend):
    device, variant, dtype, tolerance = backend
    budget = 3
    attention = create(device, variant, dtype, budget)
    # The other request only changes how far histories are padded.
    caches = make([39, 90], device, dtype)
    # No query matches any group, so all scores are zero.
    caches.requests[0].index_query.zero_()
    spans = [range(39), range(90)]
    actual = caches.forward(attention, spans)
    assert caches.requests[0].visible_tokens(38, budget) == [*range(12), 36, 37, 38]
    torch.testing.assert_close(
        actual.double(),
        caches.expected(spans, budget),
        atol=tolerance,
        rtol=tolerance,
    )


@requires_cuda
@pytest.mark.parametrize("variant", ["sdpa", "flashinfer"])
# One history limit is within the budget and one is not.
@pytest.mark.parametrize("budget", [3, 16], ids=["sparse", "dense"])
@pytest.mark.parametrize("query_len", [1, 3])
@torch.inference_mode()
def test_recorded_decode_follows_later_plans(variant, budget, query_len):
    base = create("cuda", variant, torch.bfloat16, budget)
    recorded = base.fixed_decode(batch_size=2, query_len=query_len, max_blocks=16)
    caches = make([64, 64], "cuda", torch.bfloat16)
    prompts = [21, 30]
    caches.forward(base, [range(length) for length in prompts])

    spans = [range(length, length + query_len) for length in prompts]
    caches.forward(recorded, spans)
    names = ("query", "gate", "index_query", "index_key", "scale")
    buffers = {name: caches.pack(name, spans, range(2)) for name in names}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        recorded.write_index(caches.index, buffers["index_key"], pool, buffers["scale"])
        output = recorded.run(
            buffers["query"],
            buffers["gate"],
            buffers["index_query"],
            caches.key,
            caches.value,
            caches.index,
        )

    # Each step completes groups for other requests than the last, or for none.
    for _ in range(5):
        spans = [range(span.stop, span.stop + query_len) for span in spans]
        # Stores the keys and values, and gives the graph its plan.
        caches.forward(recorded, spans)
        for name in names:
            buffers[name].copy_(caches.pack(name, spans, range(2)))
        output.zero_()
        graph.replay()
        torch.testing.assert_close(
            output.double(), caches.expected(spans, budget), atol=2e-2, rtol=2e-2
        )
