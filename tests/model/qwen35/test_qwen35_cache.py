import pytest
import torch
from transformers import PretrainedConfig

from smol_infer.components.mixins.attention_mixin import AttentionMixin
from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.engine_config import EngineConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.metadata import (
    FullCacheGroupMetadata,
    RecurrentCacheGroupMetadata,
)
from smol_infer.kernels.attention.gated_delta_rule import gated_delta_rule
from smol_infer.model import ForwardContext, Qwen3_5
from smol_infer.telemetry import kernel_records
from tests.forward import single_forward


@pytest.fixture(scope="module", autouse=True)
def single_threaded_reference():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_model(layer_types, device="cpu"):
    config = PretrainedConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        partial_rotary_factor=0.5,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=3,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(23)
        model = Qwen3_5(config=EngineConfig(config), prefix="").to(device).eval()
    return model


def make_manager(model, blocks=16, block_size=2):
    return CacheManager(
        model.cache_layers(),
        CacheConfig(num_blocks=blocks, block_size=block_size),
        device=model.model.language_model.embed_tokens.weight.device,
    )


def cached_step(model, manager, requests, chunks, *, advance=True):
    metadata = tuple(
        manager.reserve(request, chunk.numel())
        for request, chunk in zip(requests, chunks)
    )
    positions = [
        torch.arange(item.previous_seq_len, item.total_seq_len, device=chunk.device)
        for item, chunk in zip(metadata, chunks)
    ]
    tokens = torch.cat(chunks)
    positions = torch.cat(positions)
    cache_context = manager.create_cache_context(metadata)
    hidden = model(
        tokens, positions, forward_context=ForwardContext(cache=cache_context)
    )
    if advance:
        for request, item in zip(requests, metadata):
            request.advance(item.num_new_tokens)
    return model.compute_logits(hidden)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "layer_types",
    [
        ["full_attention"],
        ["linear_attention"],
        ["linear_attention", "full_attention", "linear_attention"],
    ],
)
@pytest.mark.parametrize("chunk_sizes", [(7, 1, 1), (1, 2, 3, 1, 2)])
@torch.inference_mode()
def test_chunked_prefill_and_decode_match_full_sequence(
    layer_types, chunk_sizes, device
):
    model = make_model(layer_types, device)
    manager = make_manager(model)
    request = manager.create_request_cache()
    tokens = torch.tensor([2, 5, 1, 9, 6, 3, 8, 4, 7], device=device)
    expected = model.compute_logits(
        single_forward(model, tokens, torch.arange(9, device=device))
    )
    actual = []
    offset = 0
    for size in chunk_sizes:
        actual.append(
            cached_step(model, manager, [request], [tokens[offset : offset + size]])
        )
        offset += size
    torch.testing.assert_close(torch.cat(actual), expected, atol=3e-5, rtol=3e-5)
    manager.release(request)


@torch.inference_mode()
def test_packed_variable_lengths_fragmentation_and_released_state_reuse():
    model = make_model(["linear_attention", "full_attention"])
    manager = make_manager(model, blocks=6)
    first, hole, last = [manager.create_request_cache() for _ in range(3)]
    first_tokens = torch.tensor([1, 2, 3, 4, 5, 6, 7])
    last_tokens = torch.tensor([8, 9, 10, 11])
    first_output = cached_step(model, manager, [first], [first_tokens[:2]])
    cached_step(model, manager, [hole], [torch.tensor([20, 21])])
    last_output = cached_step(model, manager, [last], [last_tokens[:1]])
    manager.release(hole)
    continued = cached_step(
        model, manager, [first, last], [first_tokens[2:], last_tokens[1:]]
    )
    first_expected = model.compute_logits(
        single_forward(model, first_tokens, torch.arange(7))
    )
    last_expected = model.compute_logits(
        single_forward(model, last_tokens, torch.arange(4))
    )
    torch.testing.assert_close(
        torch.cat((first_output, continued[:5])), first_expected, atol=3e-5, rtol=3e-5
    )
    torch.testing.assert_close(
        torch.cat((last_output, continued[5:])), last_expected, atol=3e-5, rtol=3e-5
    )
    manager.release(first)
    manager.release(last)
    reused = manager.create_request_cache()
    actual = cached_step(model, manager, [reused], [first_tokens])
    torch.testing.assert_close(actual, first_expected, atol=3e-5, rtol=3e-5)
    manager.release(reused)


@torch.inference_mode()
def test_uncommitted_forward_can_retry_with_a_different_chunk():
    model = make_model(["linear_attention", "full_attention"])
    manager = make_manager(model)
    request = manager.create_request_cache()
    tokens = torch.tensor([1, 5, 7, 2, 8, 3])
    prefix = cached_step(model, manager, [request], [tokens[:2]])
    cached_step(model, manager, [request], [torch.tensor([20, 21, 22])], advance=False)
    actual = cached_step(model, manager, [request], [tokens[2:4]])
    final = cached_step(model, manager, [request], [tokens[4:]])
    expected = model.compute_logits(single_forward(model, tokens, torch.arange(6)))
    torch.testing.assert_close(
        torch.cat((prefix, actual, final)), expected, atol=3e-5, rtol=3e-5
    )
    manager.release(request)


@pytest.mark.parametrize("prefix_length", [0, 2])
@torch.inference_mode()
def test_partial_model_failure_does_not_commit_recurrent_state(prefix_length):
    model = make_model(["linear_attention", "full_attention"])
    manager = make_manager(model)
    request = manager.create_request_cache()
    tokens = torch.tensor([1, 2, 3, 4, 5])
    if prefix_length:
        cached_step(model, manager, [request], [tokens[:prefix_length]])

    def fail_after_recurrent_update(module, args):
        raise RuntimeError("interrupted forward")

    hook = model.model.language_model.layers[1].register_forward_pre_hook(
        fail_after_recurrent_update
    )
    try:
        with pytest.raises(RuntimeError, match="interrupted forward"):
            cached_step(
                model, manager, [request], [tokens[prefix_length:]], advance=False
            )
    finally:
        hook.remove()
    assert request.cached_seq_len == prefix_length
    actual = cached_step(model, manager, [request], [tokens[prefix_length:]])
    expected = model.compute_logits(single_forward(model, tokens, torch.arange(5)))
    torch.testing.assert_close(actual, expected[prefix_length:], atol=3e-5, rtol=3e-5)
    manager.release(request)


@torch.inference_mode()
def test_delta_rule_continuation_and_empty_chunk_preserve_initial_state():
    with torch.random.fork_rng():
        torch.manual_seed(7)
        q, k = torch.randn(2, 5, 2, 3), torch.randn(2, 5, 2, 3)
        v = torch.randn(2, 5, 2, 4)
        decay = -torch.rand(2, 5, 2)
        beta = torch.rand(2, 5, 2)
        initial = torch.randn(2, 2, 3, 4)
    original = initial.clone()
    expected, expected_state = gated_delta_rule(
        q, k, v, decay, beta, initial_state=initial, output_final_state=True
    )
    first, state = gated_delta_rule(
        q[:, :2],
        k[:, :2],
        v[:, :2],
        decay[:, :2],
        beta[:, :2],
        initial_state=initial,
        output_final_state=True,
    )
    second, state = gated_delta_rule(
        q[:, 2:],
        k[:, 2:],
        v[:, 2:],
        decay[:, 2:],
        beta[:, 2:],
        initial_state=state,
        output_final_state=True,
    )
    torch.testing.assert_close(torch.cat((first, second), dim=1), expected)
    torch.testing.assert_close(state, expected_state)
    torch.testing.assert_close(initial, original)
    empty, empty_state = gated_delta_rule(
        q[:, :0],
        k[:, :0],
        v[:, :0],
        decay[:, :0],
        beta[:, :0],
        initial_state=state,
        output_final_state=True,
    )
    assert empty.shape == (2, 0, 2, 4)
    torch.testing.assert_close(empty_state, state)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "layer_types",
    [
        ["full_attention"],
        ["linear_attention"],
        ["linear_attention", "full_attention", "linear_attention"],
    ],
)
@torch.inference_mode()
def test_cross_request_q1_decode_matches_reference_across_cache_types(
    layer_types, device
):
    prefixes = [
        torch.tensor([1, 2], device=device),
        torch.tensor([3, 4, 5], device=device),
        torch.empty((0,), dtype=torch.long, device=device),
    ]
    decode_tokens = torch.tensor([7, 8, 9], device=device)
    decode_positions = torch.tensor([11, 29, 47], device=device)
    order = (2, 0, 1)

    model = make_model(layer_types, device)
    manager = make_manager(model, blocks=16, block_size=2)
    requests = [manager.create_request_cache() for _ in prefixes]
    cached_step(model, manager, [requests[0]], [prefixes[0]])
    cached_step(
        model,
        manager,
        [requests[1]],
        [prefixes[1][:2]],
    )
    cached_step(
        model,
        manager,
        [requests[1]],
        [prefixes[1][2:]],
    )

    ordered_requests = [requests[index] for index in order]
    metadata = tuple(manager.reserve(request, 1) for request in ordered_requests)
    if any(
        isinstance(group, FullCacheGroupMetadata)
        for item in metadata
        for group in item.group_metadata
    ):
        item = metadata[order.index(0)]
        for layer in model.modules():
            if not isinstance(layer, AttentionMixin):
                continue
            group_index = manager.get_group_index(layer)
            group = item.group_metadata[group_index]
            if not isinstance(group, FullCacheGroupMetadata):
                continue
            physical_block = group.block_table[1]
            for name in ("key", "value"):
                manager.get_cache_tensors(layer)[name][physical_block, 1].fill_(
                    float("nan")
                )

    ordered_tokens = decode_tokens[list(order)]
    ordered_positions = decode_positions[list(order)]
    hidden = model(
        ordered_tokens,
        ordered_positions,
        forward_context=ForwardContext(cache=manager.create_cache_context(metadata)),
    )
    actual = model.compute_logits(hidden)

    expected = []
    for request_index in order:
        tokens = torch.cat(
            (
                prefixes[request_index],
                decode_tokens[request_index : request_index + 1],
            )
        )
        positions = torch.cat(
            (
                torch.arange(prefixes[request_index].numel(), device=device),
                decode_positions[request_index : request_index + 1],
            )
        )
        full_hidden = single_forward(model, tokens, positions)
        expected.append(model.compute_logits(full_hidden)[-1])
    expected_logits = torch.stack(expected)
    torch.testing.assert_close(actual, expected_logits, atol=3e-5, rtol=3e-5)

    for request, item in zip(ordered_requests, metadata):
        request.advance(item.num_new_tokens)
    for request in requests:
        manager.release(request)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@torch.inference_mode()
def test_mixed_packed_prefill_preserves_order_around_batched_q1_chunks(device):
    tokens = torch.tensor([8, 9, 10, 11], device=device)
    positions = torch.tensor([17, 5, 6, 42], device=device)
    counts = (1, 2, 1)

    model = make_model(["linear_attention", "full_attention"], device)
    manager = make_manager(model, blocks=12, block_size=2)
    requests = [manager.create_request_cache() for _ in counts]
    for layer in model.modules():
        if isinstance(layer, AttentionMixin):
            for tensor in manager.get_cache_tensors(layer).values():
                tensor.fill_(float("nan"))

    metadata = tuple(
        manager.reserve(request, count) for request, count in zip(requests, counts)
    )
    actual_hidden = model(
        tokens,
        positions,
        forward_context=ForwardContext(cache=manager.create_cache_context(metadata)),
    )
    actual = model.compute_logits(actual_hidden)
    expected = []
    offset = 0
    for count in counts:
        expected_hidden = single_forward(
            model, tokens[offset : offset + count], positions[offset : offset + count]
        )
        expected.append(model.compute_logits(expected_hidden))
        offset += count
    torch.testing.assert_close(actual, torch.cat(expected), atol=3e-5, rtol=3e-5)
    for request, item in zip(requests, metadata):
        request.advance(item.num_new_tokens)
        manager.release(request)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@torch.inference_mode()
def test_batched_recurrent_retry_after_partial_layer_failure_is_isolated(
    device, monkeypatch
):
    model = make_model(["linear_attention", "full_attention"], device)
    manager = make_manager(model, blocks=12, block_size=2)
    requests = [manager.create_request_cache() for _ in range(3)]
    prefixes = [
        torch.tensor([2, 3], device=device),
        torch.tensor([4, 5], device=device),
        torch.empty((0,), dtype=torch.long, device=device),
    ]
    cached_step(model, manager, [requests[0]], [prefixes[0][:1]])
    cached_step(model, manager, [requests[0]], [prefixes[0][1:]])
    cached_step(model, manager, [requests[1]], [prefixes[1]])

    failed_tokens = torch.tensor([20, 21, 22], device=device)
    failed_metadata = tuple(manager.reserve(request, 1) for request in requests)
    recurrent_metadata = [
        next(
            group
            for group in item.group_metadata
            if isinstance(group, RecurrentCacheGroupMetadata)
        )
        for item in failed_metadata
    ]
    read_banks = [
        group.state_slots[0] % 2
        for group in recurrent_metadata
        if group.state_slots is not None
    ]
    assert read_banks == [0, 1, 0]

    for layer in model.modules():
        if not isinstance(layer, AttentionMixin):
            continue
        group_index = manager.get_group_index(layer)
        group = failed_metadata[2].group_metadata[group_index]
        if not isinstance(group, RecurrentCacheGroupMetadata):
            continue
        assert group.state_slots is not None
        empty_block = group.state_slots[0] // 2
        tensors = manager.get_cache_tensors(layer)
        tensors["conv_state"][empty_block].fill_(float("nan"))
        tensors["recurrent_state"][empty_block].fill_(float("nan"))

    def fail_after_recurrent_update(*args, **kwargs):
        raise RuntimeError("interrupted batched forward")

    failing_layer = model.model.language_model.layers[1]
    monkeypatch.setattr(failing_layer, "forward", fail_after_recurrent_update)
    with pytest.raises(RuntimeError, match="interrupted batched forward"):
        model(
            failed_tokens,
            torch.tensor([2, 2, 0], device=device),
            forward_context=ForwardContext(
                cache=manager.create_cache_context(failed_metadata)
            ),
        )
    assert [request.cached_seq_len for request in requests] == [2, 2, 0]
    monkeypatch.undo()

    retry_tokens = torch.tensor([7, 8, 9], device=device)
    actual = cached_step(
        model,
        manager,
        requests,
        [retry_tokens[:1], retry_tokens[1:2], retry_tokens[2:]],
    )
    expected = []
    for prefix, token in zip(prefixes, retry_tokens):
        tokens = torch.cat((prefix, token.reshape(1)))
        full_hidden = single_forward(
            model, tokens, torch.arange(tokens.numel(), device=device)
        )
        expected.append(model.compute_logits(full_hidden)[-1])
    torch.testing.assert_close(actual, torch.stack(expected), atol=3e-5, rtol=3e-5)
    for request in requests:
        manager.release(request)


@torch.inference_mode()
def test_batched_decode_uploads_do_not_grow_with_layer_count():
    uploads = []
    for repeats in (1, 3):
        model = make_model(["linear_attention", "full_attention"] * repeats)
        manager = make_manager(model)
        requests = [manager.create_request_cache() for _ in range(2)]
        tokens = [torch.tensor([1, 2]), torch.tensor([3, 4])]
        cached_step(model, manager, requests, tokens)
        with torch.profiler.profile() as profiler:
            cached_step(model, manager, requests, [chunk[:1] for chunk in tokens])
        uploads.append(
            next(r.calls for r in kernel_records(profiler) if r.name == "upload")
        )

    assert uploads[0] == uploads[1]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@torch.inference_mode()
def test_batched_decode_uses_fragmented_reused_blocks(device):
    model = make_model(["linear_attention", "full_attention"], device)
    manager = make_manager(model, blocks=8, block_size=2)
    blocker, first, spacer, second = [manager.create_request_cache() for _ in range(4)]
    cached_step(
        model,
        manager,
        [blocker],
        [torch.tensor([20, 21], device=device)],
    )
    cached_step(model, manager, [first], [torch.tensor([1, 2], device=device)])
    cached_step(model, manager, [spacer], [torch.tensor([22, 23], device=device)])
    cached_step(model, manager, [second], [torch.tensor([3, 4, 5], device=device)])
    manager.release(spacer)
    manager.release(blocker)
    empty = manager.create_request_cache()

    requests = [first, second, empty]
    metadata = tuple(manager.reserve(request, 1) for request in requests)
    first_full_group = next(
        group
        for group in metadata[0].group_metadata
        if isinstance(group, FullCacheGroupMetadata)
    )
    assert first_full_group.block_table == (1, 0)
    for layer in model.modules():
        if not isinstance(layer, AttentionMixin):
            continue
        group_index = manager.get_group_index(layer)
        cache_tensors = manager.get_cache_tensors(layer)
        first_group = metadata[0].group_metadata[group_index]
        if isinstance(first_group, FullCacheGroupMetadata):
            cache_tensors["key"][first_full_group.block_table[1], 1].fill_(float("nan"))
            cache_tensors["value"][first_full_group.block_table[1], 1].fill_(
                float("nan")
            )
        empty_group = metadata[2].group_metadata[group_index]
        if isinstance(empty_group, RecurrentCacheGroupMetadata):
            assert empty_group.state_slots is not None
            empty_block = empty_group.state_slots[0] // 2
            cache_tensors["conv_state"][empty_block].fill_(float("nan"))
            cache_tensors["recurrent_state"][empty_block].fill_(float("nan"))

    next_tokens = torch.tensor([6, 7, 8], device=device)
    hidden = model(
        next_tokens,
        torch.tensor([2, 3, 0], device=device),
        forward_context=ForwardContext(cache=manager.create_cache_context(metadata)),
    )
    actual = model.compute_logits(hidden)
    expected = []
    for prefix, token in (
        (torch.tensor([1, 2], device=device), next_tokens[0]),
        (torch.tensor([3, 4, 5], device=device), next_tokens[1]),
        (
            torch.empty((0,), dtype=torch.long, device=device),
            next_tokens[2],
        ),
    ):
        tokens = torch.cat((prefix, token.reshape(1)))
        full_hidden = single_forward(
            model, tokens, torch.arange(tokens.numel(), device=device)
        )
        expected.append(model.compute_logits(full_hidden)[-1])
    torch.testing.assert_close(actual, torch.stack(expected), atol=3e-5, rtol=3e-5)
    for request, item in zip(requests, metadata):
        request.advance(item.num_new_tokens)
        manager.release(request)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@torch.inference_mode()
def test_interleaved_chunks_of_equal_length_keep_their_own_history(device):
    model = make_model(["linear_attention", "full_attention"], device)
    manager = make_manager(model)
    prefix_lengths = (0, 3, 2, 1)
    chunk_lengths = (2, 1, 2, 1)
    sequences = [
        torch.arange(prefix + chunk, device=device) * 3 % 29 + index
        for index, (prefix, chunk) in enumerate(zip(prefix_lengths, chunk_lengths))
    ]
    requests = [manager.create_request_cache() for _ in sequences]
    for request, sequence, prefix in zip(requests, sequences, prefix_lengths):
        if prefix:
            cached_step(model, manager, [request], [sequence[:prefix]])

    actual = cached_step(
        model,
        manager,
        requests,
        [sequence[prefix:] for sequence, prefix in zip(sequences, prefix_lengths)],
    )

    expected = [
        model.compute_logits(
            single_forward(
                model, sequence, torch.arange(sequence.numel(), device=device)
            )
        )[prefix:]
        for sequence, prefix in zip(sequences, prefix_lengths)
    ]
    torch.testing.assert_close(actual, torch.cat(expected), atol=3e-5, rtol=3e-5)
