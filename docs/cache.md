# Cache lifecycle

The cache layer owns device-resident storage and CPU-side request/block bookkeeping; it does not schedule generation. `CacheContext` runs cache and attention kernels on behalf of layers. Callers create a [`CacheManager`](../src/smol_infer/engine/cache/cache_manager.py), reserve capacity for each request, pass a cache view through [`ForwardContext`](../src/smol_infer/model/forward_context.py), and call `RequestCache.advance` only for tokens successfully processed. The caller also owns request lifetime and must wait for device work to finish before release. The generation engine may also call `advance` for a forward that is still running, because [later ones follow it on the same stream](generation.md#overlapping-forwards). Physical cache reads and writes are backend operations; see [components and kernels](backends.md).

The layer lives in `src/smol_infer/engine/cache/`:

| Module | Owns |
| --- | --- |
| [`cache_manager.py`](../src/smol_infer/engine/cache/cache_manager.py) | Grouping, reservation, release, and `CacheContext` construction. |
| [`request_cache.py`](../src/smol_infer/engine/cache/request_cache.py) | Per-request block tables and committed progress. The manager is the only other writer of its private state. |
| [`metadata.py`](../src/smol_infer/engine/cache/metadata.py) | Immutable reservation snapshots. |
| [`context.py`](../src/smol_infer/engine/cache/context.py) | The cache operations a model forward uses, and the attention executors that outlive it. |
| [`storage.py`](../src/smol_infer/engine/cache/storage.py) | Per-layer tensor allocation and `LayoutHook` validation. |
| [`block_allocator.py`](../src/smol_infer/engine/cache/block_allocator.py) | Reference counts, free blocks, and the content index for one group. |
| [`prefix_matcher.py`](../src/smol_infer/engine/cache/prefix_matcher.py) | Read-only lookup across groups for admission and reuse. Only the manager takes references to matched blocks. |
| [`block_hash.py`](../src/smol_infer/engine/cache/block_hash.py) | Chained content keys for prefix caching. |

## Capacity and grouping

[`CacheConfig`](../src/smol_infer/config/cache_config.py) provides positive integer `num_blocks` and `block_size` (defaults: 1024 and 16). `EngineConfig` contains only the model config; callers supply `CacheConfig` separately when constructing a manager. Cache storage is allocated up front with `torch.empty` on the requested device (default `cuda`), once per layer and declared tensor. Allocation/release do not initialize or clear tensor contents.

`num_blocks` sizes each full group. `max_requests` (default 32) sizes each recurrent group, whose allocation unit is one state slot: a request holds two, committed and pending. Match it to the scheduler's `max_active_requests`, because a lower value queues requests and a higher one wastes memory. A state slot can be orders of magnitude larger than a KV block.

`group_capacities` reports physical block capacity in stable group order; `group_usage` reports blocks referenced by requests in that order, counting shared ones once and excluding reclaimable ones. `capacity_bound(max_seq_len)` is a pure, nonallocating completion bound: full groups need `ceil(max_seq_len / block_size)` blocks and recurrent groups need two slots for a positive length (zero for zero length). `additional_blocks(request, num_new_tokens)` reports exactly what `reserve` would allocate beyond the blocks a request holds, including any left by a failed forward. The generation scheduler treats these tuples as opaque resource vectors, and uses them to [admit and evict requests](generation.md#eviction-and-recomputation).

Each `AttentionMixin.get_cache_specs()` returns tensor names, entry shapes and dtypes, a retention strategy, and optional metadata. `CacheManager` calls this once per distinct layer object. The group key is `(retention, frozenset(metadata.items()))`: layers with the same key share one block allocator and compatible block indices, but retain their own tensors, whose shapes and dtypes may differ. Tensor specs themselves are not part of the key. Each group has an independent allocator with that group's capacity, so physical capacity is per group, not shared globally. Layers with a `SLIDING` retention name their window in the metadata, so each window size gets its own group.

Default tensor shapes are `(num_blocks, block_size, *entry_shape)` for `FULL`, and `(num_slots / 2, 2, *entry_shape)` for `RECURRENT`, indexed by linear slot. A `layout_hook(spec, default_shape)` may select a backend layout if it preserves the total number of entries. The manager does not interpret tensor contents or perform storage operations; those belong to the backend cache operations documented in [components and kernels](backends.md).

## Reservation, execution, and commit

`create_request_cache()` returns an active, empty `RequestCache` tied to its creating manager. `reserve(request, num_new_tokens)` is a CPU-side capacity plan: it computes the required blocks from the request's committed length plus the new extent, preflights every group, then assigns blocks and returns an immutable `CacheMetadata` snapshot. A capacity failure leaves request ownership and all group allocators unchanged. Reservations do not increase `cached_seq_len`; they set the maximum sequence end allowed by the next `advance`. Re-reserving without advancing starts at the same committed length and reuses already-owned capacity, including a prior partial block.

For each reservation, `CacheMetadata` carries `previous_seq_len`, `num_new_tokens`, and group-specific metadata. `total_seq_len` is their sum; `cached_lengths` repeats the previous length once per group. Full metadata supplies an ordered logical `block_table` and flattened physical `slot_mapping` for the newly reserved absolute token positions. `create_cache_context(metadata)` validates group count and retention-specific metadata types, then binds each layer identity to its group index and preallocated tensors. The returned `CacheContext` has no allocation or lifecycle methods; layers use its [forward operations](#operations-during-a-forward).

There is no separate transaction object or explicit rollback API. The effective success/rollback contract is:

1. Reserve and construct a `CacheContext`; pass that context and matching metadata with the inputs to the model-facing API. Positions are absolute within each request, including the cached prefix.
2. If execution succeeds, call `request.advance(num_tokens)` for the committed work. It cannot exceed the latest reserved end. For full-only requests it may commit a prefix of that reservation.
3. If execution fails or is abandoned, do not advance. A retry reserves from the unchanged committed length and can reuse the same capacity. Device writes from the failed attempt are not erased; they are outside the committed logical extent and may be overwritten by the retry. Recurrent layers write to the pending state buffer, so the committed state remains the read buffer until advancement commits it.
4. After the request is finished and its device work has completed, `manager.release(request)` returns its block indices, resets request bookkeeping, and makes it inactive. Release neither synchronizes the device nor clears tensors.

Manager methods are not internally synchronized; serialize reservation, advancement, and release at the engine/caller boundary. Metadata snapshots remain immutable and usable as values after later reservations or release, but their physical blocks can subsequently be reassigned, so callers must not use them for later device work.

## Operations during a forward

Model tensors are packed: the first dimension holds every request's new tokens in reservation order, for any mix of prefill and decode. Each reservation must add at least one token. Layers never handle requests, blocks, or slots.

- `attend(layer, q, k, v)` scatters all new keys and values, then runs one planned [`PagedAttention`](backends.md#reference-kernels-and-hot-path-limits) kernel for the whole pack. `write_kv` and `run_attention` are its halves, for models that separate them.
- `run_biased_attention(layer, q, bias, sink)` is `run_attention` with a logit bias per distance and an extra logit per query whose value is zero.
- `attend_sparse(layer, groups, pool, ...)` stores an index key per token and attends only to the groups of tokens whose pooled keys score highest.
- `run_recurrent(layer, step, *inputs)` groups requests by new-token count and calls `step` once per distinct count with `[rows, time, ...]` inputs. Decoding requests share a call, as do equally long prompt chunks. It loads committed states, zeroed for new requests, and stores the results in the pending slots. A layer can also pass `decode`, which handles requests continuing with up to 16 tokens without copying their states: it gets the state storage with read and write slots, must write only the latter, and stores each state after a given number of tokens.

The first layer of a group uploads slots, block tables, and state rows; the others reuse them, so uploads do not grow with layer count. For [recorded decode forwards](generation.md#recorded-forwards), `create_cache_context(metadata, decode_shape)` keeps these inputs in tensors that `reload(metadata)` overwrites; any new host-built input must support that too. Other recorded forwards pass a `recorder` instead, which repeats each operation with the context of the current forward; a new operation must go through it as well. `CacheManager` keeps its attention executors between forwards; `paged_attention="sdpa"` names their kernel variant instead of using the [default](backends.md#kernel-registry-and-extension-boundary).

### Shortening a forward

[Speculative decoding](generation.md#speculative-decoding) learns only after a forward which of its tokens to keep. KV past them is ignored and later overwritten, but a recurrent state already includes them.

- `shorten(request, metadata, n)` cuts the last reservation to its first `n` tokens, which then have to be committed exactly. The returned metadata tells `rewind` where to store recurrent states.
- `CacheContext.rewind(calls)` stores the states of a finished forward again at shorter lengths, which `load_state_lengths(metadata)` sets. It repeats only the recurrent layers, from the committed states and the inputs that a `rewindable` context keeps. That costs one pass over the states, instead of memory for a state per token. Layers without a `decode` hook, such as most of Hugging Face's, need one pass per token, because their `step` only returns its last state.
- `reserve(request, n, uncommitted=m)` continues `m` tokens past the committed length, for forwards that build on guesses. Recurrent states then advance within the pending slot.

Rows past a request's length still go through every layer, so operations must return finite values for them. Attention gives them no weight, but zero times NaN is NaN.

## Full KV versus recurrent state

| Strategy | Allocation and metadata | Commit behavior |
| --- | --- | --- |
| `FULL` (token-level KV) | Grows by `ceil(total_seq_len / block_size)` blocks per group. Logical pages map to allocator-chosen physical blocks; slot mappings address only the new token range, preserving sequence order even when physical blocks are fragmented. | KV writes go directly to their reserved token slots. Successful `advance` moves the visible sequence end; for these groups a partial reservation can be committed. |
| `RECURRENT` (fixed-size state) | Allocates two state slots per nonempty request, independent of sequence length and `block_size`; they need not be adjacent. Metadata gives `(read_slot, pending_write_slot)`, or `None` before the first nonempty reservation. | Full reserved extent must be advanced when recurrent groups are present. That swaps the read and pending slots. Partial advancement is rejected; retrying without advance reuses the same pending bank. A zero-token reservation does not allocate or flip banks. |



### Sliding windows

A query in a `SLIDING` group with window `W` sees its own token and the `W - 1` before it. The group works like a full one, except that `reserve` first releases the blocks that no token from the committed length on can see. A forward still running may read them, which is safe because their next writer follows it on the same stream. `FullCacheGroupMetadata.first_block` is the logical block where the remaining table starts, and `CacheContext` shortens the history by as much, so kernels only see relative positions. They hide older tokens of the first block themselves, through `PagedAttentionSpec.window`.

A request therefore needs blocks for `W - 1 + max_chunk_tokens` tokens at most. `CacheConfig.max_chunk_tokens` must cover the scheduler's prefill chunks, which the generation engine checks, and sizes the group: `max_requests` times that many blocks, but never more than `num_blocks`. A prefix hit needs only the blocks in its last window, so published blocks behind the window may be reclaimed without shortening later matches.

`peek(request)` describes a query that only reads the committed history, for drafting models that attend to the target's cache.

## Prefix caching

`CacheConfig(enable_prefix_caching=True)` lets a request start from blocks that earlier requests computed. It is off by default. Each full block is keyed by `sha256(parent key + token IDs)`, so a key identifies the whole prefix. Hits are not compared with the tokens, which is why the hash must be collision resistant.

- `commit(request, n, hashes, keep_state=...)` replaces `advance`. It publishes newly filled blocks only after successful execution, so failed forwards are never visible.
- `match_prefix(request, hashes)` takes references to the longest reusable prefix and moves `cached_seq_len` to its end. It can be repeated between forwards to pick up blocks published since. The caller omits the block holding the last known token, which must run to produce logits.
- Published contents are immutable. Only full blocks match, so new tokens always go to private blocks and KV never needs copy-on-write.
- Releasing the last reference makes a published block reclaimable rather than free. Allocation uses free blocks first, then the least recently released. Requests release their last block first, so a prefix outlives its extensions.
- If two requests compute the same block, the first stays published and the other remains private. A missing block only shortens later matches; blocks after it stay unreachable until it is recomputed.

A recurrent state cannot be cut back to an earlier length, so a hit must end where every recurrent group has a saved state. `commit` saves one by publishing the committed slot, without copying it: the next forward still reads that slot and writes the other, and the request then reserves a new slot instead of overwriting it. `num_state_snapshots` adds slots for this. States are saved by every forward ending on a block boundary; [scheduling](generation.md#prefix-reuse) chooses useful ones.

States committed without `keep_state` are temporary: each replaces the request's previous one, so decoding occupies about one extra slot per request however long the output. A replaced state may still have readers, so a request may overwrite a slot only if it is unpublished **and** has no other reference.

`admission_blocks` is `capacity_bound` minus the matched KV blocks that other requests hold. Unreferenced matches still count, because taking them uses capacity, and so do saved states, because each request soon needs two slots of its own.

## Contracts and limitations

- The API is caller-driven: `ForwardContext.cache` carries a cache view, while reservation metadata and calls to `advance`/`release` remain with the caller. The [generation engine](generation.md) implements this lifecycle; direct model callers can manage it themselves.
- Cache groups rely on layers with equal retention and metadata being able to use the same allocator indices. A cache spec's metadata values therefore need to be hashable for the grouping key.
- `reserve` validates token counts and request ownership; the model-facing caller must match reservation token counts to inputs and use absolute positions. `create_cache_context` checks group count and metadata variants; it does not associate metadata with a particular request object.
- Capacity is fixed at manager construction. Full cache demand grows with sequence length; recurrent demand is fixed per active request. Sliding demand stops growing at one window plus a chunk. The manager never evicts a request; it only reclaims published blocks that no request references.
- `torch.empty` makes storage reuse cheap but leaves old bytes present. Correctness depends on writing slots before reading them and on not treating uncommitted data as valid. Kernel/layout details belong in [components and kernels](backends.md).

## Focused tests

- [`tests/engine/cache/test_cache_manager.py`](../tests/engine/cache/test_cache_manager.py): `test_multigroup_capacity_is_preflighted_before_any_allocation`, `test_failed_execution_retry_reuses_excess_capacity_without_negative_allocation`, `test_failed_continuation_keeps_request_ownership_and_reuses_partial_block`, and `test_recurrent_pool_retries_commits_isolates_and_releases_state` cover reservation atomicity, retry, and two-bank state lifecycle.
- [`tests/engine/cache/test_block_allocator.py`](../tests/engine/cache/test_block_allocator.py): allocator exhaustion, invalid release atomicity, and free-stack reuse.
- [`tests/kernels/cache/test_cache_ops.py`](../tests/kernels/cache/test_cache_ops.py): `test_manager_metadata_drives_append_only_cross_block_continuation` exercises fragmented physical blocks and slot mappings through scatter/gather.
