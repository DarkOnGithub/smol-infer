# Continuous generation

[`GenerationEngine`](../src/smol_infer/engine/generation/generation.py) owns one model, its exclusively owned cache manager, and a queue of text-generation requests. [`SchedulerConfig`](../src/smol_infer/config/scheduler_config.py) keeps work and population limits separate from model and physical cache configuration. The scheduler does not inspect model classes or cache retention strategies.

| Boundary | Responsibility |
| --- | --- |
| [Generation loop](../src/smol_infer/engine/generation/generation.py) | Submission, stop conditions, output publication, and terminal request lifetime. |
| [Scheduler](../src/smol_infer/engine/generation/scheduler.py) | Admission order, committed cache blocks, eviction, and round plans. |
| [Prefix policy](../src/smol_infer/engine/generation/prefix.py) | Reusable prompt blocks, when to wait for a shared prefix, and where to save recurrent states. |
| [Batch selector](../src/smol_infer/engine/generation/batch_selector.py) | Class fairness, decoder rotation, prefill order, token and batch limits, and prefill chunk sizes. Does not check cache capacity. |
| [Request types](../src/smol_infer/engine/generation/request.py) | Request state and status, and the work items and batch plans passed to the runner. |
| [Runner](../src/smol_infer/engine/generation/runner.py) | Ordered reservations, packed inputs and absolute positions, selective logits, execution timing, and device completion. |
| [Sampling](../src/smol_infer/engine/generation/sampling.py) | Per-row temperature, top-p, and seeded draws over a batch of logits. |
| [Drafting](../src/smol_infer/engine/generation/drafting/) | Guesses for [speculative decoding](#speculative-decoding), and what the drafter remembers per request. |
| [Records](../src/smol_infer/engine/generation/records.py) | Published token outputs. |
| [Telemetry](telemetry.md) | Opt-in forward and cache measurements, kernel profiling, and logging. |

## Caller boundary

Submit token IDs with a unique request ID, an output cap, and optional stop-token IDs and [sampling parameters](#sampling). `step()` runs one scheduling round and returns `TokenOutput` values keyed by request ID. Requests can arrive between rounds while older requests decode. `has_pending` includes waiting and admitted requests. `cancel(request_id)` suppresses future emission and ignores IDs the engine does not hold; `close()` retires outstanding work before releasing caches. Engine operations are serialized by the caller; this is not a thread-safe server API.

The engine holds only waiting and active requests, plus cancelled ones until their submitted forward retires. After that, results live only in the `RequestState` that `submit` returned, and the request ID can be reused.

For explicit device progress, `submit_forward()` submits at most one forward and `retire_forward(wait=False)` polls completion. Accelerator retirement uses `torch.accelerator.current_stream` and a device-specific `torch.Event` rather than a device-wide synchronization. Accelerator samples use pinned CPU buffers and nonblocking copies; CPU execution remains synchronous. These generic lifecycle APIs do not extend the model kernels' supported backends. A submitted cancellation retains ownership until retirement. The blocking `step()` convenience uses the same lifecycle. Split execution retires decode before submitting prefill. Only `step()` launches a round ahead; see [Overlapping forwards](#overlapping-forwards).

## Overlapping forwards

On an accelerator, `step()` launches the next forward before it waits for the current one, so the device does not idle while the host publishes tokens and plans. At most two forwards are in flight.

This works because the host can predict everything about a plain forward except the sampled tokens. It commits the current forward's progress when it plans the next one, and marks sampled requests with `RequestState.has_unread_output`. The next forward copies those tokens from the previous one's samples on the device. Both run on one stream in launch order, so later forwards see all cache writes, and shared graph memory is only overwritten after its last use.

- **Stop tokens** are noticed one forward late. The request's row in the next forward is wasted, never published, and holds its cache until that forward retires. Output caps are known in advance and waste nothing. Cancelled requests are held the same way.
- **New requests** join one forward later than without overlap, which adds about one decode step to their time to first token.
- **Evicting** needs every token to be known. If blocks are too scarce to plan without it, the engine waits for the current forward first.
- Drafting, split execution, and CPUs never overlap. `GenerationEngine(..., overlap=False)` turns it off, for the shortest time to first token or when each step must run only its own forward.

The gain is bounded by the host time between forwards. We measured decode steps up to 9% shorter on a 135M model and 0–7% on 0.6B and 0.8B ones.

## Progress and admission

`RequestCache.cached_seq_len` is the only processed-token cursor. A forward consumes only the known tokens after that cursor, with absolute positions. Intermediate prefill chunks commit without projecting logits or emitting tokens. The final prompt row and each decode row are eligible for sampling; the last sampled output is not fed back after termination. Stop tokens count toward the output cap and are emitted once.

Positive-output requests require a nonempty prompt and `prompt_length + max_new_tokens <= max_seq_len`. Zero-output requests finish before cache admission. Impossible capacity requests are rejected rather than blocking the waiting queue indefinitely.

Admission commits blocks for a request's known tokens, not for output it may never produce. It checks every cache group independently against `Scheduler.committed_blocks`, which covers each active request's known tokens and next output. Committed blocks already include physical allocations; adding them to physical usage would double-count blocks. Physical usage alone is not enough, because an admitted request allocates nothing until it runs. This assumes exclusive manager ownership and enforced request length bounds.

## Prefix reuse

With [prefix caching](cache.md#prefix-caching), admission matches a request's known tokens and starts it after the longest reusable prefix. `RequestStats.prefix_hit_tokens` counts the tokens skipped. Shared blocks are committed once, and admission charges a candidate only for blocks no other request holds.

Matching repeats each round while a request prefills. If one that is further ahead, or as far and older, is computing a prefix it shares, the request waits and then reuses the result. It waits only when that saves at least half of its next chunk, since waiting can cost a round. Waits are decided anew each round, so cancelling or evicting the leading request ends them. The order is total, so some request always proceeds.

For models with recurrent groups, prefill chunks end on block boundaries where the budget allows, so their states can be saved. Extra stops can each add a short forward to a prompt:

- where a waiting request diverges from it;
- where cached KV outlasts the saved states, meaning an earlier prompt diverged there;
- at each of the caller's `cache_breakpoints`, such as the end of a system prompt;
- at the last full block before its final token.

Without a breakpoint, a later request that diverges elsewhere resumes from the nearest earlier saved state and saves one at the divergence for the next. Recurrent-only models have no KV to reveal that point. Decoding keeps the state of its latest full block, so a follow-up turn can resume near the end of the previous answer if its prompt repeats those tokens exactly. Chat templates that rewrite earlier turns prevent that.

## Sampling

`submit` accepts a [`SamplingParams`](../src/smol_infer/config/sampling_params.py) with `temperature`, `top_p`, and `seed`. The default temperature of zero is greedy. The runner uploads one value per sampled row and samples the whole batch on the device; an all-greedy batch uploads nothing and only takes the argmax.

Each random number is a host-side hash of the seed and output position, so no generator state exists to save or rewind. Batch composition, retries, and eviction cannot change which number an output gets. An omitted seed is chosen at random and kept in `RequestState.sampling`.

The draw inverts a cumulative sum of integer weights, because a parallel float sum is neither deterministic nor monotonic on accelerators. It runs in vocabulary order rather than probability order, so near-tied tokens swapping rank does not change the result. The [`draw_tokens` kernel](backends.md#reference-kernels-and-hot-path-limits) does this. Batch shape can still round the model's logits differently on an accelerator, which can change a token whose draw lands on a boundary between two tokens.

## Speculative decoding

`GenerationEngine(..., drafter=create_drafter(model, num_tokens))` lets one decode forward produce several tokens. The drafter guesses each request's next `num_tokens` tokens, and the model processes them along with the newest known token. It samples after each one, keeps the guesses that match its own choices, and replaces the first wrong one. Random numbers depend only on the seed and output position, so sampled outputs stay the same too, except for rounding.

Guesses come from the model's own multi-token prediction head, which `load_model(..., mtp=True)` loads. This works for native Qwen3.5 and, through the [adapter](index.md#adding-a-model), for heads that Transformers can load and that have a single full-attention layer. GGUF heads need the native model, and many files leave them out. Gemma 4's assistant is a separate checkpoint, so it also works with a quantized target, and itself stays unquantized. Adapted Qwen3.5 blocks are as fast as native ones. Other adapted recurrent layers copy their states and rewind token by token, so draft fewer tokens with them. Drafting with an unrelated small model is not supported: on Qwen3.5-4B, the head decoded 12–29% faster than a 0.8B draft model did, mostly because its guesses cost less.

`create_drafter` picks the drafter for the loaded head:

| Drafter | Head | Cache |
| --- | --- | --- |
| [`MTPDrafter`](../src/smol_infer/engine/generation/drafting/mtp.py) | One layer, applied once per draft: Qwen3.5, Qwen 4. | Its own entries for each token, corrected by `follow`. |
| [`AssistantDrafter`](../src/smol_infer/engine/generation/drafting/assistant.py) | Gemma 4's assistant models, applied once per draft. | None. It reads the target's committed keys and values through `peek`. |
| [`BlockDrafter`](../src/smol_infer/engine/generation/drafting/block.py) | Inkling 2's, which drafts seven tokens in one forward. | Its own entries, computed from the target's inner states. |

Heads that need more than the target's final hidden states get wider rows from its forward, which only the model interprets.

A round drafts, verifies, and samples without waiting for the device. The host then compares tokens, commits those that agree, and [rewinds recurrent states](cache.md#shortening-a-forward) if any do not. Rounds differ from plain decoding in a few ways:

- Decode and prefill use separate forwards, whatever the `execution_mode`. All decoders verify equally many drafts, so that one recorded graph fits. Drafts can go past a request's last token, so capacity checks at submission include them.
- Each decoder takes `1 + num_tokens` of the token budgets.
- Recurrent states are only published when a round ends on a block boundary, which is rarer. Follow-up turns can therefore reuse a little less.

The head's layer uses the target's cache, so prefix sharing and eviction cover it. It pairs each token with the target's hidden state before it. While drafting, it has to use its own hidden states instead, so `follow` stores its entries again with the true ones after each target forward.

A wrong draft never changes the output, so mistakes in the drafter only show up as low acceptance. Check `RequestStats.accepted_tokens` against `drafted_tokens` after changing one.

[`benchmarks/speculative_decoding.py`](../benchmarks/speculative_decoding.py) (`uv run bench-speculation MODEL`) measures speed and acceptance on real prompts. Drafting pays off when launching is recorded: on a 4B model, short forwards take over twice as long when launched normally.

## Eviction and recomputation

Output growth can exhaust the cache. Each planned item may then evict requests that arrived after it, youngest first. An item with nothing younger to evict is dropped from the round and keeps its cache, since discarding its progress would cost more than waiting. If that leaves the round empty, the oldest active request runs alone. Three rules guarantee progress:

- The oldest active request is never evicted.
- A request is accepted only if its longest possible sequence fits an empty cache.
- Evicted requests return to the waiting queue in arrival order, so they never overtake an older request.

An evicted request releases its whole cache, though with prefix caching it can reuse blocks that survive until readmission. Its prompt and published output become the new `prefill_length`, and it is readmitted once there is room for all of them. The last recomputed position samples the next new token, so nothing is published twice. Recomputation uses different forward shapes than the original run, so accelerator rounding can change a near-tied greedy choice or a draw on a token boundary.

Evicting is only possible between rounds, when no forward is in flight; planning [ahead](#overlapping-forwards) gives up instead. Both forwards of a split round are checked together. `RequestStats.evictions` and `recomputed_tokens` record the cost, excluding tokens found again in the prefix cache; `admitted_at` keeps the first admission. An eviction appears to callers as a longer inter-token gap.

Population caps distinguish active requests, unfinished prompts, and requests per forward. Token caps distinguish a whole round, each forward, all prefill in a round (`max_prefill_tokens`), and each request's prompt chunk (`prefill_chunk_size`). The round's prefill cap protects decode latency, so it applies only while a decoder is ready, including rounds where that decoder waits its turn. Otherwise prefill can use the whole round.

Ready decoders are selected before prefill, so an arriving prompt cannot displace them beyond one token and, in mixed execution, one batch slot held back for prefill progress. Every ready decoder therefore advances each round while the decoders fit in the remaining budget; otherwise they rotate. Prefill runs in arrival order, since rotating would leave many prompts partly done and delay all their first tokens. A short prompt can therefore wait for longer ones ahead of it, unless `prefill_chunk_size` is below the token budget and leaves room for both. When a round has room for only one token or one mixed slot, decode and prefill alternate. Queue-head bypasses are bounded so temporarily blocked large requests cannot be overtaken indefinitely. A watermark remembers which waiting entries did not fit, so a blocked round only examines new arrivals; any release resets it.

## Failure and lifetime

Reservations allocate but do not commit. Successful retirement advances complete chunks and publishes sampled output once. Failure or abandonment does neither. Already allocated blocks remain owned and can be reused on retry; recurrent writes remain in the pending bank. Wait for submitted work before retrying or releasing those buffers. Cancelling waiting work needs no cache; cancelling admitted or submitted work frees its blocks only when its cache is safely released.

## Cross-request batching

Every forward is one decoder pass over packed tokens, so embeddings, projections, normalization and feed-forward work run once for all requests, whatever mix of prefill and decode they need. Only the mixing layers separate requests: attention through its kernel's plan, recurrent layers by [grouping equal token counts](cache.md#operations-during-a-forward). Uneven prompt chunks therefore still cost one recurrent call per distinct length.

## Recorded forwards

A small model's decode step is limited by the host launching thousands of operations, not by the device. [`DecodeGraphs`](../src/smol_infer/engine/generation/decode_graphs.py) therefore records decode-only forwards as CUDA graphs and replays them with one launch. The drafter uses it for its own forwards too. The device-neutral `torch.accelerator.Graph` has no CUDA implementation up to PyTorch 2.16 ([pending PR](https://github.com/pytorch/pytorch/pull/171313)); once it does, only this file needs to change. Sampling always launches normally, because its parameters vary.

A graph fixes shapes and addresses, so there is one per batch size and tokens per request. With attention kernels that pad histories, such as `sdpa`, there is also one per rounded-up block count (at least 16, then doubling); FlashInfer's graphs fit any length. Before a replay, [`CacheContext.reload`](cache.md#operations-during-a-forward) overwrites the slots, block tables, and lengths in place. A shape is recorded the second time it occurs, right after that step ran normally: recording does not execute, so it costs one extra launch and shows up as one longer inter-token gap. At most 32 graphs are kept, least recently used first out. They share one memory pool, which relies on forwards running one after another on a single stream.

Forwards of several tokens get a second graph that rewinds recurrent states.

The forward passed to `DecodeGraphs` must not refer to its owner. That would leave dead graphs and their memory to the garbage collector. Callers can still put an engine in a reference cycle, and freeing a graph during a recording aborts it, so the collector is paused while recording.

Replays run no Python. A model whose forward reads tensors back, branches on their values, or keeps state outside its cache must set `supports_device_graphs = False`; the Hugging Face adapter does so for `dynamic` RoPE. `GenerationEngine(..., device_graphs=False)` disables all recording, which kernel profiling and instrumented models need.

### Prefill and mixed forwards

[`PrefillGraphs`](../src/smol_infer/engine/generation/prefill_graphs.py) covers the other forwards, up to 256 tokens. How their tokens divide into requests changes every time, but only cache operations depend on that. [`SegmentedGraph`](../src/smol_infer/engine/cache/segments.py) therefore ends a graph at each `CacheContext` operation, runs the operation normally, and starts the next graph, so a replay alternates between graphs and operations. No model code is involved: any model that reaches its cache through `CacheContext` works.

There is one recording per token count, rounded up to a multiple of 16, or to one of four sizes per doubling above 64. Graphs also process the padding rows, but operations only get the real ones, so padding never reaches the cache. This requires that nothing else in a forward mixes rows. Padding changes matrix shapes, so accelerator rounding can differ slightly from a normal launch.

Recording also runs the forward: each graph is replayed as soon as it ends, because the following operation writes its results to the cache. Tensors that cross an operation come from the shared graph pool and are held only as aliases, so later segments can reuse their memory. That is safe because replays keep the recording order.

The gain is limited to launch overhead, so it is largest for attention-only models and vanishes near 256 tokens, where the device becomes the limit. Recurrent layers still launch their whole step between graphs. `torch.compile` on norms and MLPs was measured too: inside graphs it gave nothing at these sizes, and outside them its call overhead slowed short forwards.

## Measurement and current limits

Pass `telemetry=Telemetry()` to record each retired forward; see [Telemetry](telemetry.md). Request arrival/admission and output timestamps are always kept and support queue, TTFT, and ITL measurements.

[`benchmarks/continuous_batching.py`](../benchmarks/continuous_batching.py) compares isolated admission, split forwards, and mixed packed execution using tiny deterministic random Qwen3.5 weights, fixed arrival traces, and a separate warmup trial. It prints a table of medians; `--json` instead reports every trial as JSON lines with latency percentiles, useful output throughput, completion rate, goodput (every ITL gap must meet the target), forward work/timing, and capacity pressure. Use `--workload all`, `--model full|recurrent|hybrid`, and `--chunk-sizes 4 8` for focused comparisons. To study eviction, combine `--workload varied_outputs` with `--cache-blocks 40 80`, `--output-cap-ratios 1 4`, and `--max-active 8`: the ratio sets how far `max_new_tokens` overstates each real output length. `--profile-kernels` adds one separate profiled trial per trace and reports time per kernel. Host timings include submission and retirement costs; these are not device-kernel-only measurements.

To study prefix caching, use `--workload shared_prefix --prefix-caching off on`, or `shared_burst` for simultaneous arrivals. Other workloads repeat one prompt across requests, so enabling caching there measures the best case.

Use `--decode-only --decode-batch-sizes 1 4 8` to compare one forward per request with one batched forward, using uniform and ragged cached lengths. This microbenchmark excludes prefill and sampling, verifies final logits, retires each forward before committing, and reports teacher-forced input tokens/s and forward latency.

[`benchmarks/compare_hf.py`](../benchmarks/compare_hf.py) compares the engine with Hugging Face `generate` on one shared copy of the weights, running HF's model code through the [adapter](index.md#adding-a-model) and our native model if there is one: time to first token, decode rate, memory beyond the weights, and how many greedy tokens agree. To compare other models, wrap each in a generator from [`tools/perf.py`](../tools/perf.py). Run the benchmarks with `uv run bench-batching` and `uv run bench-hf [MODEL ...]`; `bench-hf --list-models` shows the supported architectures.

[`benchmarks/compare_engines.py`](../benchmarks/compare_engines.py) compares the native engine with Hugging Face, vLLM, and llama.cpp over request counts and prompt lengths, plus a queue of mixed prompts. Each engine stays warm in its own process, driven by [`engine_worker.py`](../benchmarks/engine_worker.py), with the same forward token budget, greedy decoding, and no prefix reuse. llama.cpp is timed through its HTTP server, the others in Python. Results are appended to `benchmarks/results/engines.jsonl` with the revision and GPU clock. The report compares the latest result of each engine, so after a change `uv run bench-engines --engines smol` shows the difference from the previous run and from the stored baselines; `--engines` without names only prints the report.

With `--quantized`, our engine loads the `--gguf` file too and is compared with llama.cpp on the same [quantized weights](quantization.md). These results are reported separately from unquantized ones. Add `--quantized-linear triton_int8` to round activations too, as llama.cpp does.

By default it expects a vLLM environment in `~/.cache/smol-infer-bench/vllm` and a CUDA build of `llama-server` in `~/.cache/smol-infer-bench/llama.cpp/build`; `--vllm-python` and `--llama-server` override them, and `--gguf` names the BF16 weights. With glibc 2.42, llama.cpp does not compile with CUDA 13.0 because both declare `rsqrtf`; CUDA 13.2 works.

Swapping evicted caches to host memory, deadline scheduling, and multi-stream execution remain deferred. Only `compare_hf` and `compare_engines` download checkpoints.
