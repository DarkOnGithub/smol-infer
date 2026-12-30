# Telemetry and logging

[`smol_infer.telemetry`](../src/smol_infer/telemetry/__init__.py) holds the measurement types. It does not import the engine or kernels at runtime, so both can depend on it. There is no global state: each engine writes to the `Telemetry` its caller passes in.

## Forward and cache records

`GenerationEngine(..., telemetry=Telemetry())` appends one [`ForwardRecord`](../src/smol_infer/telemetry/records.py) per retired forward to `telemetry.forwards`. The list is unbounded; callers clear it. Without telemetry, the engine creates no timers, records, or cache snapshots.

| Measurement | Covers |
| --- | --- |
| `duration` | Submission through retirement, including reservation, input packing, and host polling delay. With [overlap](generation.md#overlapping-forwards), also waiting for the previous forward. |
| `execution_duration` | Model and sampler on the device stream, including device idle time while the host is still launching. `None` when they raised. |
| `host.schedule` | Admission and planning, charged to the first forward of a round. |
| `host.reserve`, `host.prepare` | `CacheManager.reserve` calls; then input packing and sampling parameters. |
| `host.dispatch` | Input uploads, model and sampler on the host: launches or a graph replay on an accelerator, compute on CPU. |
| `host.wait`, `host.commit` | Blocking on the device at retirement; then advancing requests and publishing tokens. |
| `cache.blocks_allocated` | Blocks newly allocated for this forward, per cache group. |
| `cache.group_usage` | Physical blocks referenced by requests right after reservation, excluding reclaimable prefix blocks. |

With blocking retirement, a small `host.wait` beside a large `host.dispatch` means the host limits throughput, and overlapping forwards can save at most the wait. The phases need no profiler; [`format_forwards`](../tools/report.py) tabulates their medians by forward kind.

Only `reserve` allocates blocks, so sampling after reservation captures every occupancy peak of the forwards that were submitted. The engine samples `CacheManager`; the manager knows nothing about telemetry.

[`Timer`](../src/smol_infer/telemetry/timer.py) uses the host clock, or timing events when given a stream. Leaving its block never synchronizes. Read a stream timer only after retirement: the forward's completion event is recorded after the timer's end event, so retirement implies both are complete.

## Kernel profiling

Kernels, [`upload`](../src/smol_infer/device.py), and [`sample_tokens`](../src/smol_infer/engine/generation/sampling.py) carry [`@profiled`](../src/smol_infer/telemetry/kernels.py) labels that are recorded only while `torch.profiler` is running; otherwise each call costs one flag check. `kernel_records(profiler)` summarizes calls, host time, and device time per kernel, plus PyTorch's own scaled dot-product attention. Times include nested kernels, so rows can overlap and must not be summed. Replayed device graphs run no Python and lose these labels, so profile with `GenerationEngine(..., device_graphs=False)`. Profile a short window separately from latency measurements: the profiler retains every event and slows execution.

## Logging

Modules log through `logging.getLogger(__name__)`; applications choose handlers and levels. `DEBUG` covers cache allocation; request admission, eviction, capacity bypass, rejection, completion, and cancellation; which implementation `load_model` picks; and decode graph recording and eviction, or device graphs being unavailable. `ERROR` covers device failures that do not reach the caller: a completion event that fails after a forward error, and completion that cannot be confirmed. Do not log per token or per layer, and never pass device tensors as arguments, since formatting them synchronizes.
