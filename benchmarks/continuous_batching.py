"""Fixed-arrival, tiny-model comparisons; no checkpoints or network access.

Run with ``uv run bench-batching --workload all``.
Prints medians over repeats; ``--json`` prints every trial in full instead.
ITL goodput requires every emission gap to meet the configured target.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from functools import partial
from itertools import pairwise, product
from statistics import median
from time import perf_counter, sleep

import torch
from transformers import PretrainedConfig

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.engine_config import EngineConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import ForwardContext, Qwen3_5
from smol_infer.telemetry import Telemetry, kernel_records
from tools.report import format_kernels, format_table


@dataclass(frozen=True)
class Arrival:
    at: float
    prompt_length: int
    output_length: int
    # Leading tokens common to all requests; None repeats one prompt throughout.
    shared_length: int | None = None

    def prompt(self, index: int) -> list[int]:
        shared = (
            self.prompt_length if self.shared_length is None else self.shared_length
        )
        return [
            (i + (index + 1) * (i >= shared)) % 29 + 1
            for i in range(self.prompt_length)
        ]


TRACES = {
    "short": [Arrival(i * 0.001, 3, 3) for i in range(4)],
    "prefill_arrivals": [Arrival(0, 32, 6), Arrival(0, 3, 8)]
    + [Arrival(i * 0.001, 3, 2) for i in range(1, 4)],
    "contexts": [Arrival(0, length, 6) for length in (3, 24, 3, 24)],
    "prefill_pressure": [Arrival(0, 3, 16), Arrival(0.001, 96, 6)]
    + [Arrival(i * 0.001, 3, 2) for i in range(2, 5)],
    "capacity": [Arrival(i * 0.001, 8, 6) for i in (0, 0, 1, 1, 2, 2)],
    "shared_burst": [Arrival(0, 72, 4, shared_length=64) for _ in range(8)],
    "shared_prefix": [Arrival(i * 0.001, 72, 4, shared_length=64) for i in range(8)],
    "varied_outputs": [Arrival(0, 8, (6, 18, 10, 14)[i % 4]) for i in range(16)],
}


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def latency_summary(values: list[float]) -> dict[str, float | None]:
    return {
        f"p{int(fraction * 100)}_ms": (
            None if (value := percentile(values, fraction)) is None else value * 1000
        )
        for fraction in (0.5, 0.95, 0.99)
    }


def make_model(architecture: str, device: str):
    config = PretrainedConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=3,
        linear_conv_kernel_dim=4,
        layer_types={
            "full": ["full_attention"] * 2,
            "recurrent": ["linear_attention"] * 2,
            "hybrid": ["linear_attention", "full_attention"],
        }[architecture],
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(23)
        model = Qwen3_5(config=EngineConfig(config), prefix="")
    return model.to(device).eval()


def run_trace(
    model,
    trace: list[Arrival],
    mode: str,
    workload: str,
    chunk_size: int,
    ttft_target: float,
    itl_target: float,
    pool_blocks: int,
    output_cap_ratio: float,
    max_active: int,
    prefix_caching: bool,
) -> dict:
    """Replay a trace, ending each request at its real output length.

    ``output_cap_ratio`` scales that length into the ``max_new_tokens`` the
    engine sees, because callers rarely know how long an output will be.
    """
    device = next(model.parameters()).device
    # Recurrent groups share the pool size: it is the recurrent-only model's limit.
    manager = CacheManager(
        model.cache_layers(),
        CacheConfig(
            num_blocks=pool_blocks,
            block_size=2,
            max_requests=pool_blocks,
            enable_prefix_caching=prefix_caching,
        ),
        device=device,
    )
    config = SchedulerConfig(
        max_active_requests=1 if mode == "isolated" else max_active,
        max_prefill_requests=2,
        max_batch_requests=max_active,
        max_round_tokens=16,
        max_forward_tokens=16,
        prefill_chunk_size=chunk_size,
        max_seq_len=128,
        max_queue_bypasses=2,
        execution_mode="mixed" if mode == "isolated" else mode,
    )
    telemetry = Telemetry()
    engine = GenerationEngine(model, manager, config, telemetry=telemetry)
    states = {}
    emissions: dict[str, list[float]] = {}
    memory_wait = {str(i): 0.0 for i in range(len(trace))}
    output_caps = [int(arrival.output_length * output_cap_ratio) for arrival in trace]
    cursor = 0
    start = perf_counter()
    try:
        while cursor < len(trace) or engine.has_pending:
            now = perf_counter() - start
            while cursor < len(trace) and trace[cursor].at <= now:
                arrival = trace[cursor]
                request_id = str(cursor)
                states[request_id] = engine.submit(
                    request_id,
                    arrival.prompt(cursor),
                    output_caps[cursor],
                )
                if states[request_id].status == "rejected":
                    raise ValueError(states[request_id].rejection_reason)
                emissions[request_id] = []
                cursor += 1
            if not engine.has_pending:
                sleep(max(0, trace[cursor].at - (perf_counter() - start)))
                continue
            committed = engine.scheduler.committed_blocks
            blocked = [
                request_id
                for request_id, state in states.items()
                if state.status == "waiting"
                and any(
                    used + needed > capacity
                    for used, needed, capacity in zip(
                        committed,
                        engine.scheduler.blocks_to_admit(state),
                        manager.group_capacities,
                    )
                )
            ]
            before = perf_counter()
            outputs = engine.step()
            after = perf_counter()
            for request_id in blocked:
                memory_wait[request_id] += after - before
            for output in outputs:
                emissions[output.request_id].append(
                    states[output.request_id].stats.output_timestamps[-1] - start
                )
                if (
                    len(emissions[output.request_id])
                    == trace[int(output.request_id)].output_length
                ):
                    engine.cancel(output.request_id)
        elapsed = perf_counter() - start
        ttft = []
        itl = []
        queue = []
        good = 0
        tokens = 0
        for request_id, times in emissions.items():
            arrival = trace[int(request_id)]
            if not times:
                continue
            first = times[0] - arrival.at
            gaps = [b - a for a, b in pairwise(times)]
            ttft.append(first)
            itl.extend(gaps)
            tokens += len(times)
            state = states[request_id]
            if state.stats.admitted_at is not None:
                queue.append(state.stats.admitted_at - (start + arrival.at))
            good += int(first <= ttft_target and all(gap <= itl_target for gap in gaps))
        return {
            "mode": mode,
            "workload": workload,
            "chunk_size": chunk_size,
            "cache_blocks": pool_blocks,
            "output_cap_ratio": output_cap_ratio,
            "prefix_caching": prefix_caching,
            "arrivals": len(trace),
            "arrival_span_ms": trace[-1].at * 1000,
            "offered_requests_per_second": len(trace) / trace[-1].at
            if trace[-1].at
            else None,
            "completions": sum(
                len(times) == trace[int(request_id)].output_length
                for request_id, times in emissions.items()
            ),
            "elapsed_ms": elapsed * 1000,
            "output_tokens_per_second": tokens / elapsed,
            "completions_per_second": len(ttft) / elapsed,
            "goodput_per_second": good / elapsed,
            "ttft": latency_summary(ttft),
            "itl": latency_summary(itl),
            "queue": latency_summary(queue),
            "memory_blocked_request_ms": sum(memory_wait.values()) * 1000,
            "group_capacity": manager.group_capacities,
            "peak_physical_blocks": telemetry.peak_group_usage,
            "evictions": sum(state.stats.evictions for state in states.values()),
            "max_evictions_per_request": max(
                state.stats.evictions for state in states.values()
            ),
            "recomputed_tokens": sum(
                state.stats.recomputed_tokens for state in states.values()
            ),
            "prefix_hit_tokens": sum(
                state.stats.prefix_hit_tokens for state in states.values()
            ),
            "processed_tokens": sum(r.token_count for r in telemetry.forwards),
            "forwards": [
                {
                    "kind": record.kind,
                    "queries": record.request_count,
                    "tokens": record.token_count,
                    "duration_ms": record.duration * 1000,
                    "execution_ms": (
                        None
                        if record.execution_duration is None
                        else record.execution_duration * 1000
                    ),
                    "host_ms": {
                        phase: seconds * 1000
                        for phase, seconds in asdict(record.host).items()
                    },
                    "blocks_allocated": record.cache.blocks_allocated,
                }
                for record in telemetry.forwards
            ],
        }
    finally:
        engine.close()


def decode_trial(
    model, lengths: tuple[int, ...], iterations: int, batched: bool
) -> tuple[dict, torch.Tensor]:
    """Time teacher-forced decode, excluding prefill.

    Each iteration decodes one token per request, in one forward if ``batched``
    and otherwise in one forward per request.
    """
    warmup = 3
    block_size = 16
    device = next(model.parameters()).device
    manager = CacheManager(
        model.cache_layers(),
        CacheConfig(
            num_blocks=sum(
                (length + warmup + iterations + block_size - 1) // block_size
                for length in lengths
            ),
            block_size=block_size,
            max_requests=len(lengths),
        ),
        device=device,
    )
    requests = [manager.create_request_cache() for _ in lengths]
    stream = torch.accelerator.current_stream(device) if device.type != "cpu" else None
    event = torch.Event(device=device) if stream is not None else None
    durations = []

    def complete():
        if event is not None:
            event.record(stream)
            event.synchronize()

    try:
        metadata = tuple(
            manager.reserve(request, length)
            for request, length in zip(requests, lengths)
        )
        model(
            torch.cat(
                [torch.arange(length, device=device) % 29 + 1 for length in lengths]
            ),
            torch.cat([torch.arange(length, device=device) for length in lengths]),
            forward_context=ForwardContext(
                cache=manager.create_cache_context(metadata)
            ),
        )
        complete()
        for request, length in zip(requests, lengths):
            request.advance(length)
        tokens = torch.arange(len(lengths), device=device) % 29 + 1
        size = len(lengths) if batched else 1
        slices = [slice(i, i + size) for i in range(0, len(lengths), size)]
        for iteration in range(warmup + iterations):
            before = perf_counter()
            outputs = []
            for rows in slices:
                metadata = tuple(
                    manager.reserve(request, 1) for request in requests[rows]
                )
                outputs.append(
                    model(
                        tokens[rows],
                        torch.tensor(
                            [item.previous_seq_len for item in metadata],
                            device=device,
                            dtype=torch.long,
                        ),
                        forward_context=ForwardContext(
                            cache=manager.create_cache_context(metadata)
                        ),
                    )
                )
                complete()
                for request in requests[rows]:
                    request.advance(1)
            if iteration >= warmup:
                durations.append(perf_counter() - before)
        logits = model.compute_logits(torch.cat(outputs)).detach()
        complete()
        return {
            "batched_decode": batched,
            "request_count": len(lengths),
            "initial_cached_lengths": lengths,
            "iterations": iterations,
            "input_tokens_per_second": len(lengths) * iterations / sum(durations),
            "forward_latency": latency_summary(durations),
        }, logits
    finally:
        if stream is not None:
            stream.synchronize()
        for request in requests:
            manager.release(request)


def compare_decode(model, batch_sizes: list[int], iterations: int) -> list[dict]:
    results = []
    for batch_size in batch_sizes:
        for shape in ("uniform", "ragged"):
            lengths = (
                (16,) * batch_size
                if shape == "uniform"
                else tuple((8, 15, 24, 31)[i % 4] for i in range(batch_size))
            )
            rows = []
            logits = []
            for batched in (False, True):
                row, output = decode_trial(model, lengths, iterations, batched)
                rows.append(row)
                logits.append(output)
            torch.testing.assert_close(logits[0], logits[1], atol=3e-5, rtol=3e-5)
            results.append(
                {
                    "shape": shape,
                    "reference": rows[0],
                    "batched": rows[1],
                    "speedup": rows[1]["input_tokens_per_second"]
                    / rows[0]["input_tokens_per_second"],
                }
            )
    return results


def summarize_trials(trials: list[dict]) -> tuple:
    """One table row of medians over a mode's repeated trials."""

    def trial_median(value) -> float:
        return median(value(trial) for trial in trials)

    def forward_median(key: str) -> float:
        return median(
            forward[key]
            for trial in trials
            for forward in trial["forwards"]
            if forward[key] is not None
        )

    return (
        trials[0]["mode"],
        trials[0]["chunk_size"],
        trials[0]["cache_blocks"],
        f"{trials[0]['output_cap_ratio']:g}",
        "on" if trials[0]["prefix_caching"] else "off",
        trial_median(lambda trial: trial["output_tokens_per_second"]),
        trial_median(lambda trial: trial["ttft"]["p50_ms"]),
        trial_median(lambda trial: trial["itl"]["p50_ms"]),
        trial_median(lambda trial: trial["itl"]["p95_ms"]),
        trial_median(lambda trial: trial["queue"]["p95_ms"]),
        int(trial_median(lambda trial: trial["evictions"])),
        int(trial_median(lambda trial: trial["max_evictions_per_request"])),
        f"{trial_median(lambda t: t['recomputed_tokens'] / t['processed_tokens']):.1%}",
        int(trial_median(lambda trial: trial["prefix_hit_tokens"])),
        int(trial_median(lambda trial: len(trial["forwards"]))),
        forward_median("duration_ms"),
        forward_median("execution_ms"),
        *(
            f"{median(f['host_ms'][phase] for t in trials for f in t['forwards']):.3f}"
            for phase in ("reserve", "dispatch", "wait")
        ),
        "/".join(
            str(max(peaks))
            for peaks in zip(*(trial["peak_physical_blocks"] for trial in trials))
        ),
    )


TRIAL_HEADERS = (
    "mode",
    "chunk",
    "cache",
    "cap ratio",
    "prefix",
    "tok/s",
    "ttft p50 ms",
    "itl p50 ms",
    "itl p95 ms",
    "queue p95 ms",
    "evictions",
    "max/request",
    "recomputed",
    "hit tokens",
    "forwards",
    "forward ms",
    "execute ms",
    "reserve ms",
    "dispatch ms",
    "wait ms",
    "peak blocks",
)


def format_decode(comparisons: list[dict]) -> str:
    return format_table(
        ("lengths", "batch", "reference tok/s", "batched tok/s", "speedup"),
        (
            (
                item["shape"],
                item["batched"]["request_count"],
                item["reference"]["input_tokens_per_second"],
                item["batched"]["input_tokens_per_second"],
                f"{item['speedup']:.2f}x",
            )
            for item in comparisons
        ),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("hybrid", "full", "recurrent"), default="hybrid"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workload", choices=(*TRACES, "all"), default="short")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[8])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("isolated", "split", "mixed"),
        default=["isolated", "split", "mixed"],
    )
    parser.add_argument(
        "--cache-blocks",
        type=int,
        nargs="+",
        help="cache sizes to compare; default is ample except for 'capacity'",
    )
    parser.add_argument(
        "--output-cap-ratios",
        type=float,
        nargs="+",
        default=[1.0],
        help="max_new_tokens as multiples of each request's real output length",
    )
    parser.add_argument(
        "--max-active", type=int, default=4, help="active and per-forward requests"
    )
    parser.add_argument(
        "--prefix-caching",
        nargs="+",
        choices=("off", "on"),
        default=["off"],
        help="prefix caching settings to compare",
    )
    parser.add_argument("--decode-only", action="store_true")
    parser.add_argument(
        "--profile-kernels",
        action="store_true",
        help="add one profiled trial per trace and report time per kernel",
    )
    parser.add_argument(
        "--json", action="store_true", help="print every trial as JSON lines"
    )
    parser.add_argument("--decode-batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--decode-iterations", type=int, default=12)
    parser.add_argument("--ttft-target-ms", type=float, default=100.0)
    parser.add_argument("--itl-target-ms", type=float, default=50.0)
    args = parser.parse_args()
    if args.repeats < 1 or any(size < 1 for size in args.chunk_sizes):
        parser.error("repeats and chunk sizes must be positive")
    if args.decode_iterations < 1 or any(size < 1 for size in args.decode_batch_sizes):
        parser.error("decode iterations and batch sizes must be positive")
    if any(ratio < 1 for ratio in args.output_cap_ratios):
        parser.error("output cap ratios must be at least 1")
    if args.decode_only and args.profile_kernels:
        parser.error("--profile-kernels applies to generation traces")
    torch.set_num_threads(1)
    model = make_model(args.model, args.device)
    if args.decode_only:
        comparisons = compare_decode(
            model, args.decode_batch_sizes, args.decode_iterations
        )
        if not args.json:
            print(f"{args.model} model on {args.device}, decode only\n")
            print(format_decode(comparisons))
            return
        for comparison in comparisons:
            print(
                json.dumps({"model": args.model, "device": args.device, **comparison})
            )
        return
    # The burst pool completes two "capacity" requests of the selected model.
    pressure_blocks = 2 if args.model == "recurrent" else 14
    workloads = (
        TRACES if args.workload == "all" else {args.workload: TRACES[args.workload]}
    )
    if args.json:
        print(
            json.dumps(
                {
                    "model": args.model,
                    "device": args.device,
                    "ttft_target_ms": args.ttft_target_ms,
                    "itl_target_ms": args.itl_target_ms,
                    "itl_target_definition": "every gap per completed request",
                    "warmup_trials": 1,
                    "timing": "host wall clock through stream-event retirement; includes submission overhead",
                }
            )
        )
    else:
        print(f"{args.model} model on {args.device}, median of {args.repeats} trials")
    for workload, trace in workloads.items():
        rows = []
        kernel_tables = []
        default_blocks = pressure_blocks if workload == "capacity" else 128
        for chunk_size, pool_blocks, cap_ratio, prefix_caching in product(
            args.chunk_sizes,
            args.cache_blocks or [default_blocks],
            args.output_cap_ratios,
            args.prefix_caching,
        ):
            for mode in args.modes:
                run_trial = partial(
                    run_trace,
                    model,
                    trace,
                    mode,
                    workload,
                    chunk_size,
                    args.ttft_target_ms / 1000,
                    args.itl_target_ms / 1000,
                    pool_blocks,
                    cap_ratio,
                    args.max_active,
                    prefix_caching == "on",
                )
                run_trial()
                trials = [run_trial() for _ in range(args.repeats)]
                rows.append(summarize_trials(trials))
                if args.json:
                    for repeat, trial in enumerate(trials):
                        print(json.dumps({"repeat": repeat, **trial}))
                if args.profile_kernels:
                    # Separate trial: profiling slows the timings above.
                    with torch.profiler.profile() as profiler:
                        run_trial()
                    records = kernel_records(profiler)
                    kernel_tables.append(
                        f"{mode}, chunk {chunk_size}, cache {pool_blocks}, "
                        f"cap ratio {cap_ratio:g}, prefix caching {prefix_caching}\n"
                        f"{format_kernels(records)}"
                    )
                    if args.json:
                        print(
                            json.dumps(
                                {
                                    "mode": mode,
                                    "workload": workload,
                                    "chunk_size": chunk_size,
                                    "cache_blocks": pool_blocks,
                                    "output_cap_ratio": cap_ratio,
                                    "prefix_caching": prefix_caching == "on",
                                    "kernels": [asdict(record) for record in records],
                                }
                            )
                        )
        if not args.json:
            print(f"\n== {workload} ==\n{format_table(TRIAL_HEADERS, rows)}")
            for table in kernel_tables:
                print(f"\nkernels: {table}")


if __name__ == "__main__":
    main()
