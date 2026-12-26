"""Compare our models with Hugging Face on the same weights and prompts.

Run with ``uv run bench-hf [MODEL ...]``, where each model is a hub ID or local
path. ``adapter`` runs the Hugging Face model code on our engine and ``native``
our own implementation, if the architecture has one; ``--list-models`` shows
those. All share one copy of the weights and decode greedily. Checkpoints are
downloaded if not cached.
"""

from __future__ import annotations

import argparse
import gc

import torch
from transformers import AutoTokenizer

from smol_infer.model import registered_models
from smol_infer.telemetry import Telemetry, kernel_records
from tools.hf import load_with_reference
from tools.perf import compare, engine_generator, hf_generator
from tools.report import format_forwards, format_kernels, format_table

TEXT = """A language model generates text one token at a time. Without a cache,
every step would recompute the keys and values of all previous tokens, so the cost
of a step would grow with the length of the text. Caching keeps those tensors in
memory and only processes the newest token. Serving many requests at once makes
better use of the hardware, because one forward pass can advance all of them.
"""


def make_prompts(tokenizer, batch_size: int, length: int) -> list[list[int]]:
    """Cut equal-length prompts from different positions of repeated text."""
    tokens = tokenizer(TEXT)["input_ids"]
    return [
        [tokens[(7 * request + index) % len(tokens)] for index in range(length)]
        for request in range(batch_size)
    ]


def list_models() -> str:
    return format_table(
        ("architecture", "class", "quantization"),
        (
            (
                info.architecture,
                info.model_type.__name__,
                ", ".join(sorted(info.quantization)) or None,
            )
            for info in registered_models()
        ),
    )


def bench_model(model_id: str, args: argparse.Namespace) -> None:
    hf, models = load_with_reference(model_id, args.device, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    generators = {"hf": hf_generator(hf)} | {
        name: engine_generator(
            model,
            paged_attention=args.paged_attention,
            device_graphs=args.device_graphs,
        )
        for name, model in models.items()
    }

    rows = []
    for batch_size in args.batch_sizes:
        for length in args.prompt_lengths:
            prompts = make_prompts(tokenizer, batch_size, length)
            results = compare(generators, prompts, args.new_tokens, args.repeats)
            base = results["hf"]
            for name, run in results.items():
                rows.append(
                    (
                        name,
                        batch_size,
                        length,
                        run.ttft * 1000,
                        run.decode_step * 1000,
                        run.decode_tokens_per_second,
                        None if run.peak_memory is None else run.peak_memory / 2**20,
                        f"{base.ttft / run.ttft:.2f}x",
                        f"{run.decode_tokens_per_second / base.decode_tokens_per_second:.2f}x",
                        f"{run.matching_tokens(base)}/{batch_size * args.new_tokens}",
                    )
                )

    print(f"\n== {model_id} ==")
    print(f"{args.device}, {str(hf.dtype).removeprefix('torch.')}")
    print(f"{args.new_tokens} new tokens, median of {args.repeats} runs")
    print("memory excludes weights; speedups are relative to hf\n")
    print(
        format_table(
            (
                "model",
                "batch",
                "prompt",
                "ttft ms",
                "step ms",
                "decode tok/s",
                "memory MiB",
                "ttft speedup",
                "decode speedup",
                "same tokens",
            ),
            rows,
        )
    )
    if args.profile_kernels:
        prompts = make_prompts(tokenizer, args.batch_sizes[0], args.prompt_lengths[0])
        for name, model in models.items():
            # Replayed graphs run no Python, so their kernels have no labels.
            launch = engine_generator(
                model, paged_attention=args.paged_attention, device_graphs=False
            )
            with torch.inference_mode(), torch.profiler.profile() as profiler:
                launch(prompts, args.new_tokens)
            print(f"\n{name} kernels, including prefill\n")
            print(format_kernels(kernel_records(profiler)))
            # Timed apart from the profiler, which slows every launch.
            telemetry = Telemetry()
            engine_generator(
                model,
                telemetry=telemetry,
                paged_attention=args.paged_attention,
                device_graphs=args.device_graphs,
            )(prompts, args.new_tokens)
            print(f"\n{name} host time per forward, median\n")
            print(format_forwards(telemetry.forwards))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", nargs="*", default=["Qwen/Qwen3.5-0.8B"], metavar="MODEL"
    )
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
        help="auto keeps the checkpoint's dtype",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[32, 256])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--profile-kernels",
        action="store_true",
        help="also report our time per kernel and engine phase "
        "for the first batch and prompt size",
    )
    parser.add_argument(
        "--paged-attention",
        choices=("sdpa", "flashinfer"),
        help="paged_attention kernel variant for our models; "
        "defaults to flashinfer for half precision on CUDA, else sdpa",
    )
    parser.add_argument(
        "--device-graphs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="replay our forwards from device graphs",
    )
    args = parser.parse_args()
    if args.list_models:
        print(list_models())
        return
    if min(*args.batch_sizes, *args.prompt_lengths, args.repeats) < 1:
        parser.error("batch sizes, prompt lengths, and repeats must be positive")
    if args.new_tokens < 2:
        parser.error("--new-tokens must be at least 2 to time decoding")

    for model_id in args.models:
        bench_model(model_id, args)
        # Modules sit in reference cycles; free the weights before the next load.
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
