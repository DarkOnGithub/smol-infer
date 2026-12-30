"""Compare decoding speed with and without drafts on real prompts.

Acceptance depends on the text, so unlike the other benchmarks this one needs
real prompts and checkpoints. Requests start together and decode greedily.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from time import perf_counter

import torch
from transformers import AutoTokenizer

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import (
    Drafter,
    GenerationEngine,
    create_drafter,
)
from smol_infer.model import BaseModel, load_model

PROMPTS = [
    "Explain how a hash map works and when it is slow.",
    "Write a Python function that merges two sorted lists, with a docstring.",
    "A train travels 180 km in 2.5 hours. What is its average speed in m/s?",
    "Summarize the causes of the First World War in five bullet points.",
    "Write a short story about a lighthouse keeper who finds a message.",
    "Implement binary search in C and explain its invariant.",
    "What are the differences between TCP and UDP?",
    "Solve for x: 3x^2 - 12x + 9 = 0. Show every step.",
]
BLOCK_SIZE = 16


def run(
    model: BaseModel,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    drafter: Drafter | None,
    config: CacheConfig,
) -> tuple[float, float, list[list[int]]]:
    """Return decoded tokens per second, acceptance, and the outputs.

    Runs everything twice, because the first pass records device graphs.
    """
    manager = CacheManager(
        model.cache_layers(), config, device=next(model.parameters()).device
    )
    engine = GenerationEngine(model, manager, SchedulerConfig(), drafter=drafter)
    for _ in range(2):
        states = [
            engine.submit(str(index), prompt, max_new_tokens)
            for index, prompt in enumerate(prompts)
        ]
        while any(not state.output_token_ids for state in states):
            engine.step()
        started_with = sum(len(state.output_token_ids) for state in states)
        started_at = perf_counter()
        while engine.has_pending:
            engine.step()
        elapsed = perf_counter() - started_at
    engine.close()
    produced = sum(len(state.output_token_ids) for state in states) - started_with
    drafted = sum(state.stats.drafted_tokens for state in states)
    accepted = sum(state.stats.accepted_tokens for state in states)
    outputs = [state.output_token_ids for state in states]
    return produced / elapsed, accepted / max(drafted, 1), outputs


def measure(
    model: BaseModel,
    groups: Sequence[Sequence[Sequence[int]]],
    max_new_tokens: int,
    make_drafter: Callable[[], Drafter | None],
    config: CacheConfig,
) -> tuple[float, float, list[list[int]]]:
    """Average :func:`run` over groups of prompts that start together."""
    results = [
        run(model, group, max_new_tokens, make_drafter(), config) for group in groups
    ]
    speeds, rates, outputs = zip(*results)
    # Every group produces about as many tokens, so average their times.
    speed = len(speeds) / sum(1 / speed for speed in speeds)
    return speed, sum(rates) / len(rates), [x for group in outputs for x in group]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--gguf", help="quantized weights of the target")
    parser.add_argument("--num-drafts", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()

    device, dtype = torch.device("cuda"), torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [
        tokenizer(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
        ).input_ids
        for prompt in PROMPTS
    ]
    target = load_model(args.model, device, dtype, gguf=args.gguf, mtp=True)

    print("| batch | drafts | tokens/s | speedup | accepted | same output |")
    print("| --- | --- | --- | --- | --- | --- |")
    length = max(map(len, prompts)) + args.max_new_tokens + max(args.num_drafts)
    for batch_size in args.batch_sizes:
        config = CacheConfig(
            num_blocks=batch_size * -(-length // BLOCK_SIZE),
            block_size=BLOCK_SIZE,
            max_requests=batch_size,
        )
        # The same prompts for every batch size, in groups that start together.
        groups = [
            prompts[start : start + batch_size]
            for start in range(0, len(prompts), batch_size)
        ][: 4 if batch_size == 1 else 1]

        baseline, _, expected = measure(
            target, groups, args.max_new_tokens, lambda: None, config
        )
        print(f"| {batch_size} | 0 | {baseline:.1f} | 1.00x | | |", flush=True)
        for num_drafts in args.num_drafts:
            speed, rate, outputs = measure(
                target,
                groups,
                args.max_new_tokens,
                lambda count=num_drafts: create_drafter(target, count),
                config,
            )
            same = sum(a == b for a, b in zip(outputs, expected))
            print(
                f"| {batch_size} | {num_drafts} | {speed:.1f} "
                f"| {speed / baseline:.2f}x | {rate:.0%} "
                f"| {same} of {len(expected)} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
