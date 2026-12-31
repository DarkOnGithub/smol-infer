"""Generate text locally or serve an OpenAI-compatible API."""

import argparse
from math import ceil
from typing import cast

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.sampling_params import SamplingParams
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.config.utils import get_stop_token_ids
from smol_infer.device import default_device
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import load_model, load_tokenizer
from smol_infer.server.cli import (
    CACHE_BLOCK_SIZE,
    add_model_arguments,
    add_server_arguments,
    load_stop_token_ids,
    serve,
)


def _generate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    try:
        sampling = SamplingParams(args.temperature, args.top_p, args.seed)
    except ValueError as error:
        parser.error(str(error))

    tokenizer = load_tokenizer(args.model)
    if args.raw:
        tokens = tokenizer(args.prompt).input_ids
    else:
        tokens = cast(
            list[int],
            tokenizer.apply_chat_template(
                [{"role": "user", "content": args.prompt}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=False,
            ),
        )
    if not tokens:
        parser.error("the prompt must contain at least one token")

    device, dtype = default_device()
    model = load_model(args.model, device, dtype, gguf=args.gguf)
    stop_ids = get_stop_token_ids(tokenizer, model.model_config.get_text_config())
    stop_ids = stop_ids.union(load_stop_token_ids(args.model))
    length = len(tokens) + args.max_tokens
    cache = CacheManager(
        model.cache_layers(),
        CacheConfig(
            num_blocks=ceil(length / CACHE_BLOCK_SIZE),
            block_size=CACHE_BLOCK_SIZE,
            max_requests=1,
        ),
        device=device,
    )
    engine = GenerationEngine(
        model,
        cache,
        SchedulerConfig(max_active_requests=1, max_prefill_requests=1, max_seq_len=length),
    )
    try:
        state = engine.submit("main", tokens, args.max_tokens, stop_ids, sampling=sampling)
        while engine.has_pending:
            engine.step()
        print(tokenizer.decode(state.output_token_ids, skip_special_tokens=True))
    finally:
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve", help="start the OpenAI-compatible HTTP API")
    add_server_arguments(server)
    generate = commands.add_parser(
        "generate",
        help="answer one prompt and exit",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_model_arguments(generate)
    generate.add_argument("-p", "--prompt", required=True, help="user message")
    generate.add_argument("--raw", action="store_true", help="skip the chat template")
    generate.add_argument("--max-tokens", type=int, default=128, help="output token cap")
    generate.add_argument("--temperature", type=float, default=0.0, help="0 for greedy")
    generate.add_argument("--top-p", type=float, default=1.0, help="nucleus probability")
    generate.add_argument("--seed", type=int, help="sampling seed")
    args = parser.parse_args()
    if args.command == "serve":
        serve(server, args)
    else:
        _generate(generate, args)
