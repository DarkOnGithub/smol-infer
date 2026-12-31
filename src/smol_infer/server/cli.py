"""Serve one model over an OpenAI-compatible HTTP API."""

import argparse
import os

from smol_infer.cli_common import add_model_arguments, load_engine, load_stop_token_ids
from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.model import load_tokenizer

_DEFAULT_SCHEDULER = SchedulerConfig()


def add_server_arguments(parser: argparse.ArgumentParser) -> None:
    parser.epilog = "Set SMOL_API_KEY to require that key from clients."
    parser.formatter_class = argparse.ArgumentDefaultsHelpFormatter
    add_model_arguments(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=_DEFAULT_SCHEDULER.max_seq_len,
        help="prompt and output tokens",
    )
    parser.add_argument(
        "--max-requests", type=int, default=8, help="requests generating at once"
    )
    parser.add_argument(
        "--cache-tokens", type=int, default=16384, help="shared by all requests"
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=_DEFAULT_SCHEDULER.prefill_chunk_size,
        help="prompt tokens per step; more read prompts faster, but interrupt other "
        "requests for longer",
    )
    parser.add_argument(
        "--prefix-caching", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--state-snapshots",
        type=int,
        default=CacheConfig.num_state_snapshots,
        help="recurrent states saved for prefix caching; each can take over 50 MB",
    )


def serve(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.cache_tokens < args.max_seq_len:
        parser.error("--cache-tokens must be at least --max-seq-len")

    import uvicorn

    from smol_infer.server.app import create_app

    tokenizer = load_tokenizer(args.model)
    token_budget = max(_DEFAULT_SCHEDULER.max_forward_tokens, args.chunk_tokens)
    engine = load_engine(
        args,
        SchedulerConfig(
            max_active_requests=args.max_requests,
            max_round_tokens=token_budget,
            max_forward_tokens=token_budget,
            max_prefill_tokens=args.chunk_tokens,
            prefill_chunk_size=args.chunk_tokens,
            max_seq_len=args.max_seq_len,
        ),
        cache_tokens=args.cache_tokens,
        prefix_caching=args.prefix_caching,
        state_snapshots=args.state_snapshots,
    )
    app = create_app(
        engine,
        tokenizer,
        args.model,
        os.environ.get("SMOL_API_KEY"),
        load_stop_token_ids(args.model),
    )
    # Do not let an open stream hold up Ctrl+C.
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_server_arguments(parser)
    serve(parser, parser.parse_args())


if __name__ == "__main__":
    main()
