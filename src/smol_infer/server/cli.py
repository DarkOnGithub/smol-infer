"""Serve one model over an OpenAI-compatible HTTP API."""

import argparse
import os

import uvicorn
from transformers import GenerationConfig

from smol_infer.config.cache_config import CacheConfig
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.device import default_device
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation import GenerationEngine
from smol_infer.model import load_model, load_tokenizer
from smol_infer.server.app import create_app

CACHE_BLOCK_SIZE = 16
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


def load_stop_token_ids(model_id: str) -> list[int]:
    """Return the end tokens that only a checkpoint's generation config lists.

    Gemma 4 ends its turns with one of them.
    """
    try:
        stop_ids = GenerationConfig.from_pretrained(model_id).eos_token_id
    except OSError:  # The checkpoint has no such file.
        return []
    return [stop_ids] if isinstance(stop_ids, int) else stop_ids or []


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model", nargs="?", default=DEFAULT_MODEL_ID, help="hub ID or local path"
    )
    parser.add_argument("--gguf", help="take the weights from this GGUF file")


def add_server_arguments(parser: argparse.ArgumentParser) -> None:
    parser.epilog = "Set SMOL_API_KEY to require that key from clients."
    parser.formatter_class = argparse.ArgumentDefaultsHelpFormatter
    add_model_arguments(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--max-seq-len", type=int, default=4096, help="prompt and output tokens"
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
        default=512,
        help="prompt tokens per step; more read prompts faster, but interrupt other "
        "requests for longer",
    )
    parser.add_argument(
        "--prefix-caching", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--state-snapshots",
        type=int,
        default=32,
        help="recurrent states saved for prefix caching; each can take over 50 MB",
    )


def serve(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.cache_tokens < args.max_seq_len:
        parser.error("--cache-tokens must be at least --max-seq-len")

    device, dtype = default_device()
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, device, dtype, gguf=args.gguf)
    engine = GenerationEngine(
        model,
        CacheManager(
            model.cache_layers(),
            CacheConfig(
                num_blocks=-(-args.cache_tokens // CACHE_BLOCK_SIZE),
                block_size=CACHE_BLOCK_SIZE,
                max_requests=args.max_requests,
                enable_prefix_caching=args.prefix_caching,
                num_state_snapshots=args.state_snapshots,
                max_chunk_tokens=args.chunk_tokens,
            ),
            device=device,
        ),
        SchedulerConfig(
            max_active_requests=args.max_requests,
            max_round_tokens=max(1024, args.chunk_tokens),
            max_forward_tokens=max(1024, args.chunk_tokens),
            max_prefill_tokens=args.chunk_tokens,
            prefill_chunk_size=args.chunk_tokens,
            max_seq_len=args.max_seq_len,
        ),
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
