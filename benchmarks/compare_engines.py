"""Compare our engine with Hugging Face, vLLM, and llama.cpp, and track results.

Run with ``uv run bench-engines``. Engines run one at a time, each in its own
process, on the same prompts and limits; see ``engine_worker`` for how each is
driven. Every run is appended to a history file. Reports use the latest result of
each engine, so after a change to ours, ``--engines smol`` is enough to compare
it with its previous result and with the other engines. ``--engines`` without
names only prints the report.

``--drafts 0 2`` compares speculative decoding with each model's MTP head instead.
How often drafts are right depends on the text, so this uses prompts that ask
about source code rather than the repeated text of the other workloads.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from statistics import median, quantiles
from sysconfig import get_path

from benchmarks.compare_hf import make_prompts
from benchmarks.engine_worker import ENGINES, Limits
from smol_infer.model import load_tokenizer
from tools.report import format_table

ROOT = Path(__file__).parent
TOOLS = Path.home() / ".cache" / "smol-infer-bench"
OURS = "smol"
MIXED_LENGTHS = (32, 1024, 128, 2048, 64, 512, 256, 128)
# Standard library modules to ask about, and what to ask.
SOURCES = (
    "heapq",
    "textwrap",
    "statistics",
    "fractions",
    "shlex",
    "queue",
    "difflib",
    "calendar",
    "csv",
    "graphlib",
    "gettext",
    "random",
    "zipapp",
    "tempfile",
    "configparser",
    "copy",
)
TASKS = (
    "Explain in plain English what this code does.",
    "Write unit tests for this code.",
    "List possible bugs or edge cases in this code.",
    "Rewrite the first function in JavaScript.",
    "Write a short tutorial for beginners about this module.",
    "Describe the algorithms used here and their complexity.",
    "Suggest three improvements and show the changed code.",
    "Write a dialogue in which two engineers review this code.",
)


@dataclass(frozen=True)
class Metric:
    title: str
    higher_is_better: bool

    def speedup(self, value: float | None, base: float | None) -> float | None:
        """How many times better ``value`` is than ``base``."""
        if value is None or base is None:
            return None
        return value / base if self.higher_is_better else base / value


METRICS = {
    "ttft_ms": Metric("time to first token, median over requests (ms)", False),
    "prefill_tps": Metric("prompt tokens/s until every request has output", True),
    "decode_tps": Metric("output tokens/s while every request decodes", True),
    "gap_p99_ms": Metric("99th percentile gap between a request's tokens (ms)", False),
    "total_tps": Metric("output tokens/s, start to finish", True),
}


@dataclass(frozen=True)
class Workload:
    """Requests submitted at once; ``prompt`` is None for mixed lengths."""

    requests: int
    prompt: int | None
    new_tokens: int

    @property
    def name(self) -> str:
        return f"{self.requests} x {self.prompt or 'mixed'}"

    @property
    def cache_tokens(self) -> int:
        """Tokens to cache if every request runs at once."""
        lengths = (
            [
                MIXED_LENGTHS[index % len(MIXED_LENGTHS)]
                for index in range(self.requests)
            ]
            if self.prompt is None
            else [self.prompt] * self.requests
        )
        return sum(lengths) + self.requests * self.new_tokens

    def prompts(self, tokenizer) -> list[list[int]]:
        if self.prompt is not None:
            return make_prompts(tokenizer, self.requests, self.prompt)
        longest = make_prompts(tokenizer, self.requests, max(MIXED_LENGTHS))
        return [
            prompt[: MIXED_LENGTHS[index % len(MIXED_LENGTHS)]]
            for index, prompt in enumerate(longest)
        ]


def make_task_prompts(tokenizer, requests: int, length: int) -> list[list[int]]:
    """Ask different questions about different code, in ``length`` tokens each."""
    prompts = []
    for index in range(requests):
        path = Path(get_path("stdlib"), f"{SOURCES[index % len(SOURCES)]}.py")
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"<code>\n\n{TASKS[index % len(TASKS)]}"}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        before, after = (tokenizer(part)["input_ids"] for part in chat.split("<code>"))
        code = tokenizer(path.read_text())["input_ids"]
        prompts.append([*before, *code[: length - len(before) - len(after)], *after])
        if len(prompts[-1]) != length:
            raise ValueError(f"{path.name} is too short for {length} tokens")
    return prompts


def summarize(prompts: list[list[int]], times: list[list[float]]) -> dict:
    """Reduce token arrival times to :data:`METRICS`."""
    first = [request[0] for request in times]
    gaps = [after - before for request in times for before, after in pairwise(request)]
    # Prefill and draining batches would otherwise dilute the decode rate.
    start, stop = max(first), min(request[-1] for request in times)
    decoded = sum(start < time <= stop for request in times for time in request)
    return {
        "ttft_ms": median(first) * 1000,
        "prefill_tps": sum(map(len, prompts)) / max(first),
        "decode_tps": decoded / (stop - start) if stop > start else None,
        "gap_p99_ms": quantiles(gaps, n=100, method="inclusive")[-1] * 1000,
        "total_tps": sum(map(len, times)) / max(request[-1] for request in times),
        "seconds": max(request[-1] for request in times),
    }


def matching_fraction(tokens: list[list[int]], reference: list[list[int]]) -> float:
    """Fraction of tokens before each request first differs from the reference."""
    matching = 0
    for ours, theirs in zip(tokens, reference):
        pairs = enumerate(zip(ours, theirs))
        matching += next((i for i, (a, b) in pairs if a != b), len(theirs))
    return matching / sum(map(len, reference))


def query_gpu(fields: str) -> list[str]:
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    output = subprocess.run(command, capture_output=True, text=True, check=True)
    return output.stdout.splitlines()[0].split(", ")


def git_revision() -> str:
    command = ["git", "describe", "--always", "--dirty", "--exclude=*"]
    output = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=True
    )
    return output.stdout.strip()


def run_engine(
    engine: str,
    limits: Limits,
    python: str,
    workloads: Sequence[tuple[Workload, list[list[int]]]],
    repeats: int,
    log_path: Path,
) -> Iterator[tuple[Workload, list[list[int]], dict]]:
    """Yield each workload's output tokens and median run, after one warmup."""
    with log_path.open("w") as log:
        worker = subprocess.Popen(
            [python, str(ROOT / "engine_worker.py"), engine],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            cwd=ROOT.parent,
        )

        def ask(message: dict) -> dict:
            print(json.dumps(message), file=worker.stdin, flush=True)
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError(f"{engine} exited; see {log_path}")
            return json.loads(line)

        try:
            version = ask(asdict(limits))["version"]
            for workload, prompts in workloads:
                message = {"prompts": prompts, "new_tokens": workload.new_tokens}
                runs = []
                for _ in range(repeats + 1):
                    reply = ask(message)
                    if "error" in reply:
                        print(f"{engine}, {workload.name}: {reply['error']}")
                        break
                    if any(len(x) != workload.new_tokens for x in reply["tokens"]):
                        raise RuntimeError(f"{engine} returned the wrong output length")
                    summary = summarize(prompts, reply["times"])
                    if "drafted" in reply:
                        summary["acceptance"] = reply["accepted"] / reply["drafted"]
                    runs.append((summary, reply["tokens"]))
                else:
                    clock, temperature, memory = query_gpu(
                        "clocks.sm,temperature.gpu,memory.used"
                    )
                    runs = sorted(runs[1:], key=lambda run: run[0]["seconds"])
                    result, tokens = runs[repeats // 2]
                    yield (
                        workload,
                        tokens,
                        result
                        | {
                            "seconds_range": [
                                runs[0][0]["seconds"],
                                runs[-1][0]["seconds"],
                            ],
                            "version": version,
                            "clock_mhz": int(clock),
                            "temperature": int(temperature),
                            # Of the whole GPU, including weights and unused cache.
                            "memory_mib": int(memory),
                        },
                    )
        finally:
            worker.stdin.close()
            worker.wait()


def report(history: list[dict], workloads: Sequence[Workload], setup: dict) -> str:
    """Tabulate the latest results, our change since the last run, and our gaps."""
    latest: dict[tuple[str, Workload], dict] = {}
    previous: dict[Workload, dict] = {}
    for row in history:
        if any(row.get(key) != value for key, value in setup.items()):
            continue
        workload = Workload(**row["workload"])
        if row["engine"] == OURS and (OURS, workload) in latest:
            previous[workload] = latest[OURS, workload]
        latest[row["engine"], workload] = row

    others = [engine for engine in ENGINES if engine != OURS]
    sections, gaps = [], []
    for name, metric in METRICS.items():
        rows = []
        for workload in workloads:
            values = {
                engine: latest[engine, workload][name]
                for engine in ENGINES
                if (engine, workload) in latest
                and latest[engine, workload][name] is not None
            }

            best = max if metric.higher_is_better else min
            # generate() never prefills beside decoding, so its gaps are not comparable.
            rivals = [
                engine
                for engine in others
                if engine in values and (engine, name) != ("hf", "gap_p99_ms")
            ]
            rival = best(rivals, key=values.__getitem__) if rivals else None
            ours = values.get(OURS)
            against_best = metric.speedup(ours, values.get(rival))
            before = metric.speedup(ours, previous.get(workload, {}).get(name))
            rows.append(
                (
                    workload.name,
                    ours,
                    None if before is None else f"{before:.2f}x",
                    *(values.get(engine) for engine in others),
                    None if against_best is None else f"{against_best:.2f}x",
                )
            )
            if against_best is not None and against_best < 1:
                gaps.append((against_best, name, workload.name, rival))
        headers = ("requests x prompt", OURS, "vs last", *others, "vs best other")
        sections.append(f"{metric.title}\n\n{format_table(headers, rows)}")
    if gaps:
        table = format_table(
            ("metric", "requests x prompt", "best", "smol vs best"),
            (
                (name, workload, rival, f"{ratio:.2f}x")
                for ratio, name, workload, rival in sorted(gaps)[:12]
            ),
        )
        sections.append(f"where {OURS} is furthest behind\n\n{table}")
    return "\n\n".join(sections)


def report_drafts(
    history: list[dict], workloads: Sequence[Workload], setup: dict, drafts: list[int]
) -> str:
    """Tabulate the latest results of every engine and number of drafts."""
    latest = {
        (Workload(**row["workload"]), row["engine"], row["drafts"]): row
        for row in history
        if "drafts" in row
        and all(row.get(key) == value for key, value in setup.items())
    }
    columns = [
        (engine, count)
        for engine in ENGINES
        for count in drafts
        if any((workload, engine, count) in latest for workload in workloads)
    ]
    titles = {name: metric.title for name, metric in METRICS.items()}
    titles["acceptance"] = "fraction of drafts accepted"
    sections = []
    for name, title in titles.items():
        rows = [
            (
                workload.name,
                *(latest.get((workload, *column), {}).get(name) for column in columns),
            )
            for workload in workloads
        ]
        headers = ("requests x prompt", *(f"{x} +{count}" for x, count in columns))
        sections.append(f"{title}\n\n{format_table(headers, rows)}")
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument(
        "--engines", nargs="*", choices=tuple(ENGINES), default=list(ENGINES)
    )
    parser.add_argument("--requests", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument(
        "--prompt-lengths", type=int, nargs="+", default=[128, 512, 2048]
    )
    parser.add_argument(
        "--mixed",
        type=int,
        default=32,
        help="requests in an extra workload of unequal prompts; 0 skips it",
    )
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--token-budget", type=int, default=4096, help="most tokens per forward"
    )
    parser.add_argument(
        "--cache-tokens",
        type=int,
        help="limit our cache and llama.cpp's, and skip workloads that need more "
        "tokens at once",
    )
    parser.add_argument("--history", type=Path, default=ROOT / "results/engines.jsonl")
    parser.add_argument("--vllm-python", default=str(TOOLS / "vllm/bin/python"))
    parser.add_argument(
        "--llama-server", default=str(TOOLS / "llama.cpp/build/bin/llama-server")
    )
    parser.add_argument("--gguf", help="local GGUF weights of the same model")
    parser.add_argument(
        "--quantized",
        action="store_true",
        help="load --gguf in our engine too, and compare only with llama.cpp",
    )
    parser.add_argument(
        "--quantized-linear", help="kernel variant for --quantized, like triton_int8"
    )
    parser.add_argument("--ubatch", type=int, default=2048, help="llama.cpp's -ub")
    parser.add_argument(
        "--vllm-gpu-memory", type=float, default=0.7, help="fraction vLLM may use"
    )
    parser.add_argument(
        "--drafts",
        type=int,
        nargs="+",
        help="tokens to draft per step with the model's MTP head; 0 is none",
    )
    args = parser.parse_args()
    if args.drafts:
        # Neither can serve these workloads.
        args.mixed = 0
        args.engines = [engine for engine in args.engines if engine != "hf"]
    if args.new_tokens < 3:
        parser.error("--new-tokens must be at least 3 to time gaps")
    if args.gguf is None and (args.quantized or "llama.cpp" in args.engines):
        parser.error("llama.cpp and --quantized need --gguf")
    if args.quantized and not {OURS, "llama.cpp"}.issuperset(args.engines):
        parser.error("--quantized only supports --engines smol llama.cpp")

    workloads = [
        Workload(requests, prompt, args.new_tokens)
        for requests in args.requests
        for prompt in args.prompt_lengths
    ]
    longest = max(args.prompt_lengths)
    if args.mixed:
        workloads.append(Workload(args.mixed, None, args.new_tokens))
        longest = max(longest, *MIXED_LENGTHS)
    if args.cache_tokens is not None:
        workloads = [x for x in workloads if x.cache_tokens <= args.cache_tokens]
    limits = Limits(
        model=args.model,
        max_requests=max(args.requests),
        max_seq_len=longest + args.new_tokens,
        token_budget=args.token_budget,
        gguf=args.gguf or "",
        quantized=args.quantized,
        quantized_linear=args.quantized_linear,
        llama_server=args.llama_server,
        ubatch=args.ubatch,
        gpu_memory=args.vllm_gpu_memory,
        cache_tokens=args.cache_tokens,
    )
    setup = {
        "gpu": query_gpu("name")[0],
        "model": args.model,
        "token_budget": args.token_budget,
        # None for the unquantized weights that every engine can load.
        "weights": Path(args.gguf).name if args.quantized else None,
    }
    args.history.parent.mkdir(parents=True, exist_ok=True)
    args.history.touch()
    history = [json.loads(line) for line in args.history.read_text().splitlines()]

    if args.engines:
        tokenizer = load_tokenizer(args.model)
        prepared = [
            (
                workload,
                make_task_prompts(tokenizer, workload.requests, workload.prompt)
                if args.drafts
                else workload.prompts(tokenizer),
            )
            for workload in workloads
        ]
        revision = git_revision()
        outputs: dict[Workload, list[list[int]]] = {}
        runs = [(x, count) for x in args.engines for count in args.drafts or [None]]
        for engine, drafts in runs:
            python = args.vllm_python if engine == "vllm" else sys.executable
            log_path = args.history.parent / f"{engine}.log"
            results = run_engine(
                engine,
                replace(limits, drafts=drafts or 0),
                python,
                prepared,
                args.repeats,
                log_path,
            )
            for workload, tokens, result in results:
                # The first engine run is the reference for the others.
                reference = outputs.setdefault(workload, tokens)
                row = {
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                    "revision": revision,
                    "engine": engine,
                    "workload": asdict(workload),
                    **setup,
                    **result,
                    "matching": matching_fraction(tokens, reference),
                }
                if drafts is not None:
                    row["drafts"] = drafts
                history.append(row)
                with args.history.open("a") as file:
                    print(json.dumps(row), file=file)
                low, high = row["seconds_range"]
                label = engine if drafts is None else f"{engine} +{drafts}"
                print(
                    f"{label}, {workload.name}: {row['seconds']:.2f} s "
                    f"[{low:.2f}, {high:.2f}], {row['clock_mhz']} MHz, "
                    f"{row['temperature']} C, {row['memory_mib']} MiB, "
                    f"{row['matching']:.0%} same tokens",
                    flush=True,
                )
        print()

    weights = f" ({setup['weights']})" if args.quantized else ""
    print(f"{args.model}{weights} on {setup['gpu']}, {args.new_tokens} new tokens\n")
    if args.drafts:
        print(report_drafts(history, workloads, setup, args.drafts))
    else:
        history = [row for row in history if "drafts" not in row]
        print(report(history, workloads, setup))


if __name__ == "__main__":
    main()
