"""Score token sequences with vLLM for ``tools.parity``, in vLLM's own environment.

Run by path with one JSON request on stdin, so it imports only the standard library,
vLLM, and what vLLM needs. Writes ``logprobs`` of every token and greedy ``tokens``
with ``torch.save``.
"""

import json
import sys


def main() -> None:
    import torch
    from vllm import LLM, SamplingParams

    request = json.loads(sys.stdin.readline())
    vocab = request["vocab"]
    options = {
        "dtype": request["dtype"],
        "language_model_only": True,
        "skip_tokenizer_init": True,
        "max_model_len": request["max_seq_len"],
        "max_num_seqs": 8,
        "gpu_memory_utilization": request["gpu_memory"],
        "enable_prefix_caching": False,
        "max_logprobs": vocab,
    }
    llm = LLM(request["model"], **(options | request["options"]))
    scoring = SamplingParams(
        temperature=0,
        max_tokens=1,
        ignore_eos=True,
        detokenize=False,
        prompt_logprobs=vocab,
    )
    logprobs = []
    # One at a time, as a reference that no batching can affect.
    for sequence in request["sequences"]:
        (output,) = llm.generate({"prompt_token_ids": sequence}, scoring)
        # The first token has no prediction. Entry ``i`` predicts token ``i``.
        rows = torch.full((len(sequence) - 1, vocab), float("-inf"))
        for row, entries in zip(rows, output.prompt_logprobs[1:]):
            ids = torch.tensor(list(entries))
            row[ids] = torch.tensor([entry.logprob for entry in entries.values()])
        logprobs.append(rows)
    outputs = llm.generate(
        [{"prompt_token_ids": prompt} for prompt in request["prompts"]],
        SamplingParams(
            temperature=0,
            max_tokens=request["new_tokens"],
            ignore_eos=True,
            detokenize=False,
        ),
    )
    tokens = [list(output.outputs[0].token_ids) for output in outputs]
    torch.save({"logprobs": logprobs, "tokens": tokens}, request["output"])


if __name__ == "__main__":
    main()
