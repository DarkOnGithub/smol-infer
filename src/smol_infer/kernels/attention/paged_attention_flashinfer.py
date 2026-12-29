from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from itertools import accumulate, chain
from typing import Any

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.kernels.attention.paged_attention import (
    PagedAttention,
    PagedAttentionSpec,
)
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

# FlashInfer's recommended size for merging split key/value chunks.
_WORKSPACE_BYTES = 128 * 1024 * 1024
# Plans of a few tokens per request are small. FlashInfer raises if one is not.
_FIXED_PLAN_BYTES = 1024 * 1024


def _page_layout(
    spec: PagedAttentionSpec,
    block_tables: Sequence[Sequence[int]],
    seq_lens: Sequence[int],
) -> tuple[Tensor, Tensor, Tensor]:
    """Return FlashInfer's block offsets, block IDs, and last block lengths."""
    block_counts = [
        (seq_len + spec.block_size - 1) // spec.block_size for seq_len in seq_lens
    ]
    block_ids = list(
        chain.from_iterable(
            blocks[:count] for blocks, count in zip(block_tables, block_counts)
        )
    )
    # The planner reads the others on the host, so they stay CPU tensors.
    return (
        torch.tensor([0, *accumulate(block_counts)], dtype=torch.int32),
        upload(block_ids, spec.device, torch.int32),
        torch.tensor(
            [(seq_len - 1) % spec.block_size + 1 for seq_len in seq_lens],
            dtype=torch.int32,
        ),
    )


class FlashInferPagedAttention(PagedAttention):
    """Read cache blocks in place through FlashInfer's planned kernels.

    Each executor owns a 128 MiB device workspace, so share one across layers.
    Those returned by :meth:`fixed_decode` borrow it. The first forward for a new
    spec compiles a kernel, which FlashInfer caches on disk.

    Decoding uses the prefill kernels too, which are as fast for single queries.
    FlashInfer's decode wrapper stages each plan in one host buffer without waiting
    for its last copy. Planning again while the device is busy, as consecutive
    drafts do, then corrupts the earlier plan and can hang the device.
    """

    pads_histories = False

    def __init__(self, spec: PagedAttentionSpec) -> None:
        self.spec = spec
        self._workspace = torch.empty(
            _WORKSPACE_BYTES, dtype=torch.uint8, device=spec.device
        )
        # Every plan is used before the next one is copied, in stream order, so
        # recorded executors can share this instead of allocating 8 MiB each.
        self._fixed_plans = torch.empty(
            _FIXED_PLAN_BYTES, dtype=torch.uint8, device=spec.device
        )
        self._wrapper = self._create_wrapper()

    def _create_wrapper(self, **options: Any) -> Any:
        """Create the FlashInfer object that plans and runs, on our workspace."""
        # Importing FlashInfer takes seconds; only pay for it when it is used.
        import flashinfer

        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self._workspace, "NHD", **options
        )

    @profiled("paged_attention.flashinfer.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        spec = self.spec
        self._wrapper.plan(
            torch.tensor([0, *accumulate(query_lens)], dtype=torch.int32),
            *_page_layout(spec, block_tables, seq_lens),
            spec.num_heads,
            spec.num_kv_heads,
            spec.head_dim,
            spec.block_size,
            causal=True,
            # FlashInfer counts the tokens before the query's own.
            window_left=-1 if spec.window is None else spec.window - 1,
            q_data_type=spec.dtype,
            kv_data_type=spec.dtype,
            sm_scale=spec.scale,
        )

    @profiled("paged_attention.flashinfer.run")
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        # The kernels assume a dense layout; Hugging Face models pass transposes.
        return self._wrapper.run(query.contiguous(), (key_cache, value_cache))

    def fixed_decode(
        self, batch_size: int, query_len: int, max_blocks: int
    ) -> PagedAttention:
        def buffer(size: int) -> Tensor:
            return torch.empty(size, dtype=torch.int32, device=self.spec.device)

        fixed = copy(self)
        fixed._wrapper = self._create_wrapper(
            use_cuda_graph=True,
            qo_indptr_buf=buffer(batch_size + 1),
            paged_kv_indptr_buf=buffer(batch_size + 1),
            paged_kv_indices_buf=buffer(batch_size * max_blocks),
            paged_kv_last_page_len_buf=buffer(batch_size),
        )
        fixed._wrapper.reset_workspace_buffer(self._workspace, self._fixed_plans)
        return fixed


@register_kernel(
    name="paged_attention",
    variant="flashinfer",
    backends={"cuda"},
    # FlashInfer cannot compile float32.
    optimized_for={torch.bfloat16, torch.float16},
)
def flashinfer_paged_attention(spec: PagedAttentionSpec) -> PagedAttention:
    """Create the FlashInfer executor."""
    return FlashInferPagedAttention(spec)
