from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate, chain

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


class FlashInferPagedAttention(PagedAttention):
    """Read cache blocks in place through FlashInfer's planned kernels.

    Each executor owns a 128 MiB device workspace, so share one across layers.
    The first decode and first prefill for a new spec compile a kernel, which
    FlashInfer caches on disk.
    """

    def __init__(self, spec: PagedAttentionSpec) -> None:
        # Importing FlashInfer takes seconds; only pay for it when it is used.
        import flashinfer

        self.spec = spec
        workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=spec.device)
        # Only one of them is planned at a time, so they can share a workspace.
        self._decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD")
        self._prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")
        self._planned = self._decode

    @profiled("paged_attention.flashinfer.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        spec = self.spec
        block_counts = [
            (seq_len + spec.block_size - 1) // spec.block_size for seq_len in seq_lens
        ]
        block_ids = list(
            chain.from_iterable(
                blocks[:count] for blocks, count in zip(block_tables, block_counts)
            )
        )
        # The planner reads these on the host, so they stay CPU tensors.
        block_offsets = torch.tensor([0, *accumulate(block_counts)], dtype=torch.int32)
        last_block_lens = torch.tensor(
            [(seq_len - 1) % spec.block_size + 1 for seq_len in seq_lens],
            dtype=torch.int32,
        )
        indices = upload(block_ids, spec.device, torch.int32)

        if all(query_len == 1 for query_len in query_lens):
            self._planned = self._decode
            self._decode.plan(
                block_offsets,
                indices,
                last_block_lens,
                spec.num_heads,
                spec.num_kv_heads,
                spec.head_dim,
                spec.block_size,
                q_data_type=spec.dtype,
                kv_data_type=spec.dtype,
                sm_scale=spec.scale,
            )
            return
        self._planned = self._prefill
        self._prefill.plan(
            torch.tensor([0, *accumulate(query_lens)], dtype=torch.int32),
            block_offsets,
            indices,
            last_block_lens,
            spec.num_heads,
            spec.num_kv_heads,
            spec.head_dim,
            spec.block_size,
            causal=True,
            q_data_type=spec.dtype,
            kv_data_type=spec.dtype,
            sm_scale=spec.scale,
        )

    @profiled("paged_attention.flashinfer.run")
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        return self._planned.run(query, (key_cache, value_cache))


@register_kernel(name="paged_attention", variant="flashinfer", backends={"cuda"})
def flashinfer_paged_attention(spec: PagedAttentionSpec) -> PagedAttention:
    """Create the FlashInfer executor."""
    return FlashInferPagedAttention(spec)
