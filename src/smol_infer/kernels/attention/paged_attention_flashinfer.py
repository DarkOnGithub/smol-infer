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


class _FlashInferFixedDecode(PagedAttention):
    """Decode with a layout kept in fixed buffers, as CUDA graphs require.

    Each one adds an 8 MiB device buffer for its plan.
    """

    def __init__(
        self,
        spec: PagedAttentionSpec,
        workspace: Tensor,
        batch_size: int,
        max_blocks: int,
    ) -> None:
        import flashinfer

        self.spec = spec
        self._workspace = workspace

        def buffer(size: int) -> Tensor:
            return torch.empty(size, dtype=torch.int32, device=spec.device)

        self._wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            "NHD",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=buffer(batch_size + 1),
            paged_kv_indices_buffer=buffer(batch_size * max_blocks),
            paged_kv_last_page_len_buffer=buffer(batch_size),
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
            *_page_layout(spec, block_tables, seq_lens),
            spec.num_heads,
            spec.num_kv_heads,
            spec.head_dim,
            spec.block_size,
            q_data_type=spec.dtype,
            kv_data_type=spec.dtype,
            sm_scale=spec.scale,
        )

    @profiled("paged_attention.flashinfer.run")
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        return self._wrapper.run(query.contiguous(), (key_cache, value_cache))

    def fixed_decode(self, batch_size: int, max_blocks: int) -> PagedAttention:
        return _FlashInferFixedDecode(
            self.spec, self._workspace, batch_size, max_blocks
        )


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
        self._workspace = workspace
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
        layout = _page_layout(spec, block_tables, seq_lens)

        if all(query_len == 1 for query_len in query_lens):
            self._planned = self._decode
            self._decode.plan(
                *layout,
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
            *layout,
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
        # The kernels assume a dense layout; Hugging Face models pass transposes.
        return self._planned.run(query.contiguous(), (key_cache, value_cache))

    def fixed_decode(self, batch_size: int, max_blocks: int) -> PagedAttention:
        return _FlashInferFixedDecode(
            self.spec, self._workspace, batch_size, max_blocks
        )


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
