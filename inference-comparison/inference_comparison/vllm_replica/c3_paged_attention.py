"""PagedAttention backend: run TinyLLM with its KV living in PagedKVCache blocks.

Each step writes the new tokens' K/V into the sequence's blocks, gathers the
whole prefix back through the block table, and runs the same causal attention
as DenseBackend. If paging, block sharing or position math is wrong anywhere,
the logits drift from the dense reference, which is what the tests check.

A real PagedAttention kernel reads K/V straight from the blocks inside the
attention loop instead of gathering them first. The gather keeps this readable;
the memory layout and indexing are the same.
"""
from __future__ import annotations

import torch

from shared.mini_llm import SeqContext, causal_attention
from vllm_replica.c1_paged_kv_cache import PagedKVCache


class PagedAttentionBackend:

    def __init__(self, cache: PagedKVCache):
        self.cache = cache

    def attention(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor,
                  v: torch.Tensor, ctx: SeqContext) -> torch.Tensor:
        total_length = ctx.start_pos + q.shape[0]
        # All layers share one block table, so growing it is idempotent after
        # the first layer of a step.
        self.cache.ensure_capacity(ctx.seq_id, total_length)
        self.cache.write(ctx.seq_id, layer_idx, ctx.start_pos, k, v)
        k_all, v_all = self.cache.read(ctx.seq_id, layer_idx, total_length)
        return causal_attention(q, k_all, v_all, n_prefix=ctx.start_pos)

    def free(self, seq_id: int) -> None:
        self.cache.free(seq_id)
