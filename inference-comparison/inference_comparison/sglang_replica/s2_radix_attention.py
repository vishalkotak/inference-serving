"""RadixAttention backend: run TinyLLM with its KV in RadixCache slots.

A request starts by matching its prompt against the tree and locking that prefix, so
only the unmatched tail goes through prefill. When it finishes, every token it fed
through the model is inserted back, so the next turn of the same conversation, or a
request sharing any prefix, picks it up.
"""
from __future__ import annotations

import torch

from shared.mini_llm import SeqContext, causal_attention
from sglang_replica.s1_radix_cache import RadixCache, RadixNode


class RadixAttentionBackend:
    """AttentionBackend over a RadixCache, with the request lifecycle SGLang uses."""

    def __init__(self, cache: RadixCache):
        """Wrap a cache; no requests are running yet."""
        self.cache = cache
        self.sequence_slots: dict[int, list[int]] = {}
        self.locked_nodes: dict[int, RadixNode] = {}

    def start(self, seq_id: int, prompt: list[int]) -> int:
        """Attach the cached prefix of prompt to seq_id and lock it; return how many tokens are already cached."""
        # GOTCHA: match prompt[:-1], never the whole prompt. The last prompt token has to
        # go through the model, or there are no logits to sample the first output from.
        matched_slots, node = self.cache.match_prefix(prompt[:-1])
        self.cache.lock(node)
        self.locked_nodes[seq_id] = node
        # GOTCHA: copy, because this list grows with the request's own slots.
        self.sequence_slots[seq_id] = list(matched_slots)
        return len(matched_slots)

    def attention(self, layer_idx: int, q: torch.Tensor, k: torch.Tensor,
                  v: torch.Tensor, ctx: SeqContext) -> torch.Tensor:
        """Store this step's K/V in fresh slots, then attend over the whole sequence."""
        total_length = ctx.start_pos + q.shape[0]
        slots = self.sequence_slots[ctx.seq_id]
        # GOTCHA: all layers share one slot list, so only the first layer of a step
        # allocates. Allocating per layer would leak a slot set per layer.
        if len(slots) < total_length:
            slots.extend(self.cache.allocate(total_length - len(slots)))
        self.cache.write(slots[ctx.start_pos:total_length], layer_idx, k, v)
        k_all, v_all = self.cache.read(slots[:total_length], layer_idx)
        return causal_attention(q, k_all, v_all, n_prefix=ctx.start_pos)

    def finish(self, seq_id: int, fed_tokens: list[int]) -> None:
        """Publish the request's KV to the tree and drop its lock; fed_tokens are the tokens that went through the model, in order."""
        slots = self.sequence_slots.pop(seq_id)
        assert len(fed_tokens) == len(slots), "one slot per token fed through the model"
        # GOTCHA: insert may split the locked node. That is safe because the split copies
        # lock counts to the new parent, and unlock walks parents, not the original edge.
        self.cache.insert(fed_tokens, slots)
        self.cache.unlock(self.locked_nodes.pop(seq_id))
