"""RadixAttention's cache: a radix tree from token prefixes to per-token KV slots.

vLLM's prefix cache (c2) reuses whole blocks, so a prefix only counts up to the last
block boundary it fills. SGLang stores KV one slot per token and indexes the slots
with a radix tree, so a request reuses every token it shares with anything cached.
Branches nobody is using are evicted least recently used first.

Pool layout: kv[num_slots, n_layer, 2(k/v), n_head, d_head]
"""
from __future__ import annotations

import heapq
import itertools

import torch

K_INDEX, V_INDEX = 0, 1


class RadixNode:
    """One edge of the tree: a run of tokens and the KV slots that hold them."""

    def __init__(self, tokens: tuple[int, ...], slots: list[int],
                 parent: RadixNode | None):
        """Create a detached node; the caller links it into its parent's children."""
        self.tokens = tokens
        self.slots = slots
        self.parent = parent
        self.children: dict[int, RadixNode] = {}  # first token of the child edge -> child
        self.lock_count = 0                       # running requests whose prefix passes through here
        self.last_access = 0


def _common_length(left: tuple[int, ...], right: list[int]) -> int:
    """Return how many leading tokens the two sequences share."""
    length = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        length += 1
    return length


class RadixCache:
    """Per-token KV slot pool plus the radix tree that makes cached prefixes findable."""

    def __init__(self, num_slots: int, n_layer: int, n_head: int, d_head: int):
        """Allocate the whole pool up front; every slot starts free."""
        self.num_slots = num_slots
        self.kv = torch.zeros(num_slots, n_layer, 2, n_head, d_head)
        self.free_slots: list[int] = list(range(num_slots))
        self.root = RadixNode((), [], None)
        # GOTCHA: the root holds a permanent lock so eviction can never pick it.
        self.root.lock_count = 1
        # GOTCHA: a counter, not wall time, so LRU order is deterministic in tests.
        self._clock = itertools.count(1)

    def match_prefix(self, tokens: list[int]) -> tuple[list[int], RadixNode]:
        """Return the slots of the longest cached prefix of tokens and the node it ends at, splitting an edge if the match stops inside it."""
        now = next(self._clock)
        node, position, matched_slots = self.root, 0, []
        while position < len(tokens):
            child = node.children.get(tokens[position])
            if child is None:
                break
            shared = _common_length(child.tokens, tokens[position:])
            if shared < len(child.tokens):
                # GOTCHA: split so the returned node ends exactly at the match. Locking an
                # unsplit edge would also protect tokens this request never uses.
                child = self._split(child, shared)
            child.last_access = now
            matched_slots.extend(child.slots)
            position += shared
            node = child
        return matched_slots, node

    def insert(self, tokens: list[int], slots: list[int]) -> None:
        """Cache tokens' KV; any slot whose token is already cached under a different slot goes back to the free list."""
        now = next(self._clock)
        node, position = self.root, 0
        while position < len(tokens):
            child = node.children.get(tokens[position])
            if child is None:
                new_node = RadixNode(tuple(tokens[position:]), list(slots[position:]), node)
                new_node.last_access = now
                node.children[tokens[position]] = new_node
                return
            shared = _common_length(child.tokens, tokens[position:])
            if shared < len(child.tokens):
                child = self._split(child, shared)
            for cached_slot, own_slot in zip(child.slots, slots[position:position + shared]):
                # GOTCHA: equal ids mean the request reused this slot from the tree, so
                # freeing it would hand out memory the tree still points at. Different ids
                # mean another request cached the same tokens first and ours is a duplicate.
                if own_slot != cached_slot:
                    self.free_slots.append(own_slot)
            child.last_access = now
            position += shared
            node = child

    def _split(self, node: RadixNode, at: int) -> RadixNode:
        """Cut node's edge after `at` tokens and return the new node holding the first part."""
        prefix_node = RadixNode(node.tokens[:at], node.slots[:at], node.parent)
        # GOTCHA: every lock that covered node also covered its prefix, so the new parent
        # inherits the count. Starting it at 0 would let eviction free a running prefix.
        prefix_node.lock_count = node.lock_count
        prefix_node.last_access = node.last_access
        node.parent.children[node.tokens[0]] = prefix_node
        node.tokens, node.slots, node.parent = node.tokens[at:], node.slots[at:], prefix_node
        prefix_node.children[node.tokens[0]] = node
        return prefix_node

    def lock(self, node: RadixNode) -> None:
        """Protect node and all its ancestors from eviction."""
        while node is not None:
            node.lock_count += 1
            node = node.parent

    def unlock(self, node: RadixNode) -> None:
        """Release one lock taken by lock(node)."""
        while node is not None:
            node.lock_count -= 1
            node = node.parent

    def evict(self, num_needed: int) -> int:
        """Free unlocked leaves, least recently used first, until num_needed slots are free or nothing is evictable; return slots freed."""
        candidates = [(leaf.last_access, id(leaf), leaf) for leaf in self._leaves()
                      if leaf.lock_count == 0]
        heapq.heapify(candidates)
        freed = 0
        while freed < num_needed and candidates:
            _, _, leaf = heapq.heappop(candidates)
            self.free_slots.extend(leaf.slots)
            freed += len(leaf.slots)
            parent = leaf.parent
            del parent.children[leaf.tokens[0]]
            # GOTCHA: a parent that just lost its last child is now a leaf and may be next.
            if not parent.children and parent.lock_count == 0:
                heapq.heappush(candidates, (parent.last_access, id(parent), parent))
        return freed

    def _leaves(self) -> list[RadixNode]:
        """Return every childless node except the root."""
        leaves, stack = [], [self.root]
        while stack:
            node = stack.pop()
            if not node.children and node is not self.root:
                leaves.append(node)
            stack.extend(node.children.values())
        return leaves

    def allocate(self, count: int) -> list[int]:
        """Take count free slots, evicting cached prefixes if the pool is short."""
        if len(self.free_slots) < count:
            self.evict(count - len(self.free_slots))
        if len(self.free_slots) < count:
            raise MemoryError("KV pool exhausted and every cached prefix is in use")
        return [self.free_slots.pop() for _ in range(count)]

    def write(self, slots: list[int], layer_idx: int, keys: torch.Tensor,
              values: torch.Tensor) -> None:
        """Store [len(slots), n_head, d_head] K/V into the given slots for one layer."""
        slot_index = torch.tensor(slots, dtype=torch.long)
        self.kv[slot_index, layer_idx, K_INDEX] = keys
        self.kv[slot_index, layer_idx, V_INDEX] = values

    def read(self, slots: list[int], layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather one layer's K/V for the given slots, in order, as two [L, H, D] tensors."""
        slot_index = torch.tensor(slots, dtype=torch.long)
        return self.kv[slot_index, layer_idx, K_INDEX], self.kv[slot_index, layer_idx, V_INDEX]

    def cached_tokens(self) -> int:
        """Return how many tokens the tree currently holds."""
        total, stack = 0, [self.root]
        while stack:
            node = stack.pop()
            total += len(node.tokens)
            stack.extend(node.children.values())
        return total
