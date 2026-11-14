import torch

from shared.mini_llm import DenseBackend, SeqContext, TinyLLM, TinyLLMConfig, greedy
from vllm_replica.c1_paged_kv_cache import PagedKVCache
from vllm_replica.c2_prefix_cache import PrefixCache
from vllm_replica.c3_paged_attention import PagedAttentionBackend

CFG = TinyLLMConfig()
BLOCK_SIZE = 4  # small, so every sequence crosses many block boundaries


def paged_backend(num_blocks: int = 256) -> PagedAttentionBackend:
    cache = PagedKVCache(CFG.n_layer, CFG.n_head, CFG.d_head,
                         block_size=BLOCK_SIZE, num_blocks=num_blocks)
    return PagedAttentionBackend(cache)


def test_interleaved_decoding_matches_dense():
    """Three sequences decode in lockstep, so their blocks interleave in the pool.
    Logits must match the dense reference at every step."""
    model = TinyLLM(CFG)
    dense, paged = DenseBackend(), paged_backend()
    prompts = {0: list(b"hello paged attention"), 1: list(b"abc"), 2: list(b"0123456789")}
    tokens = {s: list(p) for s, p in prompts.items()}
    pos = {s: 0 for s in prompts}

    for step in range(24):
        for seq_id in prompts:
            new = tokens[seq_id][pos[seq_id]:]  # whole prompt on step 0, then one token
            ctx = SeqContext(seq_id=seq_id, start_pos=pos[seq_id])
            want = model(new, dense, ctx)
            got = model(new, paged, ctx)
            assert torch.allclose(got, want, atol=1e-5), f"seq {seq_id} diverged at step {step}"
            pos[seq_id] += len(new)
            tokens[seq_id].append(greedy(want))

    # Interleaving really happened: sequence 0's blocks are not contiguous.
    table = paged.cache.block_tables[0]
    assert table != list(range(table[0], table[0] + len(table)))


def test_prefix_hit_skips_prefill_and_matches_dense():
    """B reuses A's cached system prompt and prefills only its own tail.
    Its logits must equal a dense full prefill of the same prompt."""
    model = TinyLLM(CFG)
    paged = paged_backend()
    prefix = PrefixCache(block_size=BLOCK_SIZE)
    system = list(b"You are a terse assistant.  ")  # 28 bytes, 7 full blocks
    assert len(system) % BLOCK_SIZE == 0

    model(system, paged, SeqContext(seq_id=0, start_pos=0))
    prefix.register(system, paged.cache.block_tables[0], paged.cache)
    paged.free(0)  # A is done; the pin keeps its blocks alive

    prompt_b = system + list(b"why?")
    cached = prefix.attach_prefix(seq_id=1, token_ids=prompt_b, cache=paged.cache)
    assert cached == len(system)
    got = model(prompt_b[cached:], paged, SeqContext(seq_id=1, start_pos=cached))

    want = model(prompt_b, DenseBackend(), SeqContext(seq_id=1, start_pos=0))
    assert torch.allclose(got, want, atol=1e-5)


def test_freed_blocks_are_reused_without_leaking_state():
    """A pool too small for two sequences at once forces block reuse. The second
    sequence must not see any of the first one's K/V."""
    model = TinyLLM(CFG)
    paged = paged_backend(num_blocks=8)
    model(list(b"first sequence, 32 bytes long..."), paged, SeqContext(seq_id=0, start_pos=0))
    paged.free(0)
    assert paged.cache.allocator.num_free == 8

    prompt = list(b"second one reuses the blocks!!!!")
    got = model(prompt, paged, SeqContext(seq_id=1, start_pos=0))
    want = model(prompt, DenseBackend(), SeqContext(seq_id=1, start_pos=0))
    assert torch.allclose(got, want, atol=1e-5)
