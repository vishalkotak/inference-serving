import torch

from shared.mini_llm import DenseBackend, SeqContext, TinyLLM, TinyLLMConfig, greedy
from sglang_replica.s1_radix_cache import RadixCache
from sglang_replica.s2_radix_attention import RadixAttentionBackend

CONFIG = TinyLLMConfig()


def radix_backend(num_slots: int = 1024) -> RadixAttentionBackend:
    """Return a backend over a fresh cache."""
    return RadixAttentionBackend(RadixCache(num_slots, CONFIG.n_layer, CONFIG.n_head,
                                            CONFIG.d_head))


def dense_logits(model: TinyLLM, prompt: list[int]) -> torch.Tensor:
    """Return next-token logits from a full dense prefill of prompt."""
    return model(prompt, DenseBackend(), SeqContext(seq_id=0, start_pos=0))


def serve(model, backend, seq_id, prompt):
    """Prefill whatever isn't cached, finish the request, return (logits, prefilled tokens)."""
    cached = backend.start(seq_id, prompt)
    logits = model(prompt[cached:], backend, SeqContext(seq_id=seq_id, start_pos=cached))
    backend.finish(seq_id, prompt)
    return logits, len(prompt) - cached


def test_unaligned_prefix_hit_matches_dense():
    """Seven shared tokens are reused even though no block boundary lines up."""
    model, backend = TinyLLM(CONFIG), radix_backend()
    serve(model, backend, 0, list(b"system: hi"))

    prompt = list(b"system: bye")
    logits, prefilled = serve(model, backend, 1, prompt)
    assert prefilled == len(prompt) - len(b"system: ")
    assert torch.allclose(logits, dense_logits(model, prompt), atol=1e-5)


def test_next_turn_reuses_generated_tokens():
    model, backend = TinyLLM(CONFIG), radix_backend()
    prompt = list(b"user: count to three\nassistant:")
    cached = backend.start(0, prompt)
    position, pending, generated = cached, prompt, []
    for _ in range(8):
        logits = model(pending, backend, SeqContext(seq_id=0, start_pos=position))
        position += len(pending)
        generated.append(greedy(logits))
        pending = generated[-1:]
    backend.finish(0, prompt + generated[:-1])

    next_turn = prompt + generated + list(b"\nuser: again")
    logits, prefilled = serve(model, backend, 1, next_turn)
    assert prefilled == len(b"\nuser: again") + 1
    assert torch.allclose(logits, dense_logits(model, next_turn), atol=1e-5)


def test_eviction_under_pressure_keeps_parity():
    """A pool too small for every prompt forces eviction of old prefixes."""
    model, backend = TinyLLM(CONFIG), radix_backend(num_slots=48)
    for seq_id in range(6):
        prompt = list(f"request number {seq_id} asks a thing".encode())
        logits, _ = serve(model, backend, seq_id, prompt)
        assert torch.allclose(logits, dense_logits(model, prompt), atol=1e-5)
    assert backend.cache.cached_tokens() <= 48


def test_fully_cached_prompt_still_prefills_one_token():
    model, backend = TinyLLM(CONFIG), radix_backend()
    prompt = list(b"same prompt twice")
    serve(model, backend, 0, prompt)
    logits, prefilled = serve(model, backend, 1, prompt)
    assert prefilled == 1
    assert torch.allclose(logits, dense_logits(model, prompt), atol=1e-5)
