"""Run the same workloads through the vLLM and SGLang replicas and count the work.

    python compare.py

Prefix reuse: a shared system prompt, then multi-turn follow-ups that resend the whole
conversation. Counts prompt tokens that actually went through prefill.

Structured output: a JSON pattern, decoded by masking every step (vLLM) and by
jumping forward over forced bytes (SGLang). Counts forward passes.

Both engines must produce identical tokens; only the work differs.
"""
from __future__ import annotations

from shared.mini_llm import DenseBackend, SeqContext, TinyLLM, TinyLLMConfig, greedy
from shared.regex_fsm import RegexFSM
from sglang_replica.s1_radix_cache import RadixCache
from sglang_replica.s2_radix_attention import RadixAttentionBackend
from sglang_replica.s3_jump_forward import generate_jump_forward
from vllm_replica.c1_paged_kv_cache import PagedKVCache
from vllm_replica.c2_prefix_cache import PrefixCache
from vllm_replica.c3_paged_attention import PagedAttentionBackend
from vllm_replica.c4_structured_output import generate_masked

CONFIG = TinyLLMConfig()
VLLM_BLOCK_SIZE = 16  # vLLM's default
NEW_TOKENS = 12
SYSTEM_PROMPT = "You are a support agent for a bike shop. Answer in one sentence.\n"
QUESTIONS = ["Do you fix flats?", "When do you open?", "Can I rent an e-bike?",
             "Do you sell helmets?"]
FOLLOW_UP = "\nUser: Why?\nAssistant:"
JSON_PATTERN = r'\{"id": [0-9][0-9]?, "status": "(active|inactive)"\}'


def build_workload() -> list[list[str]]:
    """Return conversations as lists of user turns; each turn is appended to the full history."""
    return [[f"User: {question}\nAssistant:", FOLLOW_UP] for question in QUESTIONS]


class VllmEngine:
    """Paged KV cache with block-aligned prefix caching (c1 to c3)."""

    def __init__(self, model: TinyLLM):
        """Build a pool large enough that nothing is evicted during the workload."""
        self.model = model
        self.backend = PagedAttentionBackend(PagedKVCache(
            CONFIG.n_layer, CONFIG.n_head, CONFIG.d_head,
            block_size=VLLM_BLOCK_SIZE, num_blocks=512))
        self.prefix_cache = PrefixCache(block_size=VLLM_BLOCK_SIZE)

    def run(self, seq_id: int, prompt: list[int]) -> tuple[list[int], int]:
        """Serve one request greedily; return (generated tokens, prompt tokens prefilled)."""
        cache = self.backend.cache
        # GOTCHA: match prompt[:-1] so at least one prompt token is prefilled and
        # produces logits. Cached length is block-aligned, so new writes never land
        # in a shared block.
        cached = self.prefix_cache.attach_prefix(seq_id, prompt[:-1], cache)
        generated, fed = decode(self.model, self.backend, seq_id, prompt, cached)
        self.prefix_cache.register(fed, cache.block_tables[seq_id], cache)
        self.backend.free(seq_id)
        return generated, len(prompt) - cached


class SglangEngine:
    """Per-token KV slots indexed by a radix tree (s1, s2)."""

    def __init__(self, model: TinyLLM):
        """Build a pool large enough that nothing is evicted during the workload."""
        self.model = model
        self.backend = RadixAttentionBackend(RadixCache(
            8192, CONFIG.n_layer, CONFIG.n_head, CONFIG.d_head))

    def run(self, seq_id: int, prompt: list[int]) -> tuple[list[int], int]:
        """Serve one request greedily; return (generated tokens, prompt tokens prefilled)."""
        cached = self.backend.start(seq_id, prompt)
        generated, fed = decode(self.model, self.backend, seq_id, prompt, cached)
        self.backend.finish(seq_id, fed)
        return generated, len(prompt) - cached


def decode(model: TinyLLM, backend, seq_id: int, prompt: list[int],
           cached: int) -> tuple[list[int], list[int]]:
    """Prefill prompt[cached:], greedy-decode NEW_TOKENS; return (generated, every token fed through the model)."""
    generated: list[int] = []
    pending, position = prompt[cached:], cached
    for _ in range(NEW_TOKENS):
        logits = model(pending, backend, SeqContext(seq_id=seq_id, start_pos=position))
        position += len(pending)
        generated.append(greedy(logits))
        pending = [generated[-1]]
    # GOTCHA: the last generated token was never fed, so it has no KV to cache.
    return generated, prompt + generated[:-1]


def compare_prefix_reuse() -> dict[str, int]:
    """Serve the workload on both engines; return prompt tokens total and prefilled by each."""
    model = TinyLLM(CONFIG)
    engines = {"vllm": VllmEngine(model), "sglang": SglangEngine(model)}
    prefilled = {name: 0 for name in engines}
    total_prompt_tokens = 0
    seq_id = 0
    for turns in build_workload():
        history = {name: list(SYSTEM_PROMPT.encode()) for name in engines}
        for turn in turns:
            outputs = {}
            for name, engine in engines.items():
                prompt = history[name] + list(turn.encode())
                generated, prefill_tokens = engine.run(seq_id, prompt)
                prefilled[name] += prefill_tokens
                history[name] = prompt + generated
                outputs[name] = generated
            assert outputs["vllm"] == outputs["sglang"], "engines diverged"
            total_prompt_tokens += len(prompt)
            seq_id += 1
    return {"prompt_tokens": total_prompt_tokens, **prefilled}


def compare_structured_output() -> dict[str, int]:
    """Decode JSON_PATTERN both ways; return output length and forward passes for each."""
    model = TinyLLM(CONFIG)
    fsm = RegexFSM(JSON_PATTERN)
    prompt = list(b"Return the account as JSON: ")
    masked, masked_passes = generate_masked(model, DenseBackend(), 0, prompt, fsm, 64)
    jumped, jump_passes = generate_jump_forward(model, DenseBackend(), 0, prompt, fsm, 64)
    assert masked == jumped, "jump forward changed the output"
    return {"output": bytes(masked).decode(), "output_tokens": len(masked),
            "vllm": masked_passes, "sglang": jump_passes}


if __name__ == "__main__":
    reuse = compare_prefix_reuse()
    print(f"Prefix reuse, {reuse['prompt_tokens']} prompt tokens over "
          f"{len(QUESTIONS) * 2} requests")
    print(f"  vLLM block prefix cache prefilled {reuse['vllm']}")
    print(f"  SGLang radix cache prefilled      {reuse['sglang']}")
    structured = compare_structured_output()
    print(f"Structured output {structured['output']!r}, "
          f"{structured['output_tokens']} tokens")
    print(f"  vLLM masking: {structured['vllm']} forward passes")
    print(f"  SGLang jump forward: {structured['sglang']} forward passes")
