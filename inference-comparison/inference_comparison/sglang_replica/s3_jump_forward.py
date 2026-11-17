"""Structured output the SGLang way: jump forward over bytes the grammar forces.

When the DFA allows exactly one next byte, there is nothing to sample. SGLang appends
the whole forced run at once and prefills it in the next forward pass together with
the sampled token, so `{"id": ` costs one pass instead of seven. Output is identical to
masking every step (c4); only the number of forward passes changes.
"""
from __future__ import annotations

from shared.mini_llm import SeqContext, TinyLLM
from shared.regex_fsm import RegexFSM
from vllm_replica.c4_structured_output import EOS_ID, masked_greedy


def forced_run(fsm: RegexFSM, state: int) -> tuple[list[int], int]:
    """Return the bytes the grammar forces from state and the state after them."""
    forced: list[int] = []
    # GOTCHA: stop at accepting states even with one byte allowed, because EOS is legal
    # there too and the model has to make that choice.
    while not fsm.is_accepting(state):
        allowed = fsm.allowed_bytes(state)
        if len(allowed) != 1:
            break
        (byte,) = allowed
        forced.append(byte)
        state = fsm.step(state, byte)
    return forced, state


def generate_jump_forward(model: TinyLLM, backend, seq_id: int, prompt: list[int],
                          fsm: RegexFSM, max_new_tokens: int) -> tuple[list[int], int]:
    """Greedy-decode output that matches fsm, skipping sampling for forced bytes; return (output tokens, forward passes)."""
    forced, state = forced_run(fsm, fsm.start)
    output = list(forced)
    pending, position = list(prompt) + forced, 0
    forward_passes = 0
    while len(output) < max_new_tokens:
        logits = model(pending, backend, SeqContext(seq_id=seq_id, start_pos=position))
        forward_passes += 1
        position += len(pending)
        token = masked_greedy(logits, fsm, state)
        if token == EOS_ID:
            break
        state = fsm.step(state, token)
        forced, state = forced_run(fsm, state)
        output += [token] + forced
        # GOTCHA: the sampled token goes first. Its KV, and the forced bytes', must be
        # in the cache before the model predicts what follows them.
        pending = [token] + forced
    return output[:max_new_tokens], forward_passes
