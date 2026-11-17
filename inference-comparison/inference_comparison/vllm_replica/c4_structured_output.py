"""Structured output the vLLM way: mask the logits with the grammar at every step.

Each decode step asks the DFA which bytes are legal from its current state, sets every
other logit to -inf, and samples. One forward pass per output token, even when the
grammar leaves exactly one choice.
"""
from __future__ import annotations

import torch

from shared.mini_llm import ByteTokenizer, SeqContext, TinyLLM, greedy
from shared.regex_fsm import RegexFSM

EOS_ID = ByteTokenizer.eos_id


def allowed_token_mask(fsm: RegexFSM, state: int) -> torch.Tensor:
    """Return a [vocab] bool mask of the tokens the grammar allows next from state."""
    mask = torch.zeros(ByteTokenizer.vocab_size, dtype=torch.bool)
    mask[list(fsm.allowed_bytes(state))] = True
    # GOTCHA: EOS is only legal in an accepting state. Allowing it elsewhere lets the
    # model stop halfway through the structure.
    if fsm.is_accepting(state):
        mask[EOS_ID] = True
    return mask


def masked_greedy(logits: torch.Tensor, fsm: RegexFSM, state: int) -> int:
    """Pick the highest-scoring token the grammar allows."""
    return greedy(logits.masked_fill(~allowed_token_mask(fsm, state), float("-inf")))


def generate_masked(model: TinyLLM, backend, seq_id: int, prompt: list[int],
                    fsm: RegexFSM, max_new_tokens: int) -> tuple[list[int], int]:
    """Greedy-decode output that matches fsm, one forward pass per token; return (output tokens, forward passes)."""
    state, pending, position = fsm.start, list(prompt), 0
    output: list[int] = []
    forward_passes = 0
    while len(output) < max_new_tokens:
        logits = model(pending, backend, SeqContext(seq_id=seq_id, start_pos=position))
        forward_passes += 1
        position += len(pending)
        token = masked_greedy(logits, fsm, state)
        if token == EOS_ID:
            break
        output.append(token)
        state = fsm.step(state, token)
        pending = [token]
    return output, forward_passes
