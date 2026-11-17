from shared.mini_llm import DenseBackend, TinyLLM, TinyLLMConfig
from shared.regex_fsm import RegexFSM
from sglang_replica.s3_jump_forward import forced_run, generate_jump_forward
from vllm_replica.c4_structured_output import generate_masked
from tests.test_regex_fsm import matches

PATTERN = r'\{"id": [0-9][0-9]?, "status": "(active|inactive)"\}'


def test_forced_run_stops_at_a_choice():
    fsm = RegexFSM(PATTERN)
    forced, _ = forced_run(fsm, fsm.start)
    assert bytes(forced) == b'{"id": '


def test_forced_run_leaves_the_stop_choice_to_the_model():
    fsm = RegexFSM(r"ab(cd)?")
    forced, _ = forced_run(fsm, fsm.start)
    assert bytes(forced) == b"ab"


def test_both_decoders_match_the_grammar_and_each_other():
    model, fsm = TinyLLM(TinyLLMConfig()), RegexFSM(PATTERN)
    prompt = list(b"as json: ")
    masked, masked_passes = generate_masked(model, DenseBackend(), 0, prompt, fsm, 64)
    jumped, jump_passes = generate_jump_forward(model, DenseBackend(), 0, prompt, fsm, 64)

    assert matches(fsm, bytes(masked).decode())
    assert jumped == masked
    assert masked_passes == len(masked) + 1  # one per token, plus the one that picks EOS
    assert jump_passes < masked_passes / 4
