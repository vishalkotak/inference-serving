from shared.regex_fsm import RegexFSM


def matches(fsm: RegexFSM, text: str) -> bool:
    """Return whether fsm accepts the whole of text."""
    state = fsm.start
    for byte in text.encode():
        state = fsm.step(state, byte)
        if state is None:
            return False
    return fsm.is_accepting(state)


def test_digits_need_at_least_one():
    fsm = RegexFSM(r"[0-9]+")
    assert matches(fsm, "12345")
    assert not matches(fsm, "12a")
    assert not matches(fsm, "")


def test_literal_prefix_is_forced():
    fsm = RegexFSM(r'\{"age": [0-9]+\}')
    assert matches(fsm, '{"age": 42}')
    assert fsm.allowed_bytes(fsm.start) == {ord("{")}


def test_alternation_and_optional():
    fsm = RegexFSM(r"(active|inactive)s?")
    assert matches(fsm, "active") and matches(fsm, "inactives")
    assert not matches(fsm, "activ")
