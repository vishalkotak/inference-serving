from compare import compare_prefix_reuse, compare_structured_output


def test_radix_prefills_less_than_block_prefix_cache():
    counts = compare_prefix_reuse()
    assert counts["sglang"] < counts["vllm"] < counts["prompt_tokens"]


def test_jump_forward_needs_fewer_passes():
    counts = compare_structured_output()
    assert counts["sglang"] < counts["vllm"]
