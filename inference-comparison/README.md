# inference-comparison

vLLM's and SGLang's core serving mechanisms, rebuilt on one toy model so they can be compared.

The model has random weights and a byte tokenizer, so its text is meaningless. What's tested is the machinery: every backend's logits must match a dense reference at every step.

| | vLLM replica | SGLang replica |
|---|---|---|
| KV storage | [`c1`](inference_comparison/vllm_replica/c1_paged_kv_cache.py) fixed-size blocks, one block table per sequence | [`s1`](inference_comparison/sglang_replica/s1_radix_cache.py) one slot per token |
| Prefix reuse | [`c2`](inference_comparison/vllm_replica/c2_prefix_cache.py) hash of full blocks | [`s1`](inference_comparison/sglang_replica/s1_radix_cache.py) radix tree, LRU eviction of unlocked leaves |
| Attention | [`c3`](inference_comparison/vllm_replica/c3_paged_attention.py) gather through the block table | [`s2`](inference_comparison/sglang_replica/s2_radix_attention.py) gather through the slot list |
| Structured output | [`c4`](inference_comparison/vllm_replica/c4_structured_output.py) mask logits every step | [`s3`](inference_comparison/sglang_replica/s3_jump_forward.py) skip bytes the grammar forces |

Both sit on [`shared/`](inference_comparison/shared/): TinyLLM with a pluggable attention backend, and a regex to DFA compiler.

## Results

`python inference_comparison/compare.py` runs the same requests through both engines and asserts they generate identical tokens.

| Workload | vLLM | SGLang |
|---|---|---|
| 4 conversations × 2 turns, shared system prompt, 942 prompt tokens | 334 prefilled | 275 prefilled |
| `{"id": 31, "status": "inactive"}` under a JSON regex | 33 forward passes | 4 forward passes |

The radix cache wins on prefix reuse because a block cache only reuses up to the last full block it shares. With 16-token blocks, each request recomputes up to 15 tokens the cache already holds. The gap grows with block size and with how often prefixes diverge mid-block.

Jump forward wins whenever the grammar forces literal text. Here 29 of the 32 bytes are forced (`{"id": `, `, "status": "`, `nactive"}`).

## Design notes

- All layers share one block table (vLLM) or slot list (SGLang). A sequence allocates once per step, not once per layer.
- Prefix matches stop one token short of the prompt. The last prompt token has to run through the model to produce logits.
- vLLM's cached length is always block-aligned, so new tokens never land in a shared block and no copy-on-write is needed.
- A radix match that ends inside an edge splits it, and the new parent inherits the lock count. Otherwise eviction could free the prefix of a running request.
- Jump forward stops at accepting states even when one byte is allowed, because ending the output is also a choice.

## Running

    poetry install --with dev
    poetry run pytest
