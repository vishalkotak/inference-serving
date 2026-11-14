# inference-serving

[![ci](https://github.com/vishalkotak/inference-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/vishalkotak/inference-serving/actions/workflows/ci.yml)

How LLM inference runs on GPUs and how serving engines make it fast, rebuilt and measured.

| Path | |
|---|---|
| [inference-comparison](inference-comparison/) | vLLM's paged KV cache, prefix cache and PagedAttention from scratch. Logits match a dense reference. |
| [bench](bench/) | Concurrency load tester. |
| [disagg-prefill-decode](disagg-prefill-decode/) | vLLM + LMCache prefill/decode split across two GPUs. |
| [gpu-execution](gpu-execution/) | CUDA execution model, streams and overlap, measured on remote NVIDIA GPUs. |

Results
- [Batching knee](results/d1-load-test.md): Llama 3.1 8B on M4 Pro. Throughput flat past 4 concurrent requests while latency doubles.
- [Disaggregated prefill/decode](results/d2-disagg-prefill-decode.md): pipeline runs, KV handoff doesn't. Why HTTP 200 proves nothing here.
