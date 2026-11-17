# Where batching stops paying off

Llama 3.1 8B (4-bit MLX) on `vllm-metal`, MacBook Pro M4 Pro, 24 GB. 20 requests, 128 output tokens each, non-streaming. Harness: [bench/loadtest.py](../bench/loadtest.py).

    vllm serve mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
      --max-model-len 8192 --gpu-memory-utilization 0.45
    python3 bench/loadtest.py --requests 20 --concurrency 4

| Concurrency | Wall | System tok/s | Per-request tok/s | Mean latency | p99 |
|---|---|---|---|---|---|
| 1 | 47.6 s | 33.6 | 33.6 | 2.38 s | 3.57 s |
| 4 | 23.0 s | 69.0 | 17.5 | 4.56 s | 6.16 s |
| 8 | 22.4 s | 74.6 | 10.7 | 8.08 s | 11.55 s |

From 1 to 4, system throughput doubles. Four sequences share each decode step, and the step only takes twice as long, because decode is memory-bound and the weights are read once per step however many sequences ride along.

From 4 to 8, throughput rises 8% while mean latency nearly doubles. The knee is between 4 and 8, which is roughly where a max-concurrency limit belongs on this machine.

At 8, per-request × concurrency is 85.6, not 74.6. With only 20 requests, the tail of the run can't keep 8 slots full.

The ceiling is the Metal backend and 4-bit weights, not vLLM. p99 over 20 requests is just the slowest request; it needs 200+ to mean anything.

## Why `vllm serve` refused to start without flags

    ValueError: To serve at least one request with the model's max seq len (131072),
    16.0 GiB KV cache is needed, which is larger than the available KV cache memory (8.99 GiB).

With no `--max-model-len`, vLLM uses the checkpoint's 128K context. At startup it checks that the KV pool can hold one sequence of that length, and refuses to start if it can't.

KV per token is 2 (K and V) × 32 layers × 8 KV heads × 128 head dim × 2 bytes = 128 KiB. At 131,072 tokens that's 16 GiB. The 4-bit quantization shrinks the weights to 4.5 GB but leaves the KV cache in fp16, so on long contexts the cache is the bigger cost.

The budget, from the backend's log:

    17.18 GB Metal limit × 0.9 = 15.46 GB
    15.46 − 4.52 weights − 1.29 overhead = 9.66 GB (8.99 GiB) for KV
    9.66 GB / 2 MiB per block = 4,605 blocks × 16 tokens = 73,680 tokens

`--max-model-len 8192` lowers the promise to about 1 GiB. `--gpu-memory-utilization 0.45` keeps the pool from pushing a shared 24 GB Mac into swap.
