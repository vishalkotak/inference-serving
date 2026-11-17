#!/usr/bin/env python3
"""Send concurrent chat requests to an OpenAI-compatible server; report throughput and latency.

    vllm serve mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
      --max-model-len 8192 --gpu-memory-utilization 0.45
    python3 bench/loadtest.py --requests 20 --concurrency 4
"""
import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def send_request(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    """Send one non-streaming chat completion; return its latency and output token count."""
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0.7}).encode()
    request = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request) as response:
        payload = json.loads(response.read())
    return {"latency": time.perf_counter() - start,
            "output_tokens": payload["usage"]["completion_tokens"]}


def run_load(args: argparse.Namespace) -> tuple[list[dict], float]:
    """Send args.requests distinct prompts, at most args.concurrency in flight; return results and wall time."""
    prompts = [f"In two sentences, explain why the number {index} is interesting."
               for index in range(args.requests)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(
            lambda prompt: send_request(args.url, args.model, prompt, args.max_tokens), prompts))
    return results, time.perf_counter() - start


def summarize(results: list[dict], wall_seconds: float) -> str:
    """Format system and per-request throughput, mean latency and p99."""
    latencies = sorted(result["latency"] for result in results)
    total_tokens = sum(result["output_tokens"] for result in results)
    per_request = sum(result["output_tokens"] / result["latency"] for result in results)
    # GOTCHA: nearest-rank p99. With 20 requests this is the slowest one.
    p99 = latencies[math.ceil(0.99 * len(latencies)) - 1]
    return (f"system {total_tokens / wall_seconds:6.1f} tok/s | "
            f"per request {per_request / len(results):6.1f} tok/s | "
            f"mean {sum(latencies) / len(latencies):5.2f}s | p99 {p99:5.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    parser.add_argument("--model", default="mlx-community/Meta-Llama-3.1-8B-Instruct-4bit")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    arguments = parser.parse_args()
    results, wall_seconds = run_load(arguments)
    print(f"{arguments.requests} requests at concurrency {arguments.concurrency} "
          f"in {wall_seconds:.2f}s")
    print(summarize(results, wall_seconds))
