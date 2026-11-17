#!/usr/bin/env bash
# Kill everything holding GPU memory. kill -9 on vllm alone strands worker allocations,
# and the next launch fails with "Free memory on device ... less than desired".
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$pid"; done
pkill -9 -f "vllm serve" || true
pkill -9 -f disagg_proxy || true
sleep 10
nvidia-smi --query-gpu=index,memory.free --format=csv,noheader
