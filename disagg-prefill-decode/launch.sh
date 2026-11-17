#!/usr/bin/env bash
# Start decoder (GPU 1), prefiller (GPU 0) and vLLM's disagg proxy (:9000).
# Needs two GPUs, vllm 0.26.0, lmcache 0.5.2, and vLLM's source at $VLLM_SRC for the proxy.
set -euo pipefail
cd "$(dirname "$0")"

MODEL=Qwen/Qwen2.5-1.5B-Instruct
VLLM_SRC=${VLLM_SRC:-/tmp/vllm}
PROXY=$VLLM_SRC/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_proxy_server.py
[ -f "$PROXY" ] || git clone -q --depth 1 --branch v0.26.0 https://github.com/vllm-project/vllm.git "$VLLM_SRC"

# Both servers need these. A PYTHONHASHSEED mismatch makes the decoder hash chunk keys
# differently, so every lookup misses while the engine still reports healthy.
export UCX_TLS=cuda_ipc,cuda_copy,tcp
export PYTHONHASHSEED=123
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

serve() {  # gpu port role rpc_port config log
  CUDA_VISIBLE_DEVICES=$1 LMCACHE_CONFIG_FILE=$PWD/$5 nohup vllm serve "$MODEL" \
    --port "$2" --dtype half --enforce-eager --max-model-len 2048 \
    --gpu-memory-utilization 0.6 \
    --kv-transfer-config "{\"kv_connector\":\"LMCacheConnectorV1\",\"kv_role\":\"$3\",\"kv_connector_extra_config\":{\"discard_partial_chunks\":false,\"lmcache_rpc_port\":\"$4\"}}" \
    > "$6" 2>&1 &
}

wait_up() {  # port
  for _ in $(seq 140); do
    curl -sf "localhost:$1/v1/models" > /dev/null && return
    sleep 3
  done
  echo "server on :$1 did not come up" >&2; exit 1
}

# Receiver first: it binds the PD ports the sender dials.
serve 1 8200 kv_consumer consumer1 lmcache-receiver.yaml decoder.log
wait_up 8200
serve 0 8100 kv_producer producer1 lmcache-sender.yaml prefiller.log
wait_up 8100
nohup python3 "$PROXY" --host localhost --port 9000 \
  --prefiller-host localhost --prefiller-port 8100 \
  --decoder-host localhost --decoder-port 8200 > proxy.log 2>&1 &
sleep 5

if grep -q "Unknown configuration key" prefiller.log decoder.log; then
  echo "LMCache ignored config keys; check the schema" >&2; exit 1
fi
echo "up: prefiller :8100, decoder :8200, proxy :9000"
