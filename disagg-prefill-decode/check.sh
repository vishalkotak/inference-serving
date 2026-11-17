#!/usr/bin/env bash
# Send one prompt longer than a 256-token chunk through the proxy, then read the logs.
# Success is the decoder logging "LMCache hit tokens: ~2000". A 200 alone proves nothing,
# because the decoder falls back to recomputing the prompt.
set -euo pipefail
cd "$(dirname "$0")"

prompt=$(python3 -c 'print("The history of France is long and storied. " * 200 + "In one sentence, summarize:")')
curl -s localhost:9000/v1/completions -H 'content-type: application/json' \
  -d "$(python3 -c 'import json,sys; print(json.dumps({"model":"Qwen/Qwen2.5-1.5B-Instruct","prompt":sys.argv[1],"max_tokens":40,"temperature":0}))' "$prompt")" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["text"][:200])'

echo "== prefiller"; grep -E "hit tokens|unhealthy" prefiller.log | tail -3
echo "== decoder";   grep -E "hit tokens|unhealthy" decoder.log | tail -3
