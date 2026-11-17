# Disaggregated prefill/decode on 2× T4: a negative result

The goal was llm-d's core mechanism without Kubernetes: prefill builds the KV cache on one GPU, and decode reads it on another.

The pipeline runs end to end and returns HTTP 200 with a coherent answer. The KV handoff never happens. Both engines log `LMCache hit tokens: 0`, so the decoder recomputed the prompt itself.

Every misconfiguration on this path returned a correct-looking answer. That is the main finding.

| | |
|---|---|
| Hardware | Kaggle, 2× Tesla T4 (16 GB, Turing: fp16, no bf16, no FlashAttention 2) |
| Stack | vLLM 0.26.0, LMCache 0.5.2, `LMCacheConnectorV1` over NIXL |
| Model | Qwen2.5-1.5B-Instruct, `--dtype half --enforce-eager --max-model-len 2048` |
| Topology | prefiller :8100 (GPU 0) → decoder :8200 (GPU 1), vLLM's proxy on :9000 |
| Scripts | [disagg-prefill-decode/](../disagg-prefill-decode/) |

## What failed, in order

1. **`SharedStorageConnector`.** The disk connector in most online examples was removed in vLLM 0.26.0: `Unsupported connector type`. The registry in `kv_connector/factory.py` lists what's left: Nixl, LMCache, Mooncake, MoRIIO, SimpleCPUOffload.
2. **Raw `NixlConnector`, two servers.** `ZMQError: Address already in use (5600)`. Both peers bound the same handshake port, because NIXL assumes separate machines. Distinct `handshake_port` and `kv_port` per side fixed it.
3. **A hand-rolled proxy.** Prefill with `max_tokens=1`, then forward to decode. Correct answer, `kv_transfer_params: None`, so decode ignored the handoff. vLLM ships the right proxy, and its coordination isn't obvious enough to rewrite casually.
4. **LMCache with vLLM's own example config.** Startup logged `Unknown configuration key: enable_nixl`, and the config dump showed `enable_pd: False`. Every PD setting was ignored, with a warning at INFO level. The example, even pulled at the matching v0.26.0 tag, used LMCache's old schema.
5. **A 5-token test prompt.** With `chunk_size: 256`, LMCache stages nothing below one chunk, so `hit tokens: 0` even on a working setup. vLLM's own benchmark uses 7,500-token inputs.
6. **Relaunch OOM.** `kill -9` on vLLM leaves worker processes holding GPU memory: `Free memory on device cuda:0 (3.7/14.56 GiB)`. [reset_gpus.sh](../disagg-prefill-decode/reset_gpus.sh) kills every PID `nvidia-smi` reports.

## The schema migration

Read from the installed `lmcache/v1/config.py`, not from docs:

| Old | New |
|---|---|
| `enable_nixl: True` | `enable_pd: True` plus `transfer_channel: "nixl"` |
| `nixl_role` | `pd_role: "sender"` or `"receiver"` |
| `nixl_peer_host` | `pd_peer_host` |
| `nixl_peer_port` | `pd_peer_init_port`, `pd_peer_alloc_port`, `pd_peer_query_port` |

`pd_role`, `pd_buffer_size` and `pd_buffer_device` are required once `enable_pd` is set. The sender has `pd_peer_host` and dials. The receiver omits it and listens. The only reliable check is the absence of `Unknown configuration key` in the log, because the config dump is normalized and looks plausible either way.

Three settings live outside the YAML and fail just as quietly:

- `PYTHONHASHSEED` must match on both servers. The decoder finds staged KV by hashing chunk keys, so a mismatch gives `hit tokens: 0` from a healthy engine.
- `UCX_TLS=cuda_ipc,cuda_copy,tcp`, from vLLM's launcher script.
- A distinct `lmcache_rpc_port` per role. These name ZMQ socket paths, and a collision hangs startup.

## Where it stops

With all of the above, both NIXL agents start (`Initialized NIXL agent`), and the receiver enters `Starting async initialization loop`. The 2,007-token request reaches both engines. The sender logs `LMCache is unhealthy, skipping store operation`, and the handshake never completes.

The receiver's log also contains `assert config.pd_peer_host is not None`, even though omitting that key is what makes it the receiver. I haven't traced which call site raises it. PD mode expects `pd_peer_host` to be another machine, and one host sharing `localhost` ports is the likely seam.

## Next

1. Switch the PD transport to `local_cpu`. KV still crosses from prefill to decode, through host memory, which would prove the handoff on one node.
2. Run on two machines so `pd_peer_host` is a real remote. The configs and scripts carry over unchanged.
