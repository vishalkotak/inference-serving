# disagg-prefill-decode

Prefill on GPU 0, decode on GPU 1, KV handed over by LMCache over NIXL. Built for Kaggle's free 2× T4.

    pip install vllm==0.26.0 lmcache==0.5.2 nixl
    ./reset_gpus.sh
    ./launch.sh
    ./check.sh

`launch.sh` starts the decoder first (it listens), then the prefiller (it dials), then vLLM's own proxy on :9000. It fails if LMCache logs `Unknown configuration key`.

`check.sh` sends a 2,000-token prompt and greps both logs. A working handoff shows `LMCache hit tokens: ~2000` on the decoder. `hit tokens: 0` with a normal-looking answer means the decoder recomputed the prompt itself.

**Status:** both engines and NIXL agents start and the config is accepted, but the sender/receiver handshake never completes on one host, so `hit tokens` stays 0. See [the write-up](../results/d2-disagg-prefill-decode.md).
