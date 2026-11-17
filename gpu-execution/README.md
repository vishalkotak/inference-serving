# gpu-execution

What a CPU process actually does when it hands work to a GPU. Each script runs on a remote NVIDIA L4 through [Modal](https://modal.com).

    pip install "modal>=1.5,<2" && modal setup
    modal run gpu-execution/streams.py

Runs allocate a GPU and are billed to your Modal workspace.

## [smoke_test.py](smoke_test.py)

Runs `nvidia-smi` in a CUDA 12.8 container and saves what it sees to [results/gpu_environment.json](results/gpu_environment.json): L4, driver 580.95, 23 GB, compute 8.9.

The GPU and kernel driver belong to the host. The container gets device files and driver libraries mounted in; the image only supplies user-space CUDA.

## [execution_model.py](execution_model.py)

One 4096×4096 fp32 matmul, timed three ways after warm-up:

| Method | ms |
|---|---|
| Python timer around the call | 0.086 |
| Python timer plus `torch.cuda.synchronize()` | 11.81 |
| CUDA events | 12.08 |

`torch.mm` returns once the kernel is queued. An unsynchronized timer measures launch overhead, 140× less than the work. CUDA is asynchronous, not lazy: the kernel starts on submission, and `synchronize()` only blocks the CPU until it's done.

## [streams.py](streams.py)

**One stream is a queue.** Two matmuls submit in 0.2 ms and run back to back, 11.67 + 11.66 ms. The sum equals the total exactly.

**Two streams overlap but don't add capacity.** The same two matmuls on separate streams overlap by 10.8 ms, but B slows from 11.66 to 21.84 ms. Total drops from 23.33 to 22.44 ms, about 4%. One 4096² matmul already fills the L4.

**Small kernels tie.** 100 fp16 1024² matmuls per stream: 1.01×. The first run measured 0.79×, which was a measurement bug. All of A was queued before any of B, so the timer captured CPU submit time. `--no-interleave` reproduces it.

Streams help when the work uses different resources, such as a copy overlapping a compute kernel. Two compute-bound kernels just share the SMs.
