"""Time one 4096x4096 matmul on an L4 three ways to show CUDA launches are asynchronous.

    modal run gpu-execution/execution_model.py
"""
import modal

app = modal.App("cuda-execution-model")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch")
SIZE = 4096


@app.function(image=image, gpu="L4", timeout=300)
def compare_timing_methods() -> dict[str, float]:
    """Return launch time, synchronized wall time and CUDA event time for one matmul, in ms."""
    import time

    import torch

    left = torch.randn(SIZE, SIZE, device="cuda")
    right = torch.randn(SIZE, SIZE, device="cuda")
    product = torch.empty(SIZE, SIZE, device="cuda")
    # GOTCHA: warm up the exact op first. The first call pays for cuBLAS handle and
    # kernel selection, which would swamp every number below.
    for _ in range(5):
        torch.mm(left, right, out=product)
    torch.cuda.synchronize()

    # Returns once the kernel is queued, not when it finishes.
    launch_start = time.perf_counter()
    torch.mm(left, right, out=product)
    launch_ms = (time.perf_counter() - launch_start) * 1000
    torch.cuda.synchronize()

    wall_start = time.perf_counter()
    torch.mm(left, right, out=product)
    torch.cuda.synchronize()
    synchronized_wall_ms = (time.perf_counter() - wall_start) * 1000

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    torch.mm(left, right, out=product)
    end_event.record()
    end_event.synchronize()

    return {"launch_ms": launch_ms, "synchronized_wall_ms": synchronized_wall_ms,
            "cuda_event_ms": start_event.elapsed_time(end_event)}


@app.local_entrypoint()
def main() -> None:
    """Print the three timings."""
    for name, value in compare_timing_methods.remote().items():
        print(f"{name:22} {value:8.3f}")
