"""Measure whether two CUDA streams overlap and whether overlap buys throughput, on an L4.

    modal run gpu-execution/streams.py
    modal run gpu-execution/streams.py --no-interleave   # reproduces the 0.79x measurement bug
"""
import modal

app = modal.App("cuda-streams")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch")


@app.function(image=image, gpu="L4", timeout=300)
def same_stream(size: int = 4096) -> dict[str, float]:
    """Time two matmuls queued on one stream; return per-op and total GPU ms plus CPU submit ms."""
    import time

    import torch

    a_left, a_right, a_out = (torch.randn(size, size, device="cuda") for _ in range(3))
    b_left, b_right, b_out = (torch.randn(size, size, device="cuda") for _ in range(3))
    for _ in range(3):
        torch.mm(a_left, a_right, out=a_out)
        torch.mm(b_left, b_right, out=b_out)

    start, after_a, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    cpu_start = time.perf_counter()
    start.record()
    torch.mm(a_left, a_right, out=a_out)
    after_a.record()  # sits between A and B in the same queue
    torch.mm(b_left, b_right, out=b_out)
    end.record()
    cpu_submit_ms = (time.perf_counter() - cpu_start) * 1000
    end.synchronize()
    return {"cpu_submit_ms": cpu_submit_ms, "a_ms": start.elapsed_time(after_a),
            "b_ms": after_a.elapsed_time(end), "total_ms": start.elapsed_time(end)}


@app.function(image=image, gpu="L4", timeout=300)
def two_streams(size: int = 4096, repetitions: int = 1, half: bool = False,
                interleave: bool = True) -> dict[str, float]:
    """Run the same matmuls on one stream, then split across two; return both timings and speedup."""
    import torch

    dtype = torch.float16 if half else torch.float32
    a_left, a_right, a_out = (torch.randn(size, size, device="cuda", dtype=dtype) for _ in range(3))
    b_left, b_right, b_out = (torch.randn(size, size, device="cuda", dtype=dtype) for _ in range(3))
    stream_a, stream_b = torch.cuda.Stream(), torch.cuda.Stream()
    default_stream = torch.cuda.current_stream()
    for _ in range(10):
        torch.mm(a_left, a_right, out=a_out)
        torch.mm(b_left, b_right, out=b_out)
    torch.cuda.synchronize()

    single_start, single_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    single_start.record()
    for _ in range(repetitions):
        torch.mm(a_left, a_right, out=a_out)
    for _ in range(repetitions):
        torch.mm(b_left, b_right, out=b_out)
    single_end.record()
    single_end.synchronize()

    common_start, start_a, end_a, start_b, end_b, final = (
        torch.cuda.Event(enable_timing=True) for _ in range(6))
    common_start.record()
    # GOTCHA: both side streams wait on a marker in the default stream, so neither can
    # start before the measurement does.
    stream_a.wait_event(common_start)
    stream_b.wait_event(common_start)
    with torch.cuda.stream(stream_a):
        start_a.record()
    with torch.cuda.stream(stream_b):
        start_b.record()
    if interleave:
        for _ in range(repetitions):
            with torch.cuda.stream(stream_a):
                torch.mm(a_left, a_right, out=a_out)
            with torch.cuda.stream(stream_b):
                torch.mm(b_left, b_right, out=b_out)
    else:
        # GOTCHA: queuing all of A before any of B measures CPU submission skew, not
        # GPU overlap. B can't start until the CPU reaches it. This is the 0.79x bug.
        with torch.cuda.stream(stream_a):
            for _ in range(repetitions):
                torch.mm(a_left, a_right, out=a_out)
        with torch.cuda.stream(stream_b):
            for _ in range(repetitions):
                torch.mm(b_left, b_right, out=b_out)
    with torch.cuda.stream(stream_a):
        end_a.record()
    with torch.cuda.stream(stream_b):
        end_b.record()
    default_stream.wait_event(end_a)
    default_stream.wait_event(end_b)
    final.record()
    final.synchronize()

    single_ms = single_start.elapsed_time(single_end)
    two_stream_ms = common_start.elapsed_time(final)
    return {"single_stream_ms": single_ms, "a_ms": start_a.elapsed_time(end_a),
            "b_ms": start_b.elapsed_time(end_b), "two_stream_ms": two_stream_ms,
            "speedup": single_ms / two_stream_ms}


@app.local_entrypoint()
def main(interleave: bool = True) -> None:
    """Run the three experiments and print their numbers."""
    print("same stream, 2 x 4096^2 fp32:", same_stream.remote())
    print("two streams, 2 x 4096^2 fp32:", two_streams.remote())
    print("two streams, 2 x 100 x 1024^2 fp16:",
          two_streams.remote(size=1024, repetitions=100, half=True, interleave=interleave))
