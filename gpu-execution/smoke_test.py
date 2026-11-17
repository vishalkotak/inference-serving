"""Run nvidia-smi on a remote L4 through Modal and save what the container sees.

    modal run gpu-execution/smoke_test.py
"""
import json
import pathlib

import modal

app = modal.App("gpu-smoke-test")
# GOTCHA: a base CUDA image has user-space CUDA only. The kernel driver and the GPU
# belong to the host; Modal mounts the device files and driver libraries at run time.
image = modal.Image.from_registry("nvidia/cuda:12.8.1-base-ubuntu22.04",
                                  add_python="3.12").entrypoint([])
RESULT_PATH = pathlib.Path(__file__).parent / "results" / "gpu_environment.json"


@app.function(image=image, gpu="L4", timeout=300)
def inspect_gpu() -> dict[str, object]:
    """Return the GPU name, driver, memory and compute capability as seen inside the container."""
    import subprocess

    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True)
    fields = [field.strip() for field in completed.stdout.strip().split(",")]
    if len(fields) != 4:
        raise RuntimeError(f"expected four fields, got {completed.stdout!r}")
    name, driver_version, memory_mib, compute_capability = fields
    return {"gpu_name": name, "driver_version": driver_version,
            "memory_mib": int(memory_mib), "compute_capability": compute_capability}


@app.local_entrypoint()
def main() -> None:
    """Run inspect_gpu remotely, check it saw an L4, and write the result to results/."""
    gpu_environment = inspect_gpu.remote()
    assert "L4" in gpu_environment["gpu_name"], gpu_environment
    RESULT_PATH.write_text(json.dumps(gpu_environment, indent=2, sort_keys=True) + "\n")
    print(json.dumps(gpu_environment, indent=2))
