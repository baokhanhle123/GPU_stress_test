# GPU Stress Test Simulator

A simple PyTorch-based workflow to simulate heavy GPU workloads or an AI model's training behavior. It uses large matrix multiplications (`torch.matmul`) to place stress on the GPU and consume VRAM. 

### Features:
- **Custom Target Utilization (%)**: It accurately simulates CPU data-loading bottlenecks typical in real-world ML workflows, allowing you to achieve targeted GPU utilization (e.g., `50%`, `70%`, `100%`) as reported by `nvidia-smi`.
- **Custom Duration**: Run tests precisely for specified duration in seconds.
- **Optional VRAM Fill Target**: Ask the script to hold a target percentage of total VRAM while leaving safe headroom for CUDA workspaces and system stability.
- **Adjustable Compute Size**: Tune the matrix dimensions independently from the VRAM fill target.

---

## 🛠 Prerequisites

- Python 3.x
- NVIDIA GPU (CUDA-compatible)
- PyTorch installed with CUDA support (`pip install torch`)

## 🚀 Usage

Run the script from your terminal using Python.

```bash
# Basic usage (max 100% GPU stress for 60 seconds)
python stress_gpu.py

# Simulate an AI training workload holding at ~70% GPU util for 5 minutes (300s)
python stress_gpu.py --time 300 --load 70

# Hold roughly 70% of total VRAM while keeping compute utilization high
python stress_gpu.py --time 120 --load 100 --vram-percent 70

# Increase the compute tensor size and still fill VRAM with safe headroom
python stress_gpu.py --time 120 --load 50 --size 12000 --vram-percent 80
```

### Script Arguments

| Argument | Type | Default | Description |
|-----------|------|---------|-------------|
| `--time` | `int` | `60` | Duration of the stress test in seconds. |
| `--load` | `int` | `100` | Target GPU utilization percentage (`1` to `100`). |
| `--size` | `int` | `8000` | Matrix size for the compute tensors used in the matmul loop. |
| `--vram-percent` | `int` | `None` | Optional target for total VRAM occupancy (`1` to `100`). The script reserves `max(512 MiB, 15% of total VRAM)` as safe headroom. |

## 📊 How it works
To successfully simulate the behavior of a 70% model training load on `nvidia-smi`, this script computes mathematically complex calculations extremely fast using 100% of the SM cores, then uses `.sleep()` intervals to sit idle. This replicates the standard workload pattern of PyTorch waiting for a CPU thread to load the next dataset batch from disk.

When `--vram-percent` is provided, the script also allocates persistent CUDA `uint8` buffers in descending chunk sizes until it gets close to the requested VRAM occupancy. It measures VRAM using CUDA free/total memory so the result tracks `nvidia-smi` more closely than relying only on PyTorch tensor sizes.
