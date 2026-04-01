# GPU Stress Test Simulator

A simple PyTorch-based workflow to simulate heavy GPU workloads or an AI model's training behavior. It uses large matrix multiplications (`torch.matmul`) to place stress on the GPU and consume VRAM. 

### Features:
- **Custom Target Utilization (%)**: It accurately simulates CPU data-loading bottlenecks typical in real-world ML workflows, allowing you to achieve targeted GPU utilization (e.g., `50%`, `70%`, `100%`) as reported by `nvidia-smi`.
- **Custom Duration**: Run tests precisely for specified duration in seconds.
- **Adjustable Memory**: Increase or decrease the size of the generated tensors for VRAM scaleability.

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

# Run a Heavy VRAM usage load (~6GB) at 50% util for 2 minutes (120s)
python stress_gpu.py --time 120 --load 50 --size 15000
```

### Script Arguments

| Argument | Type | Default | Description |
|-----------|------|---------|-------------|
| `--time` | `int` | `60` | Duration of the stress test in seconds. |
| `--load` | `int` | `100` | Target GPU utilization percentage (`1` to `100`). |
| `--size` | `int` | `8000` | Matrix size that dictates VRAM usage (`8000` is ~1GB, `15000` is ~6GB). |

## 📊 How it works
To successfully simulate the behavior of a 70% model training load on `nvidia-smi`, this script computes mathematically complex calculations extremely fast using 100% of the SM cores, then uses `.sleep()` intervals to sit idle. This perfectly replicates the standard workload pattern of PyTorch waiting for a CPU thread to load the next dataset batch from disk.
