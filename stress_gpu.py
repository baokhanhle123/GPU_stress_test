import torch
import time
import sys

def stress_gpu(duration_sec=60, matrix_size=10000):
    """
    Generates a heavy GPU load by performing large matrix multiplications.
    """
    # 1. Check for CUDA
    if not torch.cuda.is_available():
        print("❌ CUDA not detected. Ensure you have an NVIDIA GPU and PyTorch with CUDA support.")
        return

    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
    print(f"🔥 Starting stress test for {duration_sec} seconds...")
    
    device = torch.device("cuda")
    
    try:
        # 2. Allocate Memory (VRAM usage)
        # Creating large random matrices creates memory pressure
        # 8000x8000 float32 matrix is approx 256MB. We create 3 (A, B, and Result)
        print(f"Allocating tensors ({matrix_size}x{matrix_size})...")
        x = torch.randn(matrix_size, matrix_size, device=device)
        y = torch.randn(matrix_size, matrix_size, device=device)
        
        start_time = time.time()
        end_time = start_time + duration_sec
        
        # 3. Compute Loop (Load usage)
        while time.time() < end_time:
            # Perform Matrix Multiplication (very computationally expensive)
            _ = torch.matmul(x, y)
            
            # Synchronize ensures the CPU waits for the GPU to finish the calculation
            # before looping again. This keeps the GPU pinned at 100%.
            torch.cuda.synchronize()
            
            # Optional: Print a dot every second to show it's alive
            sys.stdout.write(".")
            sys.stdout.flush()
            
    except KeyboardInterrupt:
        print("\n\n🛑 Stress test stopped by user.")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        print("Try reducing the 'matrix_size' if you ran out of memory.")
    
    print("\n\n✅ Stress test complete. Check your monitor script for the history.")

if __name__ == "__main__":
    # Adjust matrix_size: 
    # 8000 is mild (~1GB VRAM). 
    # 15000 is heavy (~6GB VRAM).
    stress_gpu(duration_sec=60, matrix_size=8000)