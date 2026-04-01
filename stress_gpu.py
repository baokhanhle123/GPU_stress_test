import torch
import time
import sys
import argparse

def stress_gpu(duration_sec=60, target_load=100, matrix_size=8000):
    """
    Generates a GPU load by performing large matrix multiplications.
    By pausing to hit a target_load %, it perfectly simulates an AI training model 
    process that is bottlenecked by CPU data-loading.
    """
    if not torch.cuda.is_available():
        print("❌ CUDA not detected. Ensure you have an NVIDIA GPU and PyTorch with CUDA support.")
        return

    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
    print(f"🔥 Starting stress test for {duration_sec}s at {target_load}% target utilization...")
    
    device = torch.device("cuda")
    
    try:
        print(f"Allocating tensors ({matrix_size}x{matrix_size})...")
        x = torch.randn(matrix_size, matrix_size, device=device)
        y = torch.randn(matrix_size, matrix_size, device=device)
        
        start_time = time.time()
        end_time = start_time + duration_sec
        last_print_time = start_time
        
        while time.time() < end_time:
            step_start = time.perf_counter()
            
            # 1. GPU Compute Phase (Simulates PyTorch Forward/Backward Pass)
            _ = torch.matmul(x, y)
            torch.cuda.synchronize() # Wait for GPU to finish
            
            step_end = time.perf_counter()
            work_duration = step_end - step_start
            
            # 2. CPU Data-Loading Phase (Simulates bottleneck to hit target load)
            if target_load < 100:
                sleep_duration = work_duration * ((100.0 - target_load) / target_load)
                if sleep_duration > 0:
                    time.sleep(sleep_duration)
            
            # Print a dot every 1 second to show it's alive without spamming
            if time.time() - last_print_time >= 1.0:
                sys.stdout.write(".")
                sys.stdout.flush()
                last_print_time = time.time()
            
    except KeyboardInterrupt:
        print("\n\n🛑 Stress test stopped by user.")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        print("Try reducing the 'matrix_size' if you ran out of memory.")
    
    print("\n\n✅ Stress test complete. Check your monitor script for the history.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU Stress Test Simulator")
    parser.add_argument("--time", type=int, default=60, help="Duration in seconds (e.g., 60, 600)")
    parser.add_argument("--load", type=int, default=100, help="Target GPU utilization percentage (e.g., 50, 70, 100)")
    parser.add_argument("--size", type=int, default=8000, help="Matrix size for VRAM usage (8000=~1GB, 15000=~6GB)")
    
    args = parser.parse_args()
    
    # Ensure load is between 1 and 100
    load = max(1, min(100, args.load))
    
    stress_gpu(duration_sec=args.time, target_load=load, matrix_size=args.size)