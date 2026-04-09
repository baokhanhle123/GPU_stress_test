import torch
import time
import sys
import argparse

BYTES_PER_MIB = 1024 ** 2
BYTES_PER_GIB = 1024 ** 3
MIN_SAFE_HEADROOM_BYTES = 512 * BYTES_PER_MIB
SAFE_HEADROOM_RATIO = 0.15
VRAM_FILL_CHUNK_SIZES_MB = [512, 256, 128, 64, 32, 16, 8, 4, 1]
VRAM_TARGET_TOLERANCE_BYTES = 64 * BYTES_PER_MIB
VRAM_TARGET_TOLERANCE_RATIO = 0.02


def clamp_percentage(value):
    return max(1, min(100, value))


def format_bytes(num_bytes):
    return f"{num_bytes / BYTES_PER_GIB:.2f} GiB"


def get_used_and_total_vram(device):
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return total_bytes - free_bytes, total_bytes


def allocate_vram_fill_buffers(device, target_bytes):
    buffers = []
    used_bytes, _ = get_used_and_total_vram(device)
    remaining_bytes = max(0, target_bytes - used_bytes)

    for chunk_size_mb in VRAM_FILL_CHUNK_SIZES_MB:
        chunk_size_bytes = chunk_size_mb * BYTES_PER_MIB

        while remaining_bytes >= chunk_size_bytes:
            try:
                buffers.append(torch.empty(chunk_size_bytes, dtype=torch.uint8, device=device))
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise

                torch.cuda.empty_cache()
                break

            used_bytes, _ = get_used_and_total_vram(device)
            remaining_bytes = max(0, target_bytes - used_bytes)

    final_used_bytes, _ = get_used_and_total_vram(device)
    return buffers, final_used_bytes


def stress_gpu(duration_sec=60, target_load=100, matrix_size=8000, vram_percent=None):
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
        compute_x = torch.randn(matrix_size, matrix_size, device=device)
        compute_y = torch.randn(matrix_size, matrix_size, device=device)
        compute_out = torch.empty_like(compute_x)
        fill_buffers = []  # Keep VRAM fill allocations alive for the duration of the test.

        if vram_percent is not None:
            print("Warming up GPU kernels before targeting VRAM...")
            torch.mm(compute_x, compute_y, out=compute_out)
            torch.cuda.synchronize()

            used_bytes, total_bytes = get_used_and_total_vram(device)
            safe_headroom_bytes = max(MIN_SAFE_HEADROOM_BYTES, int(total_bytes * SAFE_HEADROOM_RATIO))
            max_target_bytes = max(used_bytes, total_bytes - safe_headroom_bytes)
            requested_target_bytes = int(total_bytes * (vram_percent / 100.0))
            effective_target_bytes = min(requested_target_bytes, max_target_bytes)
            effective_target_percent = (effective_target_bytes / total_bytes) * 100.0 if total_bytes else 0.0

            print("VRAM target diagnostics:")
            print(f"  Total VRAM: {format_bytes(total_bytes)}")
            print(f"  Requested target: {vram_percent}% ({format_bytes(requested_target_bytes)})")
            print(
                f"  Effective target: {effective_target_percent:.1f}% "
                f"({format_bytes(effective_target_bytes)}) after reserving {format_bytes(safe_headroom_bytes)} headroom"
            )

            if effective_target_bytes > used_bytes:
                print("Allocating VRAM fill buffers...")
                fill_buffers, used_bytes = allocate_vram_fill_buffers(device, effective_target_bytes)
            else:
                print("Current compute tensors already meet the effective VRAM target.")

            actual_used_bytes, _ = get_used_and_total_vram(device)
            actual_used_percent = (actual_used_bytes / total_bytes) * 100.0 if total_bytes else 0.0
            print(f"  Actual VRAM reached: {actual_used_percent:.1f}% ({format_bytes(actual_used_bytes)})")

            shortfall_tolerance = max(VRAM_TARGET_TOLERANCE_BYTES, int(total_bytes * VRAM_TARGET_TOLERANCE_RATIO))
            if effective_target_bytes - actual_used_bytes > shortfall_tolerance:
                print(
                    f"  ⚠️ Warning: could not reach the effective target exactly. "
                    f"Short by {format_bytes(effective_target_bytes - actual_used_bytes)}."
                )
        
        start_time = time.time()
        end_time = start_time + duration_sec
        last_print_time = start_time
        
        while time.time() < end_time:
            step_start = time.perf_counter()
            
            # 1. GPU Compute Phase (Simulates PyTorch Forward/Backward Pass)
            torch.mm(compute_x, compute_y, out=compute_out)
            torch.cuda.synchronize()  # Wait for GPU to finish
            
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
        print("Try reducing '--size' or '--vram-percent' if you ran out of memory.")
    
    print("\n\n✅ Stress test complete. Check your monitor script for the history.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU Stress Test Simulator")
    parser.add_argument("--time", type=int, default=60, help="Duration in seconds (e.g., 60, 600)")
    parser.add_argument("--load", type=int, default=100, help="Target GPU utilization percentage (e.g., 50, 70, 100)")
    parser.add_argument("--size", type=int, default=8000, help="Matrix size for compute tensors")
    parser.add_argument(
        "--vram-percent",
        type=int,
        default=None,
        help="Target total VRAM occupancy percentage (1-100) while preserving safe headroom",
    )
    
    args = parser.parse_args()
    
    # Ensure load is between 1 and 100
    load = clamp_percentage(args.load)
    vram_percent = clamp_percentage(args.vram_percent) if args.vram_percent is not None else None
    
    stress_gpu(duration_sec=args.time, target_load=load, matrix_size=args.size, vram_percent=vram_percent)
