#!/usr/bin/env python3
"""
clean_cuda.py — clear PyTorch CUDA memory caches.

Usage:
  python clean_cuda.py                # clean all visible GPUs (default)
  python clean_cuda.py --devices 0 1  # clean only GPU 0 and 1
  python clean_cuda.py --no-summary   # skip memory summaries
"""

import argparse
import gc
import sys
from typing import List

def main():
    parser = argparse.ArgumentParser(description="Clear PyTorch CUDA caches.")
    parser.add_argument("--devices", type=int, nargs="*", default=None,
                        help="GPU indices to clean (default: all visible).")
    parser.add_argument("--no-summary", action="store_true",
                        help="Skip memory summary printouts.")
    args = parser.parse_args()

    try:
        import torch
    except Exception as e:
        print(f"[clean-cuda] PyTorch not available: {e}", file=sys.stderr)
        sys.exit(1)

    if not torch.cuda.is_available():
        print("[clean-cuda] CUDA not available. Nothing to do.")
        sys.exit(0)

    # Determine which devices to touch
    num = torch.cuda.device_count()
    if num == 0:
        print("[clean-cuda] No CUDA devices visible.")
        sys.exit(0)

    if args.devices is None:
        devices: List[int] = list(range(num))
    else:
        devices = []
        for d in args.devices:
            if d < 0 or d >= num:
                print(f"[clean-cuda] Skipping invalid device index: {d} (visible: 0..{num-1})")
            else:
                devices.append(d)
        if not devices:
            print("[clean-cuda] No valid devices specified.")
            sys.exit(0)

    # Free Python refs (tensors/models) first
    gc.collect()

    # For each device: empty allocator cache and collect IPC handles
    for d in devices:
        try:
            torch.cuda.set_device(d)

            if not args.no_summary:
                try:
                    print(f"\n=== Before (GPU {d}) ===")
                    # memory_summary can be verbose; we truncate to first lines
                    print(torch.cuda.memory_summary(device=d, abbreviated=True))
                except Exception:
                    pass

            torch.cuda.synchronize(d)
            torch.cuda.empty_cache()      # release unoccupied cached blocks back to the driver
            torch.cuda.ipc_collect()      # free interprocess memory handles
            torch.cuda.synchronize(d)

            if not args.no_summary:
                try:
                    print(f"=== After (GPU {d}) ===")
                    print(torch.cuda.memory_summary(device=d, abbreviated=True))
                except Exception:
                    pass

            print(f"[clean-cuda] Cleaned GPU {d}")

        except Exception as e:
            print(f"[clean-cuda] Error cleaning GPU {d}: {e}", file=sys.stderr)

    print("\n[clean-cuda] Done.")

if __name__ == "__main__":
    main()
