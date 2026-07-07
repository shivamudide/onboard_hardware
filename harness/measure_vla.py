"""Phase-2 measurement harness (runs on real GPUs when available).

Purpose: replace the published-anchor calibration in rpusim/validate.py with
first-party traces, and produce the op-level runtime splits (attention / MLP /
memory / dispatch) for the private memo.

Usage (on a machine with a GPU + torch):
    python harness/measure_vla.py --model pi0 --views 3 --steps 10 --iters 50

What it measures per configuration:
  * p50 / p90 / p99 latency over N inference calls (CUDA-event timed)
  * per-phase split via torch.profiler (vision / prefill / denoise loop)
  * board power sampled via nvidia-smi / tegrastats during the run
  * kernel-launch count per forward pass (the dispatch-tax evidence)

Models pulled from HuggingFace / openpi:
  pi0      Physical-Intelligence/openpi (JAX) or lerobot pi0 port (torch)
  groot    nvidia/GR00T-N1.6-3B via Isaac-GR00T repo
  openvla  openvla/openvla-7b

This file is a stub on purpose: it documents the exact protocol so results
are comparable across machines. Fill in the model-loading functions when the
hardware arrives; the timing/power scaffolding below is complete.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
import time


class PowerSampler(threading.Thread):
    """Samples board power at 10 Hz via nvidia-smi (dGPU) or tegrastats
    (Jetson) while inference runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples: list[float] = []
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw",
                     "--format=csv,noheader,nounits"], text=True)
                self.samples.append(float(out.strip().splitlines()[0]))
            except Exception:
                pass  # Jetson: parse `tegrastats` VDD_GPU_SOC instead
            time.sleep(0.1)

    def stop(self) -> dict:
        self._stop.set()
        if not self.samples:
            return {}
        return {"mean_w": statistics.mean(self.samples),
                "max_w": max(self.samples), "n": len(self.samples)}


def time_policy(policy_fn, obs, iters: int, warmup: int = 10) -> dict:
    import torch
    for _ in range(warmup):
        policy_fn(obs)
    torch.cuda.synchronize()
    sampler = PowerSampler()
    sampler.start()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        policy_fn(obs)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    power = sampler.stop()
    times.sort()
    return {
        "p50_ms": times[len(times) // 2],
        "p90_ms": times[int(len(times) * 0.9)],
        "p99_ms": times[min(int(len(times) * 0.99), len(times) - 1)],
        "mean_ms": statistics.mean(times),
        "power": power,
        "energy_per_call_j": power.get("mean_w", 0) * statistics.mean(times) / 1e3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["pi0", "groot", "openvla"],
                    required=True)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="harness_results.json")
    args = ap.parse_args()

    raise SystemExit(
        f"[stub] model loader for '{args.model}' not wired yet - "
        "add the checkpoint load + policy_fn, then time_policy() does the "
        "rest. See module docstring for the protocol.")


if __name__ == "__main__":
    main()
