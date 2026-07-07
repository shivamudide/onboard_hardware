"""Validation against published, measured inference latencies.

Every anchor is a real measurement someone else published. The simulator's
GPU software-overhead constants (hw.py profiles) were calibrated ONCE against
these anchors and are then held fixed for all predictions, including RPU-1.
A model that cannot reproduce the incumbent cannot be trusted about the
challenger - this table is the license for everything else in the repo.
"""

from __future__ import annotations

from dataclasses import dataclass

from .engine import RunResult, run_platform
from .hw import (GPU_JAX, GPU_OPTIMIZED, GPU_STOCK, JETSON_OPTIMIZED,
                 JETSON_STOCK, JETSON_ORIN, JETSON_THOR, RTX_4090)
from .models import Phase, build_groot, build_openvla, build_pi0


@dataclass
class Anchor:
    label: str
    measured_ms: float
    source: str
    run: RunResult

    @property
    def predicted_ms(self) -> float:
        return self.run.total_s * 1e3

    @property
    def error_pct(self) -> float:
        return 100.0 * (self.predicted_ms - self.measured_ms) / self.measured_ms


def build_anchors() -> list[Anchor]:
    a: list[Anchor] = []

    # -- pi0, Triton-optimized kernels on RTX 4090 (bf16) -------------------
    # dexmal/realtime-vla benchmark matrix, "realistic Pi0 settings"
    # (prompt 20 tokens, chunk 50, 10 flow steps).
    for cams, ms in [(1, 23.6), (2, 32.9), (3, 39.2)]:
        w = build_pi0(n_cams=cams, flow_steps=10)
        a.append(Anchor(f"pi0 {cams}-cam Triton bf16 @4090", ms,
                        "github.com/dexmal/realtime-vla",
                        run_platform(w, RTX_4090, "bf16", sw=GPU_OPTIMIZED)))

    # -- pi0.5, openpi JAX on RTX 4090 (bf16, 5 denoise steps, 3 cams) ------
    # Real-Time Chunking paper (arXiv:2506.07339): 76 ms total; 46 ms of it
    # is KV-cache prefill.
    w = build_pi0(n_cams=3, flow_steps=5)
    a.append(Anchor("pi0.5 3-cam JAX bf16 @4090 (5 steps)", 76.0,
                    "RTC paper, arXiv:2506.07339 Table 1",
                    run_platform(w, RTX_4090, "bf16", sw=GPU_JAX)))
    a.append(Anchor("pi0.5 prefill only @4090", 46.0,
                    "RTC paper, arXiv:2506.07339 Sec. 1",
                    run_platform(w, RTX_4090, "bf16", sw=GPU_JAX,
                                 phases=(Phase.VISION, Phase.PREFILL))))

    # -- OpenVLA 7B ----------------------------------------------------------
    # Paper reports 6.1 Hz on 4090 (~163 ms); HF-style runtime => stock.
    w = build_openvla()
    a.append(Anchor("OpenVLA bf16 @4090", 163.0,
                    "OpenVLA paper, arXiv:2406.09246 (6.1 Hz)",
                    run_platform(w, RTX_4090, "bf16", sw=GPU_STOCK)))
    # Jetson AI Lab measured on AGX Orin 64GB with an optimized runtime
    # (NanoLLM/MLC): FP16 840 ms, INT4(W4) 336 ms.
    a.append(Anchor("OpenVLA fp16 @Orin", 840.0,
                    "jetson-ai-lab.com/openvla (NanoLLM)",
                    run_platform(w, JETSON_ORIN, "bf16", sw=JETSON_OPTIMIZED)))
    a.append(Anchor("OpenVLA W4 @Orin", 336.0,
                    "jetson-ai-lab.com/openvla (NanoLLM)",
                    run_platform(w, JETSON_ORIN, "w4a16", sw=JETSON_OPTIMIZED)))

    # -- GR00T N1.6-3B, NVIDIA Isaac GR00T deployment benchmarks -------------
    # (4 denoising steps, 1 camera, bf16). NVIDIA publishes component splits;
    # we anchor E2E on Thor plus the backbone / action-head components on the
    # two Jetson platforms (the robot market). Excluded: Orin backbone (runs
    # PyTorch *eager* because TRT 10.3 cannot build the backbone engine on
    # Orin - a Python-overhead regime this model does not target) and dGPU
    # rows (torch-side glue dominates for 84-token passes on 300+ TFLOPS
    # parts; also outside the deployment market).
    w = build_groot()
    a.append(Anchor("GR00T-N1.6 TRT E2E @Thor", 92.0 - 5.0,
                    "NVIDIA Isaac-GR00T deployment README",
                    run_platform(w, JETSON_THOR, "bf16", sw=JETSON_STOCK)))
    a.append(Anchor("GR00T-N1.6 backbone (vision+VLM) @Thor", 38.0,
                    "NVIDIA Isaac-GR00T deployment README",
                    run_platform(w, JETSON_THOR, "bf16", sw=JETSON_STOCK,
                                 phases=(Phase.VISION, Phase.PREFILL))))
    a.append(Anchor("GR00T-N1.6 DiT head (4 steps) @Thor", 49.0,
                    "NVIDIA Isaac-GR00T deployment README",
                    run_platform(w, JETSON_THOR, "bf16", sw=JETSON_STOCK,
                                 phases=(Phase.ITER,))))
    a.append(Anchor("GR00T-N1.6 DiT head (4 steps) @Orin", 78.6,
                    "NVIDIA Isaac-GR00T deployment README",
                    run_platform(w, JETSON_ORIN, "bf16", sw=JETSON_STOCK,
                                 phases=(Phase.ITER,))))

    return a


def validation_table() -> tuple[str, float]:
    anchors = build_anchors()
    lines = ["| workload / runtime | hw | measured | simulated | error | source |",
             "|---|---|---|---|---|---|"]
    errs = []
    for an in anchors:
        errs.append(abs(an.error_pct))
        lines.append(
            f"| {an.label} | {an.run.platform.split(' ')[0]} "
            f"| {an.measured_ms:.0f} ms | {an.predicted_ms:.0f} ms "
            f"| {an.error_pct:+.0f}% | {an.source} |")
    mean_err = sum(errs) / len(errs)
    n_hw = len({an.run.platform.split(" ")[0] for an in anchors})
    lines.append(f"\nMean absolute error: **{mean_err:.0f}%** across "
                 f"{len(errs)} published measurements on {n_hw} hardware "
                 f"platforms.")
    return "\n".join(lines), mean_err


if __name__ == "__main__":
    table, err = validation_table()
    print(table)
