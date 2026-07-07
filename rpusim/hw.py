"""Hardware descriptions and software-stack profiles.

All baseline numbers are vendor-published peak specs (citations inline).
Software efficiency factors are NOT assumed: they are calibrated in
validate.py against published measured latencies and held fixed everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

GB = 1e9
MB = 1e6
TFLOP = 1e12


@dataclass(frozen=True)
class SoftwareProfile:
    """Models the software stack tax that sits on top of the hardware roofline.

    attain_gemm:    fraction of peak tensor throughput achieved on large
                    (prefill-class) GEMMs.
    attain_bw:      fraction of peak DRAM bandwidth achieved on large streams
                    (weight streaming during batch-1 decode/denoise).
    attain_bw_small:fraction of peak DRAM bandwidth achieved on small tensors
                    (norms, KV reads, activations).
    op_overhead_s:  per fused-kernel dispatch overhead (launch + sync).
    pass_overhead_s:fixed per-forward-pass overhead (runtime, sampler glue).
    """

    name: str
    attain_gemm: float
    attain_bw: float
    attain_bw_small: float
    op_overhead_s: float
    pass_overhead_s: float


# --- GPU software profiles -------------------------------------------------
# "optimized": hand-tuned inference (fused Triton/CUDA-graph kernels), the
# steelman for the incumbent. Calibrated against dexmal/realtime-vla pi0
# Triton numbers on RTX 4090 (32.9 ms, 2 cams) and the RTC paper's 46 ms
# pi0.5 KV prefill on 4090. VLA-Perf (NVlabs, arXiv:2602.18397) reports
# optimized systems reach 73-83% of roofline, consistent with these values.
# Note: dexmal/realtime-vla measures at max boost clock (2.79 GHz on 4090,
# ~10% above the clock behind NVIDIA's published peak), so a well-tuned
# Triton stack effectively attains >0.9 of nominal peak on prefill GEMMs.
GPU_OPTIMIZED = SoftwareProfile(
    name="optimized",
    attain_gemm=0.92,
    attain_bw=0.90,
    attain_bw_small=0.50,
    op_overhead_s=2e-6,
    pass_overhead_s=0.25e-3,
)

# "stock": TensorRT / HF-transformers deployment on discrete GPUs as shipped
# today. Calibrated against OpenVLA 6.1 Hz on 4090 and Isaac GR00T TRT
# numbers on 4090/L40.
GPU_STOCK = SoftwareProfile(
    name="stock",
    attain_gemm=0.65,
    attain_bw=0.85,
    attain_bw_small=0.35,
    op_overhead_s=10e-6,
    pass_overhead_s=1.2e-3,
)

# openpi's JAX/XLA serving path (what pi0 users actually run), calibrated
# against the RTC paper's 46 ms prefill / 76 ms total on 4090.
GPU_JAX = SoftwareProfile(
    name="jax-xla",
    attain_gemm=0.60,
    attain_bw=0.70,
    attain_bw_small=0.30,
    op_overhead_s=20e-6,
    pass_overhead_s=1.5e-3,
)

# Jetson-class parts pay a higher dispatch tax (weaker CPU, shared-memory
# contention). Calibrated against Isaac GR00T TRT numbers on Thor and Orin.
JETSON_STOCK = SoftwareProfile(
    name="stock-jetson",
    attain_gemm=0.50,
    attain_bw=0.70,
    attain_bw_small=0.28,
    op_overhead_s=65e-6,
    pass_overhead_s=3.0e-3,
)
JETSON_OPTIMIZED = SoftwareProfile(
    name="optimized-jetson",
    attain_gemm=0.62,
    attain_bw=0.76,
    attain_bw_small=0.40,
    op_overhead_s=6e-6,
    pass_overhead_s=1.0e-3,
)

# RPU: statically scheduled program (Groq-style determinism: the compiler
# knows cycle counts at compile time; no launches, no caches, no arbiters).
# attain_gemm is deliberately conservative for a first-generation compiler.
RPU_STATIC = SoftwareProfile(
    name="static-schedule",
    attain_gemm=0.60,
    attain_bw=0.80,
    attain_bw_small=0.70,
    op_overhead_s=0.2e-6,
    pass_overhead_s=0.05e-3,
)


@dataclass(frozen=True)
class Hardware:
    """Peak-spec description of an inference device."""

    name: str
    short: str
    # dense peak tensor throughput by precision (FLOP/s or OP/s)
    peak_flops: dict  # {"fp16": x, "fp8": y, "int8": z, "fp4": w}
    dram_bw: float  # bytes/s
    sram_bytes: float  # software-managed on-die SRAM usable for weights (0 for GPUs)
    sram_bw: float  # aggregate on-die SRAM bandwidth, bytes/s (GPUs: L2-ish, unused)
    power_active_w: float  # measured/assumed board power while running inference
    power_idle_w: float
    sw: SoftwareProfile
    is_rpu: bool = False
    # p99/p50 multiplier. GPUs: DVFS + co-running camera/ISP DMA contention on
    # the shared memory controller (Jetson) or driver jitter (dGPU); marked as
    # modeled assumption in reports. RPU: statically scheduled => near-1
    # (precedent: Groq TSP determinism whitepaper).
    jitter_p99: float = 1.15
    notes: str = ""

    def with_sw(self, sw: SoftwareProfile) -> "Hardware":
        return replace(self, sw=sw)


# ---------------------------------------------------------------------------
# Baseline platforms (vendor-published peaks; see README for links)
# ---------------------------------------------------------------------------

# Jetson AGX Orin 64GB. NVIDIA datasheet DS-10662-001:
#   GPU (Ampere, 2048 cores, 1.3 GHz): 170 INT8 sparse TOPS => 85 dense;
#   85 sparse / 42.5 dense FP16 TFLOPS (tensor cores); no FP8 support.
#   256-bit LPDDR5 @ 204.8 GB/s. Module power 15-60 W (MAXN ~60 W).
JETSON_ORIN = Hardware(
    name="Jetson AGX Orin 64GB",
    short="Orin",
    peak_flops={"fp16": 42.5 * TFLOP, "fp8": 42.5 * TFLOP, "int8": 85 * TFLOP,
                "fp4": 85 * TFLOP},  # fp8 falls back to fp16 rate; fp4 -> int8
    dram_bw=204.8 * GB,
    sram_bytes=0.0,
    sram_bw=0.0,
    power_active_w=50.0,   # MAXN inference load, below 60 W envelope
    power_idle_w=12.0,
    sw=JETSON_STOCK,
    jitter_p99=1.35,
    notes="Deployed robot fleet baseline (Ampere, no FP8).",
)

# Jetson Thor T5000. NVIDIA Thor datasheet DS-11945-001 v1.3 (MAXN, dense):
#   1035 FP4 dense | 517 FP8 dense TFLOPS (=> ~259 BF16 dense);
#   256-bit LPDDR5X @ 273 GB/s; module power 40-130 W.
JETSON_THOR = Hardware(
    name="Jetson Thor T5000",
    short="Thor",
    peak_flops={"fp16": 259 * TFLOP, "fp8": 517 * TFLOP, "int8": 517 * TFLOP,
                "fp4": 1035 * TFLOP},
    dram_bw=273 * GB,
    sram_bytes=0.0,
    sram_bw=0.0,
    power_active_w=100.0,  # MAXN inference load, below 130 W envelope
    power_idle_w=25.0,
    sw=JETSON_STOCK,
    jitter_p99=1.30,
    notes="Incumbent flagship robot module (Blackwell).",
)

# RTX 4090 (Ada). NVIDIA Ada whitepaper: 165.2 BF16 dense / 330.3 FP8 dense
# tensor TFLOPS (2x sparse); 1008 GB/s GDDR6X; 450 W TGP.
RTX_4090 = Hardware(
    name="RTX 4090 (workstation, offboard)",
    short="4090",
    peak_flops={"fp16": 165.2 * TFLOP, "fp8": 330.3 * TFLOP, "int8": 330.3 * TFLOP,
                "fp4": 330.3 * TFLOP},
    dram_bw=1008 * GB,
    sram_bytes=0.0,
    sram_bw=0.0,
    power_active_w=300.0,  # measured draw during batch-1 VLA inference << TGP
    power_idle_w=25.0,
    sw=GPU_OPTIMIZED,
    jitter_p99=1.15,
    notes="What labs actually use for teleop/dev (tethered, 300 W class).",
)

# L40 (Ada, datacenter). NVIDIA L40 datasheet: 181.05 BF16 dense / 362 FP8
# dense TFLOPS; 864 GB/s GDDR6; 300 W. Used for GR00T paper anchor.
L40 = Hardware(
    name="L40",
    short="L40",
    peak_flops={"fp16": 181 * TFLOP, "fp8": 362 * TFLOP, "int8": 362 * TFLOP,
                "fp4": 362 * TFLOP},
    dram_bw=864 * GB,
    sram_bytes=0.0,
    sram_bw=0.0,
    power_active_w=250.0,
    power_idle_w=30.0,
    sw=GPU_STOCK,
    jitter_p99=1.15,
    notes="Datacenter anchor for GR00T published numbers.",
)


# ---------------------------------------------------------------------------
# RPU-1: proposed action co-processor (this is the hypothesis under test)
# ---------------------------------------------------------------------------
# Design point rationale (precedents, not fantasy):
#   * 256 MB on-die SRAM: Groq TSP shipped 230 MB at 14nm (product brief
#     v1.5); d-Matrix Corsair carries 256 MB/chiplet at 6nm. At N5-class
#     density (~0.021 um^2/bit) 256 MB of arrays is ~45 mm^2 raw.
#   * 160 FP8 dense TFLOPS = ~61k MACs @ 1.3 GHz: a small fraction of the
#     silicon Thor spends; sized so a 3B-class VLM prefill stays usable in
#     standalone mode, but the chip is deliberately NOT a prefill monster.
#   * LPDDR5X 128-bit @ 8533 => 136 GB/s: enough to stream a VLM once per
#     replan; the iterated expert never touches DRAM (that is the whole bet).
#   * 30 W TDP board, PCIe Gen4 x8 / M.2 form factor next to a Jetson host.
RPU_1 = Hardware(
    name="RPU-1 (proposed, 30W co-processor)",
    short="RPU-1",
    peak_flops={"fp16": 80 * TFLOP, "fp8": 160 * TFLOP, "int8": 160 * TFLOP,
                "fp4": 320 * TFLOP},
    dram_bw=136 * GB,
    sram_bytes=256 * MB,
    sram_bw=16e12,  # 16 TB/s aggregate on-die (Groq: 80 TB/s at 14nm)
    power_active_w=22.0,   # bottom-up energy model is used instead; this is a cap
    power_idle_w=4.0,
    sw=RPU_STATIC,
    is_rpu=True,
    jitter_p99=1.02,  # statically scheduled; Groq-style determinism
    notes="SRAM-resident iterated-inference engine; not a general GPU.",
)


# ---------------------------------------------------------------------------
# Bottom-up energy coefficients for RPU-1 (GPUs use measured board power).
# Sources: Horowitz ISSCC'14 scaling; d-Matrix reports 0.3 pJ/bit SRAM vs
# ~3 pJ/bit HBM; industry LPDDR5(SoC+DRAM) figures 3-10 pJ/bit. We take
# mid-range values and carry them as explicit, sweepable assumptions.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EnergyModel:
    pj_per_flop_fp8: float = 0.15     # MAC energy incl. array overhead, N4/N5-class
    pj_per_byte_sram: float = 1.2     # ~0.15 pJ/bit incl. routing
    pj_per_byte_dram: float = 32.0    # LPDDR5X ~4 pJ/bit device+PHY
    pj_per_byte_pcie: float = 10.0    # SerDes + controller
    static_w: float = 4.0             # leakage + always-on (256 MB SRAM, IO)

    def flop_j(self, flops: float, precision: str) -> float:
        scale = {"fp4": 0.6, "int8": 1.0, "fp8": 1.0, "fp16": 2.2}[precision]
        return flops * self.pj_per_flop_fp8 * scale * 1e-12


ENERGY = EnergyModel()

PLATFORMS = {h.short: h for h in [JETSON_ORIN, JETSON_THOR, RTX_4090, L40, RPU_1]}

# PCIe Gen4 x8 host<->RPU link for co-processor mode
PCIE_BW = 12.0 * GB          # effective (15.75 GB/s raw)
PCIE_LATENCY_S = 150e-6      # DMA setup + driver + interrupt, per transfer
