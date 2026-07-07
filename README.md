# rpusim - robot action co-processor performance simulator

A Level-1.5 hardware performance simulator (analytical roofline + calibrated
software overheads) for the **iterated action-generation loop** of modern
robot foundation policies, comparing today's robot compute (Jetson AGX Orin,
Jetson Thor, RTX 4090) against **RPU-1**, a proposed 30 W SRAM-resident
action co-processor.

This is the artifact behind the claim, not a slide: every workload shape
comes from primary sources, every GPU baseline is validated against a
published measurement, and every RPU-1 assumption is explicit and swept in
the sensitivity analysis.

## Run it

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/python run_all.py        # validation + figures + results/RESULTS.md
./.venv/bin/python -m pytest tests/  # invariants incl. the validation contract
```

Outputs land in `results/`: `RESULTS.md`, 8 figures, `headline.csv`,
`validation.csv`.

## LaTeX memo (PDF)

```bash
cd latex && latexmk -pdf rpu1.tex
```

PDF output: `latex/build/rpu1.pdf` (also copied to `RPU-1-memo.pdf` at repo
root after build). Rebuild figures first if numbers changed:

```bash
./.venv/bin/python run_all.py && cd latex && latexmk -pdf rpu1.tex
```


## The one-paragraph thesis

Robot foundation policies have converged on a two-part structure: a VLM
prefix encoded **once** per replan, and a compact action expert (80M-600M
params) executed **repeatedly** - 10 flow steps in pi0, 4 denoising steps in
GR00T, every 5 ms in Helix S1. At batch size 1, each repetition re-reads every
expert weight, so arithmetic intensity is ~50-110 FLOP/byte while an
LPDDR-fed Jetson needs ~1,900 FLOP/byte to stay busy (machine balance, FP8).
The loop is therefore bandwidth- and dispatch-bound on every GPU - NVIDIA's
own deployment benchmarks show a ~200M-param DiT head taking **49 ms on
Thor with TensorRT**. Pinning the expert in on-die SRAM (Groq showed 230 MB
at 14 nm in 2022) turns the loop compute-bound, cuts its energy by the
SRAM-vs-LPDDR ratio (~0.15 vs ~4 pJ/bit), and makes p99 = p50 by static
scheduling. Everything else - cameras, ROS, safety, the VLM prefix - stays
on the NVIDIA host. That is the wedge.

## Methodology

```
per fused op:   t = max(FLOPs / (peak x attain),
                        DRAM bytes / (BW x attain),
                        SRAM bytes / on-die BW)     + kernel dispatch overhead
per phase:      sum(ops) + per-pass overhead;  iterated phases multiply
per replan:     vision + VLM prefill (+ PCIe handoff) + N x expert step
```

- **Workload graphs** (`rpusim/models.py`): operator-level transformer
  graphs with exact dims from openpi source (pi0: gemma_2b + 311M gemma_300m
  expert, 1 KV head, head_dim 256), the GR00T N1 paper + Isaac GR00T docs,
  and the OpenVLA paper. Param counts are asserted against published totals
  in the tests.
- **Hardware** (`rpusim/hw.py`): vendor-published dense peaks and bandwidths
  only (no sparsity marketing numbers).
- **Software profiles**: GPUs do not achieve rooflines; the gap is the
  "stock" vs "optimized" profiles (attainment fractions + dispatch/pass
  overheads), **calibrated once** against the validation anchors and then
  frozen. RPU-1 uses a conservative 60% MAC attainment (swept 45-75%).
- **Energy**: GPUs = board power scaled by roofline activity (deliberately
  favorable to GPUs: idle draw between replans is excluded). RPU-1 =
  bottom-up pJ coefficients (0.15 pJ/FLOP FP8 MAC at N4/N5-class, 1.2 pJ/B
  SRAM, 32 pJ/B LPDDR5X, 4 W static) - all swept in the sensitivity figure.
- **p99**: GPU jitter multipliers (1.15-1.35x) are *modeled assumptions*
  representing DVFS + shared-memory-controller contention with the camera/
  ISP pipeline on Jetson; the RPU 1.02x follows from static scheduling
  (Groq TSP precedent). These are flagged, not sold as measurements.

## Validation contract

12 published measurements across 3 model families and 3 platforms; the test
suite fails if any anchor drifts beyond +/-30% or the mean beyond 15%.
Current mean |error| = **8%** (see `results/validation.csv`):
pi0 Triton on 4090 (23.6/32.9/39.2 ms by camera count), pi0.5 JAX prefill/
total on 4090 (46/76 ms), OpenVLA on 4090 (163 ms) and Orin (840/336 ms
FP16/W4), GR00T N1.6 on Thor (E2E 87 ms; backbone 38 ms; DiT head 49 ms)
and Orin (DiT head 78.6 ms).

## Primary sources

Workloads
- pi0: Black et al., *pi0: A Vision-Language-Action Flow Model for General
  Robot Control* (arXiv:2410.24164); openpi source
  (github.com/Physical-Intelligence/openpi, `src/openpi/models/gemma.py`).
- pi0 optimized latency: github.com/dexmal/realtime-vla (Triton, RTX 4090).
- pi0.5 latency + the latency-hurts-control argument: Black et al.,
  *Real-Time Execution of Action Chunking Flow Policies*
  (arXiv:2506.07339).
- GR00T N1: Bjorck et al. (arXiv:2503.14734); Isaac GR00T deployment
  benchmarks (github.com/NVIDIA/Isaac-GR00T `scripts/deployment/README.md`)
  and docs (DiT: hidden 512, 32 layers, 4 denoise steps).
- OpenVLA: Kim et al. (arXiv:2406.09246); Jetson AI Lab OpenVLA page
  (jetson-ai-lab.com, AGX Orin measurements).
- OpenVLA-OFT: Kim et al., *Fine-Tuning Vision-Language-Action Models*
  (arXiv:2502.19645).
- Helix: figure.ai/news/helix (S2 7B @ 7-9 Hz + S1 80M @ 200 Hz on dual
  embedded GPUs). S1 internals are NOT public - our S1-class workload shape
  is an assumption and is labeled as such everywhere.
- Cross-check for the whole approach: Wang et al., *VLA-Perf* (NVlabs,
  arXiv:2602.18397) - an NVIDIA analytical roofline model of VLA inference
  that independently reports the action expert at ~54 FLOP/B (bf16),
  memory-bound on all hardware, and 73-83% roofline attainment for optimized
  software - all consistent with this simulator.

Hardware
- Jetson Thor T5000 datasheet DS-11945-001 (2070 FP4 sparse / 1035 FP4 dense
  / 517 FP8 dense TFLOPS; 273 GB/s LPDDR5X; 40-130 W).
- Jetson AGX Orin datasheet DS-10662-001 (GPU 170 INT8 sparse TOPS =
  85 dense; 42.5 dense FP16 TFLOPS; 204.8 GB/s; 15-60 W).
- NVIDIA Ada whitepaper (RTX 4090: 165.2 BF16 / 330.3 FP8 dense tensor
  TFLOPS, 1008 GB/s).
- Groq TSP product brief v1.5 (230 MB on-die SRAM @ 14 nm, 80 TB/s on-die,
  fully deterministic execution) - existence proof for the RPU-1 approach.
- Energy coefficients: Horowitz, ISSCC 2014 ("Computing's energy problem");
  d-Matrix published figures (SRAM ~0.3 pJ/bit vs HBM ~3 pJ/bit); industry
  LPDDR5 figures 3-10 pJ/bit. Mid-range values used, swept +/-50%.

## What this simulator is NOT

- Not a cycle-accurate model, and not a compiler: RPU-1 utilization is an
  assumption (60%, swept 45-75%), not a demonstrated mapping. Level 2
  (trace replay) and Level 3 (FPGA emulation of the scheduler + SRAM tile)
  are the next milestones and are exactly what seed capital buys.
- No thermal/DVFS modeling; Jetson numbers assume MAXN-class power modes.
- W4A8 quantization of the action expert (to fit 311M in 256 MB) is assumed
  viable; the sensitivity analysis includes the FP8-streamed fallback where
  it is not (the wedge survives).
- GR00T N1.6 internals are only partially public; the DiT config follows
  NVIDIA's docs and validates against their component timings, but exact
  parameter counts may differ.
- p99 for GPUs is modeled, not measured. The measurement harness
  (`harness/measure_vla.py`) exists to replace exactly these assumptions
  with first-party traces once hardware is available.

## Repo layout

```
rpusim/
  hw.py         platforms, software profiles, energy coefficients (cited)
  models.py     op-level workload graphs (cited dims)
  engine.py     roofline + overhead + energy execution model
  validate.py   published-measurement anchors + error table
  report.py     figures, tables, RESULTS.md
harness/        GPU measurement protocol (phase 2, needs hardware)
tests/          invariants incl. the validation contract
results/        generated: RESULTS.md, figures, CSVs
MEMO.md         investor-facing narrative built on these results
```
# onboard_hardware
