"""Sanity invariants for the simulator (run: python3 -m pytest tests/ -q)."""

import dataclasses

from rpusim.engine import PRECISIONS, run_copro, run_platform
from rpusim.hw import (GPU_OPTIMIZED, JETSON_OPTIMIZED, JETSON_THOR, RPU_1,
                       RTX_4090)
from rpusim.models import (GEMMA_2B, GEMMA_300M, LLAMA2_7B, SIGLIP_400M,
                           build_groot, build_openvla, build_pi0)
from rpusim.validate import build_anchors


def test_param_counts_match_published():
    # openpi gemma.py: gemma_300m comment says "311M params"
    assert abs(GEMMA_300M.params() - 311e6) / 311e6 < 0.02
    # Gemma-2B transformer blocks ~2.0B (2.6B incl. embeddings)
    assert 1.8e9 < GEMMA_2B.params() < 2.1e9
    # SigLIP So400M ~400M
    assert 0.38e9 < SIGLIP_400M.params() < 0.45e9
    # Llama-2-7B blocks ~6.5B
    assert 6.2e9 < LLAMA2_7B.params() < 6.8e9


def test_roofline_monotonicity():
    """More flow steps must cost more time and energy; faster hardware less."""
    w5, w10 = build_pi0(flow_steps=5), build_pi0(flow_steps=10)
    r5 = run_platform(w5, JETSON_THOR, "fp8", sw=JETSON_OPTIMIZED)
    r10 = run_platform(w10, JETSON_THOR, "fp8", sw=JETSON_OPTIMIZED)
    assert r10.total_s > r5.total_s
    assert r10.energy_j > r5.energy_j

    r4090 = run_platform(w10, RTX_4090, "bf16", sw=GPU_OPTIMIZED)
    assert r4090.total_s < run_platform(w10, JETSON_THOR, "bf16").total_s


def test_sram_residency_logic():
    w = build_pi0()  # 311M expert, W4 = 156 MB -> fits in 256 MB
    r = run_platform(w, RPU_1, "fp8", iter_precision="w4a8")
    assert r.sram_resident
    big = build_pi0(expert_width=2048)  # ~1.1B expert -> does not fit
    rb = run_platform(big, RPU_1, "fp8", iter_precision="w4a8")
    assert not rb.sram_resident
    assert rb.iter_time_s > r.iter_time_s * 3  # streaming penalty is real


def test_openvla_not_accelerated():
    """Honesty invariant: 7B AR VLA must NOT show an SRAM win."""
    w = build_openvla()
    r = run_platform(w, RPU_1, "fp8", iter_precision="w4a8")
    assert not r.sram_resident
    r4090 = run_platform(w, RTX_4090, "bf16", sw=GPU_OPTIMIZED)
    assert r.total_s > r4090.total_s  # 4090 wins on AR-7B; we say so


def test_copro_accounting():
    w = build_groot()
    host = run_platform(w, JETSON_THOR, "fp8", sw=JETSON_OPTIMIZED)
    cop = run_copro(w, JETSON_THOR, RPU_1, host_precision="fp8",
                    host_sw=JETSON_OPTIMIZED, rpu_precision="fp8")
    # copro total = host prefix + xfer + rpu loop; must beat host-only total
    assert cop.total_s < host.total_s
    assert cop.energy_j < host.energy_j
    assert "xfer" in cop.phase_time_s
    assert cop.phase_time_s["xfer"] > 0


def test_energy_positive_and_decomposed():
    w = build_pi0()
    r = run_platform(w, RPU_1, "fp8", iter_precision="w4a8")
    assert r.energy_j > 0
    assert abs(sum(r.energy_parts.values()) - r.energy_j) < 1e-9
    # RPU pi0 energy must be dominated by prefill compute, not SRAM traffic
    assert r.energy_parts["compute"] > r.energy_parts["sram"]


def test_validation_within_tolerance():
    """The calibration contract: every anchor within +/-30%, mean < 15%."""
    anchors = build_anchors()
    errs = [abs(a.error_pct) for a in anchors]
    assert max(errs) <= 30.0, [(a.label, a.error_pct) for a in anchors]
    assert sum(errs) / len(errs) <= 15.0


def test_precisions_table():
    for name, (wb, ck, ab) in PRECISIONS.items():
        assert wb > 0 and ab > 0
        assert ck in JETSON_THOR.peak_flops
