"""Roofline + calibrated-overhead execution model.

Per fused op:
    t = max(flops / (peak_flops * attain_gemm),
            dram_bytes / (dram_bw * attain_bw),
            sram_bytes / (sram_bw * 0.8))            # RPU only
        + n_kernels * op_overhead
Per phase: sum of ops + per-pass overhead; iterated phases multiply.

Energy:
    GPUs:  E = P_active_board * busy_time   (measured board-power basis; this
           IGNORES idle draw between replans, which favors the GPU).
    RPU-1: bottom-up: flops*pJ + SRAM bytes*pJ + DRAM bytes*pJ + static*t,
           coefficients in hw.EnergyModel (explicit, sweepable assumptions).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .hw import (ENERGY, PCIE_BW, PCIE_LATENCY_S, EnergyModel, Hardware,
                 SoftwareProfile)
from .models import Op, OpKind, Phase, Workload

MB = 1e6

# precision -> (weight bytes/param, compute-rate key, activation bytes/elem)
PRECISIONS = {
    "bf16": (2.0, "fp16", 2.0),
    "fp8": (1.0, "fp8", 1.0),
    "int8": (1.0, "int8", 1.0),
    "w4a16": (0.5, "fp16", 2.0),
    "w4a8": (0.5, "int8", 1.0),
}

SRAM_RESERVE_BYTES = 24 * MB   # scratch, double buffers, code


@dataclass
class OpCost:
    time_s: float
    flops: float
    dram_bytes: float
    sram_bytes: float
    bound: str  # "compute" | "dram" | "sram" | "overhead"
    kind: OpKind
    phase: Phase


@dataclass
class RunResult:
    workload: str
    platform: str
    mode: str                    # "gpu-only" | "copro" | "standalone"
    precision: str
    phase_time_s: dict = field(default_factory=dict)  # per-phase totals
    total_s: float = 0.0
    p99_s: float = 0.0
    energy_j: float = 0.0
    energy_parts: dict = field(default_factory=dict)
    kind_split: dict = field(default_factory=dict)    # runtime by op kind
    bound_split: dict = field(default_factory=dict)   # runtime by bottleneck
    iter_time_s: float = 0.0     # total time in the iterated loop
    iter_energy_j: float = 0.0
    sram_resident: bool = False
    notes: str = ""

    @property
    def replan_hz_max(self) -> float:
        return 1.0 / self.total_s if self.total_s > 0 else 0.0

    def avg_power_w(self, replan_hz: float, idle_w: float) -> float:
        return idle_w + self.energy_j * replan_hz


def _op_cost(op: Op, hw: Hardware, precision: str, sw: SoftwareProfile,
             weights_in_sram: bool) -> OpCost:
    wbytes_pp, ckey, abytes = PRECISIONS[precision]
    w_bytes = op.weight_params * wbytes_pp
    act_bytes = op.act_elems * abytes
    kv_bytes = (op.kv_read_elems + op.kv_write_elems) * abytes

    if hw.is_rpu:
        dram = 0.0 if weights_in_sram else w_bytes
        sram = (w_bytes if weights_in_sram else 0.0) + act_bytes + kv_bytes
    else:
        dram = w_bytes + act_bytes + kv_bytes
        sram = 0.0

    peak = hw.peak_flops[ckey]
    t_compute = op.flops / (peak * sw.attain_gemm) if op.flops else 0.0
    if op.kind == OpKind.MEMOP:
        t_compute = 0.0  # bandwidth-only lump

    bw_attain = sw.attain_bw if dram > 32 * MB else sw.attain_bw_small
    t_dram = dram / (hw.dram_bw * bw_attain) if dram else 0.0
    t_sram = sram / (hw.sram_bw * 0.8) if (sram and hw.sram_bw) else 0.0
    t_over = op.n_kernels * sw.op_overhead_s

    body = max(t_compute, t_dram, t_sram)
    bound = "overhead" if t_over > body else (
        "compute" if body == t_compute else ("dram" if body == t_dram else "sram"))
    return OpCost(body + t_over, op.flops, dram, sram, bound, op.kind, op.phase)


def _rpu_energy(costs: list[OpCost], time_s: float, precision: str,
                em: EnergyModel) -> dict:
    _, ckey, _ = PRECISIONS[precision]
    e_compute = sum(em.flop_j(c.flops, ckey) for c in costs)
    e_sram = sum(c.sram_bytes for c in costs) * em.pj_per_byte_sram * 1e-12
    e_dram = sum(c.dram_bytes for c in costs) * em.pj_per_byte_dram * 1e-12
    e_static = em.static_w * time_s
    return {"compute": e_compute, "sram": e_sram, "dram": e_dram,
            "static": e_static}


def run_platform(w: Workload, hw: Hardware, precision: str = "bf16",
                 iter_precision: str | None = None,
                 sw: SoftwareProfile | None = None,
                 phases: tuple[Phase, ...] = tuple(Phase),
                 em: EnergyModel = ENERGY) -> RunResult:
    """Run all (or selected) phases of a workload on one device."""
    sw = sw or hw.sw
    iter_precision = iter_precision or precision

    # SRAM residency: pin the iterated network's weights if they fit
    resident = False
    if hw.is_rpu:
        wbytes_pp, _, abytes = PRECISIONS[iter_precision]
        kv_bytes = w.xfer_conditioning_bytes * abytes
        need = w.iter_weight_params * wbytes_pp + kv_bytes + SRAM_RESERVE_BYTES
        resident = need <= hw.sram_bytes

    phase_costs: dict[Phase, list[OpCost]] = {p: [] for p in Phase}
    for op in w.ops:
        if op.phase not in phases:
            continue
        prec = iter_precision if op.phase in (Phase.ITER, Phase.DECODE) else precision
        in_sram = resident and op.phase in (Phase.ITER, Phase.DECODE)
        phase_costs[op.phase].append(_op_cost(op, hw, prec, sw, in_sram))

    repeats = {Phase.VISION: 1, Phase.PREFILL: 1,
               Phase.ITER: w.n_iter, Phase.DECODE: w.n_decode}
    phase_time: dict[str, float] = {}
    total = 0.0
    all_costs: list[OpCost] = []
    iter_time = 0.0
    for ph, costs in phase_costs.items():
        if not costs or repeats[ph] == 0:
            continue
        once = sum(c.time_s for c in costs) + sw.pass_overhead_s
        t = once * repeats[ph]
        phase_time[ph.value] = t
        total += t
        for _ in range(repeats[ph]):
            all_costs.extend(costs)
        if ph in (Phase.ITER, Phase.DECODE):
            iter_time += t

    # energy
    if hw.is_rpu:
        # split coefficients between prefix precision and iter precision by
        # using iter precision for iter-phase costs
        iter_costs = [c for c in all_costs if c.phase in (Phase.ITER, Phase.DECODE)]
        pre_costs = [c for c in all_costs if c.phase not in (Phase.ITER, Phase.DECODE)]
        e_iter = _rpu_energy(iter_costs, iter_time, iter_precision, em)
        e_pre = _rpu_energy(pre_costs, total - iter_time, precision, em)
        parts = {k: e_iter[k] + e_pre[k] for k in e_iter}
        energy = sum(parts.values())
        iter_energy = sum(e_iter.values())
    else:
        # GPU board power scaled by what the silicon is actually doing:
        # compute-bound time draws near-peak; bandwidth/overhead-bound time
        # draws less (SMs idle, memory controller busy). This deliberately
        # UNDERSTATES GPU energy relative to a flat active-power model.
        act_frac = {"compute": 0.90, "dram": 0.60, "sram": 0.70,
                    "overhead": 0.45}

        def _p_eff(costs: list[OpCost]) -> float:
            t = sum(c.time_s for c in costs)
            if t == 0:
                return hw.power_active_w
            f = sum(act_frac[c.bound] * c.time_s for c in costs) / t
            return hw.power_idle_w + (hw.power_active_w - hw.power_idle_w) * f

        energy = _p_eff(all_costs) * total
        iter_costs = [c for c in all_costs if c.phase in (Phase.ITER, Phase.DECODE)]
        iter_energy = _p_eff(iter_costs) * iter_time
        parts = {"board": energy}

    kind_split: dict[str, float] = {}
    bound_split: dict[str, float] = {}
    for c in all_costs:
        kind_split[c.kind.value] = kind_split.get(c.kind.value, 0) + c.time_s
        bound_split[c.bound] = bound_split.get(c.bound, 0) + c.time_s

    return RunResult(
        workload=w.short, platform=f"{hw.short} ({sw.name}, {precision}"
        + (f"/{iter_precision}" if iter_precision != precision else "") + ")",
        mode="standalone" if hw.is_rpu else "gpu-only",
        precision=precision, phase_time_s=phase_time, total_s=total,
        p99_s=total * hw.jitter_p99, energy_j=energy, energy_parts=parts,
        kind_split=kind_split, bound_split=bound_split,
        iter_time_s=iter_time, iter_energy_j=iter_energy,
        sram_resident=resident)


def run_copro(w: Workload, host: Hardware, rpu: Hardware,
              host_precision: str = "fp8", rpu_precision: str = "w4a8",
              host_sw: SoftwareProfile | None = None,
              em: EnergyModel = ENERGY) -> RunResult:
    """Co-processor mode: host keeps vision+prefill (+ its whole software
    stack); the RPU executes only the iterated action-generation subgraph.
    Conditioning (prefix KV / VLM tokens) crosses PCIe once per replan."""
    hostr = run_platform(w, host, host_precision, sw=host_sw,
                         phases=(Phase.VISION, Phase.PREFILL))
    rpur = run_platform(w, rpu, rpu_precision, iter_precision=rpu_precision,
                        phases=(Phase.ITER, Phase.DECODE), em=em)

    xfer_bytes = w.xfer_conditioning_bytes  # fp8 conditioning
    t_xfer = PCIE_LATENCY_S + xfer_bytes / PCIE_BW
    e_xfer = xfer_bytes * em.pj_per_byte_pcie * 1e-12

    total = hostr.total_s + t_xfer + rpur.total_s
    p99 = hostr.total_s * host.jitter_p99 + t_xfer * 1.1 \
        + rpur.total_s * rpu.jitter_p99
    energy = hostr.energy_j + e_xfer + rpur.energy_j
    phase_time = dict(hostr.phase_time_s)
    phase_time["xfer"] = t_xfer
    phase_time.update(rpur.phase_time_s)

    res = RunResult(
        workload=w.short,
        platform=f"{host.short}+{rpu.short} copro ({rpu_precision} expert)",
        mode="copro", precision=rpu_precision, phase_time_s=phase_time,
        total_s=total, p99_s=p99, energy_j=energy,
        energy_parts={"host": hostr.energy_j, "xfer": e_xfer,
                      **{f"rpu_{k}": v for k, v in rpur.energy_parts.items()}},
        kind_split=rpur.kind_split, bound_split=rpur.bound_split,
        iter_time_s=rpur.total_s, iter_energy_j=rpur.energy_j,
        sram_resident=rpur.sram_resident)
    res.notes = f"host {hostr.total_s*1e3:.1f} ms | rpu {rpur.total_s*1e3:.2f} ms"
    return res
