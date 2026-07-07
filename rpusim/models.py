"""Workload definitions: op-level graphs of open robot foundation policies.

Shapes are taken from primary sources (model code / papers), not guessed:

  pi0 / pi0.5    Physical Intelligence openpi source (models/gemma.py,
                 models/siglip.py): PaliGemma = SigLIP-So400M vision +
                 gemma_2b (width 2048, depth 18, mlp 16384, 8 heads,
                 1 KV head, head_dim 256); action expert = gemma_300m
                 (width 1024, depth 18, mlp 4096, "311M params" per the
                 source comment). 256 tokens/camera, chunk 50 @ 50 Hz,
                 10 flow steps (pi0 paper), 5 steps used in pi0.5/RTC.

  GR00T N1/N1.6  GR00T N1 paper (arXiv:2503.14734): Eagle-2 VLM (SigLIP-2
                 + SmolLM2-1.7B), 64 image tokens/frame after pixel
                 shuffle, LLM features taken from layer 12 (of 24) =>
                 only half the LLM runs; "1.34B in the VLM". DiT action
                 head per Isaac GR00T docs: hidden 512, 32 layers,
                 8 heads, alternating self/cross attention, AdaLN,
                 chunk 16, 4 denoising steps.

  OpenVLA        OpenVLA paper (arXiv:2406.09246): Prismatic 7B =
                 DINOv2 ViT-L + SigLIP So400M fused (256 patch tokens)
                 + Llama-2-7B; 7 action tokens decoded autoregressively.

  OpenVLA-OFT    OFT recipe (arXiv:2502.19645): parallel decoding of an
                 8-step action chunk in one suffix pass + L1 head.

  Helix-S1-class Figure "Helix" blog: 80M-parameter latent-conditioned
                 visuomotor transformer at 200 Hz. Internals are not
                 public; dimensions here are stated assumptions, clearly
                 flagged in reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

M = 1e6
B = 1e9


class Phase(Enum):
    VISION = "vision"       # image encoder pass(es), once per replan
    PREFILL = "prefill"     # VLM over prefix tokens, writes KV, once per replan
    ITER = "iter"           # one flow/denoise/decode-suffix step (repeated)
    DECODE = "decode"       # one autoregressive token (repeated)


class OpKind(Enum):
    GEMM = "gemm"           # weight x activation matmul
    ATTN = "attn"           # fused flash-attention (activation x activation)
    MEMOP = "memop"         # norms / rope / residual / elementwise lump


@dataclass
class Op:
    name: str
    kind: OpKind
    phase: Phase
    flops: float = 0.0
    weight_params: float = 0.0     # parameters read (bytes depend on precision)
    act_elems: float = 0.0         # activation elements read+written
    kv_read_elems: float = 0.0     # KV-cache elements read
    kv_write_elems: float = 0.0    # KV-cache elements written
    n_kernels: int = 1             # fused-kernel count (for dispatch overhead)


@dataclass
class TransformerSpec:
    """One transformer stack (decoder block style)."""
    name: str
    depth: int
    width: int
    mlp_dim: int
    n_heads: int
    head_dim: int
    n_kv_heads: int
    gated_mlp: bool = True         # gemma/llama SwiGLU-style (3 mats) vs ViT (2)

    @property
    def q_dim(self) -> float:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> float:
        return self.n_kv_heads * self.head_dim

    def params(self) -> float:
        attn = self.width * self.q_dim + 2 * self.width * self.kv_dim \
            + self.q_dim * self.width
        mlp = (3 if self.gated_mlp else 2) * self.width * self.mlp_dim
        return self.depth * (attn + mlp)

    def layer_ops(self, phase: Phase, t_q: float, s_kv: float,
                  write_kv: bool = True, cross_kv_width: float | None = None,
                  ) -> list[Op]:
        """Ops for ONE layer processing t_q query tokens against s_kv context.

        cross_kv_width: if set, adds a cross-attention block whose K/V come
        from tokens of that width (GR00T DiT conditioning on VLM tokens).
        """
        ops: list[Op] = []
        w, qd, kvd, f = self.width, self.q_dim, self.kv_dim, self.mlp_dim

        qkv_params = w * qd + 2 * w * kvd
        ops.append(Op("qkv_proj", OpKind.GEMM, phase,
                      flops=2 * t_q * qkv_params, weight_params=qkv_params,
                      act_elems=t_q * (w + qd + 2 * kvd),
                      kv_write_elems=(2 * t_q * kvd) if write_kv else 0.0))
        ops.append(Op("attention", OpKind.ATTN, phase,
                      flops=4 * t_q * s_kv * qd,
                      act_elems=t_q * 2 * qd,
                      kv_read_elems=2 * s_kv * kvd, n_kernels=1))
        ops.append(Op("o_proj", OpKind.GEMM, phase,
                      flops=2 * t_q * qd * w, weight_params=qd * w,
                      act_elems=t_q * (qd + w)))
        if cross_kv_width is not None:
            # q/o projections + kv from conditioning tokens (kv assumed cached
            # across iterations; kv projection cost charged once in PREFILL)
            ops.append(Op("cross_qo", OpKind.GEMM, phase,
                          flops=2 * t_q * 2 * w * qd, weight_params=2 * w * qd,
                          act_elems=t_q * (w + qd)))
            ops.append(Op("cross_attn", OpKind.ATTN, phase,
                          flops=4 * t_q * s_kv * qd,
                          act_elems=t_q * 2 * qd,
                          kv_read_elems=2 * s_kv * kvd, n_kernels=1))
        n_mats = 3 if self.gated_mlp else 2
        mlp_params = n_mats * w * f
        ops.append(Op("mlp", OpKind.GEMM, phase,
                      flops=2 * t_q * mlp_params, weight_params=mlp_params,
                      act_elems=t_q * (2 * w + 2 * f), n_kernels=2))
        ops.append(Op("norms_rope_resid", OpKind.MEMOP, phase,
                      flops=10 * t_q * w, act_elems=8 * t_q * w, n_kernels=2))
        return ops

    def stack_ops(self, phase: Phase, t_q: float, s_kv: float,
                  write_kv: bool = True, cross_kv_width: float | None = None,
                  cross_s_kv: float = 0.0) -> list[Op]:
        ops: list[Op] = []
        for _ in range(self.depth):
            layer = self.layer_ops(phase, t_q, s_kv, write_kv=write_kv,
                                   cross_kv_width=cross_kv_width)
            if cross_kv_width is not None:
                for op in layer:
                    if op.name == "cross_attn":
                        op.flops = 4 * t_q * cross_s_kv * self.q_dim
                        op.kv_read_elems = 2 * cross_s_kv * self.kv_dim
            ops.extend(layer)
        return _merge_stack(ops, self.name)


def _merge_stack(ops: list[Op], stack: str) -> list[Op]:
    """Aggregate identical per-layer ops into one op with summed costs while
    keeping kernel counts (dispatch overhead scales with real kernel count)."""
    merged: dict[str, Op] = {}
    for op in ops:
        key = f"{stack}.{op.name}"
        if key not in merged:
            merged[key] = Op(key, op.kind, op.phase)
        m = merged[key]
        m.flops += op.flops
        m.weight_params += op.weight_params
        m.act_elems += op.act_elems
        m.kv_read_elems += op.kv_read_elems
        m.kv_write_elems += op.kv_write_elems
        m.n_kernels += op.n_kernels
    # first instance already counted one kernel set
    for m in merged.values():
        m.n_kernels -= 1
        m.n_kernels = max(m.n_kernels, 1)
    return list(merged.values())


# ---------------------------------------------------------------------------
# Component specs (primary-source dimensions)
# ---------------------------------------------------------------------------

SIGLIP_400M = TransformerSpec("siglip", depth=27, width=1152, mlp_dim=4304,
                              n_heads=16, head_dim=72, n_kv_heads=16,
                              gated_mlp=False)                      # ~411M
GEMMA_2B = TransformerSpec("gemma2b", depth=18, width=2048, mlp_dim=16384,
                           n_heads=8, head_dim=256, n_kv_heads=1)   # ~1.98B
GEMMA_300M = TransformerSpec("expert300m", depth=18, width=1024, mlp_dim=4096,
                             n_heads=8, head_dim=256, n_kv_heads=1)  # ~311M
SMOLLM2_HALF = TransformerSpec("smollm12L", depth=12, width=2048, mlp_dim=8192,
                               n_heads=32, head_dim=64, n_kv_heads=32)  # ~0.8B
GROOT_DIT = TransformerSpec("dit", depth=32, width=512, mlp_dim=2048,
                            n_heads=8, head_dim=64, n_kv_heads=8,
                            gated_mlp=False)                        # ~0.2B
DINOV2_L = TransformerSpec("dinov2", depth=24, width=1024, mlp_dim=4096,
                           n_heads=16, head_dim=64, n_kv_heads=16,
                           gated_mlp=False)                         # ~302M
LLAMA2_7B = TransformerSpec("llama7b", depth=32, width=4096, mlp_dim=11008,
                            n_heads=32, head_dim=128, n_kv_heads=32)  # ~6.5B
HELIX_S1 = TransformerSpec("s1", depth=12, width=640, mlp_dim=2560,
                           n_heads=10, head_dim=64, n_kv_heads=10,
                           gated_mlp=False)                         # ~76M (assumed)


@dataclass
class Workload:
    name: str
    short: str
    ops: list[Op]
    n_iter: int                    # flow/denoise steps (ITER phase repeats)
    n_decode: int                  # AR tokens (DECODE phase repeats)
    chunk_len: int                 # actions per replan
    control_hz: float              # actuation rate the chunk feeds
    replan_hz: float               # default replan cadence
    iter_weight_params: float      # params of the iterated network (SRAM target)
    xfer_conditioning_bytes: float  # host->co-processor bytes per replan (fp8)
    description: str = ""
    assumed: bool = False          # True if internals are not public

    def total_params(self) -> float:
        return sum(op.weight_params for op in self.ops
                   if op.phase in (Phase.VISION, Phase.PREFILL)) \
            + self.iter_weight_params


def build_pi0(n_cams: int = 3, n_lang: int = 20, chunk: int = 50,
              flow_steps: int = 10, expert_width: int = 1024) -> Workload:
    """pi0: PaliGemma prefix (KV written once) + 300M flow-matching action
    expert that attends to the prefix KV for `flow_steps` Euler steps.

    expert_width scales the action expert (default 1024 = the published
    gemma_300m, 311M params) for future-model sweeps; mlp_dim = 4x width as
    in the published config.
    """
    expert = TransformerSpec(f"expert_w{expert_width}", depth=18,
                             width=expert_width, mlp_dim=4 * expert_width,
                             n_heads=8, head_dim=256, n_kv_heads=1) \
        if expert_width != 1024 else GEMMA_300M
    img_tokens = 256 * n_cams
    prefix = img_tokens + n_lang
    suffix = chunk + 1                       # state token + action tokens
    ops: list[Op] = []
    # vision: all camera views batched into one encoder pass
    ops += SIGLIP_400M.stack_ops(Phase.VISION, t_q=img_tokens, s_kv=256,
                                 write_kv=False)
    ops += GEMMA_2B.stack_ops(Phase.PREFILL, t_q=prefix, s_kv=prefix)
    # one flow step: suffix tokens through the expert, attending to
    # prefix KV + suffix KV (expert KV heads match the VLM: 1 x 256)
    ops += expert.stack_ops(Phase.ITER, t_q=suffix, s_kv=prefix + suffix)
    # action in/out projections + timestep conditioning (small)
    ops.append(Op("expert.action_io", OpKind.GEMM, Phase.ITER,
                  flops=2 * suffix * (2 * expert_width * expert_width),
                  weight_params=2 * expert_width * expert_width,
                  act_elems=suffix * 2 * expert_width, n_kernels=3))
    kv_fp8_bytes = prefix * GEMMA_2B.depth * 2 * GEMMA_2B.kv_dim  # 1B/elem
    return Workload(
        name=f"pi0 ({n_cams} cams, {flow_steps} flow steps, chunk {chunk})",
        short="pi0", ops=ops, n_iter=flow_steps, n_decode=0, chunk_len=chunk,
        control_hz=50.0, replan_hz=2.0,
        iter_weight_params=expert.params() + 2 * expert_width * expert_width,
        xfer_conditioning_bytes=kv_fp8_bytes,
        description="Flow-matching VLA (Physical Intelligence pi0 config)")


def build_groot(n_frames: int = 1, n_lang: int = 20, chunk: int = 16,
                denoise_steps: int = 4) -> Workload:
    """GR00T N1/N1.6-class: Eagle-2 backbone (half-depth LLM) + DiT head."""
    vlm_tokens = 64 * n_frames + n_lang
    dit_tokens = chunk + 1                   # state + action tokens
    ops: list[Op] = []
    # SigLIP-2 encoder runs over full patch grid (256/frame), then pixel
    # shuffle compresses to 64 tokens for the LLM.
    ops += SIGLIP_400M.stack_ops(Phase.VISION, t_q=256 * n_frames, s_kv=256,
                                 write_kv=False)
    ops += SMOLLM2_HALF.stack_ops(Phase.PREFILL, t_q=vlm_tokens, s_kv=vlm_tokens)
    # DiT cross-attn KV over VLM tokens: projected once per replan
    kv_proj_params = 2 * 2048 * GROOT_DIT.kv_dim * GROOT_DIT.depth / 2
    ops.append(Op("dit.cross_kv_proj", OpKind.GEMM, Phase.PREFILL,
                  flops=2 * vlm_tokens * kv_proj_params,
                  weight_params=kv_proj_params,
                  act_elems=vlm_tokens * 2048, n_kernels=16))
    # one denoise step: self-attn over action tokens + cross-attn to VLM
    # tokens (alternating blocks -> modeled as depth/2 of each, all layers
    # carry MLP + AdaLN modulation)
    dit_iter = TransformerSpec("dit", depth=16, width=512, mlp_dim=2048,
                               n_heads=8, head_dim=64, n_kv_heads=8,
                               gated_mlp=False)
    ops += dit_iter.stack_ops(Phase.ITER, t_q=dit_tokens, s_kv=dit_tokens,
                              write_kv=False, cross_kv_width=2048,
                              cross_s_kv=vlm_tokens)
    # AdaLN modulation + embodiment-specific encoders/decoders
    ops.append(Op("dit.adaln_io", OpKind.GEMM, Phase.ITER,
                  flops=2 * dit_tokens * (32 * 6 * 512 * 512 / 4) + 2 * 20e6,
                  weight_params=32 * 6 * 512 * 512 / 4 + 20e6,
                  act_elems=dit_tokens * 512 * 8, n_kernels=6))
    dit_params = (dit_iter.params()
                  + 16 * 2 * 512 * 512 * 2            # cross q/o
                  + 32 * 6 * 512 * 512 / 4 + 20e6)    # adaln + io MLPs
    return Workload(
        name=f"GR00T-N1.6-class ({n_frames} cam, {denoise_steps} denoise, chunk {chunk})",
        short="groot", ops=ops, n_iter=denoise_steps, n_decode=0,
        chunk_len=chunk, control_hz=120.0, replan_hz=5.0,
        iter_weight_params=dit_params,
        xfer_conditioning_bytes=vlm_tokens * 2048 * 1.0
        + vlm_tokens * 16 * 2 * GROOT_DIT.kv_dim,
        description="NVIDIA GR00T-class dual-system VLA (DiT action head)")


def build_openvla(n_lang: int = 30, decode_tokens: int = 7) -> Workload:
    """OpenVLA 7B: fused dual vision encoder + Llama-2-7B, AR action tokens."""
    img_tokens = 256
    prefix = img_tokens + n_lang
    ops: list[Op] = []
    ops += DINOV2_L.stack_ops(Phase.VISION, t_q=img_tokens, s_kv=img_tokens,
                              write_kv=False)
    ops += SIGLIP_400M.stack_ops(Phase.VISION, t_q=img_tokens, s_kv=img_tokens,
                                 write_kv=False)
    ops += LLAMA2_7B.stack_ops(Phase.PREFILL, t_q=prefix, s_kv=prefix)
    # one AR decode step (t_q=1); context grows but we use the mean length
    s_mean = prefix + decode_tokens / 2
    ops += LLAMA2_7B.stack_ops(Phase.DECODE, t_q=1, s_kv=s_mean)
    ops.append(Op("lm_head", OpKind.GEMM, Phase.DECODE,
                  flops=2 * 32000 * 4096, weight_params=32000 * 4096,
                  act_elems=32000 + 4096))
    return Workload(
        name=f"OpenVLA-7B (AR, {decode_tokens} action tokens)",
        short="openvla", ops=ops, n_iter=0, n_decode=decode_tokens,
        chunk_len=1, control_hz=6.0, replan_hz=6.0,
        iter_weight_params=LLAMA2_7B.params() + 32000 * 4096,
        xfer_conditioning_bytes=prefix * 32 * 2 * LLAMA2_7B.kv_dim,
        description="Autoregressive 7B VLA (previous generation)")


def build_openvla_oft(chunk: int = 8) -> Workload:
    """OpenVLA-OFT: one parallel suffix pass predicts the whole chunk."""
    base = build_openvla()
    ops = [op for op in base.ops if op.phase in (Phase.VISION, Phase.PREFILL)]
    prefix = 286
    suffix = chunk
    ops += LLAMA2_7B.stack_ops(Phase.ITER, t_q=suffix, s_kv=prefix + suffix,
                               write_kv=False)
    ops.append(Op("l1_head", OpKind.GEMM, Phase.ITER,
                  flops=2 * suffix * 4096 * 1024, weight_params=4096 * 1024,
                  act_elems=suffix * (4096 + 1024)))
    return Workload(
        name=f"OpenVLA-OFT (parallel decode, chunk {chunk})",
        short="oft", ops=ops, n_iter=1, n_decode=0, chunk_len=chunk,
        control_hz=25.0, replan_hz=3.0,
        iter_weight_params=LLAMA2_7B.params() + 4096 * 1024,
        xfer_conditioning_bytes=286 * 32 * 2 * LLAMA2_7B.kv_dim,
        description="Parallel-decode 7B VLA (OFT recipe)")


def build_helix_s1() -> Workload:
    """Helix S1-class reactive policy: 80M visuomotor transformer @ 200 Hz.

    Figure has not published internals; this is an explicitly ASSUMED shape
    (76M transformer + small conv backbone) matching the public description.
    """
    ops: list[Op] = []
    ops.append(Op("conv_backbone", OpKind.GEMM, Phase.VISION,
                  flops=6e9, weight_params=8e6, act_elems=4e6, n_kernels=20))
    ops += HELIX_S1.stack_ops(Phase.ITER, t_q=96, s_kv=96, write_kv=False)
    ops.append(Op("s1.action_head", OpKind.GEMM, Phase.ITER,
                  flops=2 * 96 * 640 * 512, weight_params=640 * 512,
                  act_elems=96 * (640 + 512)))
    return Workload(
        name="Helix-S1-class reactive policy (80M @ 200 Hz)",
        short="s1", ops=ops, n_iter=1, n_decode=0, chunk_len=1,
        control_hz=200.0, replan_hz=200.0,
        iter_weight_params=HELIX_S1.params() + 640 * 512,
        xfer_conditioning_bytes=1 * 2048,
        description="High-rate reactive tier (dual-system System-1)",
        assumed=True)


WORKLOADS: dict[str, Callable[[], Workload]] = {
    "pi0": build_pi0,
    "groot": build_groot,
    "openvla": build_openvla,
    "oft": build_openvla_oft,
    "s1": build_helix_s1,
}
