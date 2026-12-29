"""Fused Q/K RMSNorm + NeoX half-split RoPE (`torch.library.triton_op` Fwd + Persistent Bwd).

Designed for NVIDIA GB10 (`sm_121`, 48 SMs, unified LPDDR5X) and standard CUDA GPUs:
  - Single-launch asymmetric GQA (`Hq != Hkv`) forward kernel reading arbitrary 4D
    `[B, T, H, D]` strided views (`stride(-1) == 1`, e.g., directly from packed `w_qkv.split`)
    without intermediate `.contiguous()` materialization copies.
  - Wave-aligned persistent CTA backward kernel accumulating `dwq` and `dwk` in FP32
    registers without global atomics and reading transposed `[B, T, H, D]` cotangents
    zero-copy.
  - Registered via `torch.library.triton_op` + `wrap_triton` + `register_autograd` so
    `torch.compile(fullgraph=True)` traces through forward and backward with 0 graph breaks.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

DEFAULT_SM121_NUM_SMS = 48
SUPPORTED_HALF_DS = (8, 16, 32, 64, 128, 256)
SUPPORTED_HEAD_DIMS = (16, 32, 64, 128, 256, 512)
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
MAX_TILE_ELEMS = 16384

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

HAS_TRITON_OP = bool(
    HAS_TRITON
    and hasattr(torch, "library")
    and hasattr(torch.library, "triton_op")
    and hasattr(torch.library, "wrap_triton")
)

_DEVICE_SM_COUNT_CACHE: dict[int, int] = {}


def _get_device_sm_count(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return DEFAULT_SM121_NUM_SMS
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DEVICE_SM_COUNT_CACHE.get(idx)
    if cached is not None:
        return cached
    sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    _DEVICE_SM_COUNT_CACHE[idx] = sms
    return sms


def _wave_aligned_cta_count(total_tiles: int, num_sms: int, max_waves: int = 4) -> int:
    if total_tiles <= num_sms:
        return max(1, total_tiles)
    full_waves = min(max_waves, max(1, total_tiles // num_sms))
    return full_waves * num_sms


def _select_num_warps(max_block_h: int, half_d: int) -> int:
    elems = max_block_h * half_d
    if elems >= 2048:
        return 8
    if elems >= 512:
        return 4
    return 2


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `[seq_len, head_dim // 2]` cosine and sine tables for NeoX half-split RoPE."""
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive and even, got {head_dim}")
    dev = torch.device("cpu") if device is None else torch.device(device)
    half_d = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half_d, device=dev, dtype=torch.float32) / half_d))
    t = torch.arange(seq_len, device=dev, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, T, H, D] tensors for q and k, got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    b, t, hq, d = q.shape
    bk, tk, hkv, dk = k.shape
    if (b, t, d) != (bk, tk, dk):
        raise ValueError(
            f"q shape {tuple(q.shape)} and k shape {tuple(k.shape)} must match on (B, T, D)"
        )
    if d <= 0 or d % 2 != 0:
        raise ValueError(f"Head dimension D must be positive and even, got D={d}")
    half_d = d // 2
    if wq.shape != (d,) or wk.shape != (d,):
        raise ValueError(
            f"Expected wq and wk shape ({d},), got {tuple(wq.shape)} and {tuple(wk.shape)}"
        )
    if (
        cos.ndim != 2
        or sin.ndim != 2
        or cos.shape[0] < t
        or sin.shape[0] < t
        or cos.shape[1] != half_d
        or sin.shape[1] != half_d
    ):
        raise ValueError(
            f"Expected cos and sin shape (>={t}, {half_d}), got {tuple(cos.shape)} and {tuple(sin.shape)}"
        )
    if len({q.device, k.device, wq.device, wk.device, cos.device, sin.device}) != 1:
        raise ValueError("All tensor inputs must reside on the same device")
    if q.dtype != k.dtype:
        raise ValueError(f"q.dtype ({q.dtype}) and k.dtype ({k.dtype}) must match")
    if not q.is_floating_point() or not wq.is_floating_point() or not wk.is_floating_point():
        raise ValueError("q, k, wq, and wk must be floating-point tensors")
    if not cos.is_floating_point() or not sin.is_floating_point():
        raise ValueError("cos and sin must be floating-point tensors")
    return b, t, hq, hkv, d, half_d


def is_triton_k1_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    """Return True if inputs are valid and supported by the fused CUDA Triton kernel."""
    b, t, hq, hkv, _d, half_d = _validate_inputs(q, k, wq, wk, cos, sin)
    if not (HAS_TRITON_OP and q.is_cuda):
        return False
    if q.dtype not in SUPPORTED_DTYPES:
        return False
    if wq.dtype not in SUPPORTED_DTYPES or wk.dtype not in SUPPORTED_DTYPES:
        return False
    if cos.dtype not in SUPPORTED_DTYPES or sin.dtype not in SUPPORTED_DTYPES:
        return False
    if half_d not in SUPPORTED_HALF_DS:
        return False
    if b * t <= 0 or hq <= 0 or hkv <= 0:
        return False
    max_bh = max(triton.next_power_of_2(hq), triton.next_power_of_2(hkv))
    return max_bh * half_d <= MAX_TILE_ELEMS


def eager_rope_qknorm(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    *,
    _rope_sign: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard PyTorch Q/K RMSNorm (`F.rms_norm`) followed by NeoX half-split RoPE."""
    _, t, _, _, d, half_d = _validate_inputs(q, k, wq, wk, cos, sin)
    qn = F.rms_norm(q, (d,), wq.to(q.dtype), eps)
    kn = F.rms_norm(k, (d,), wk.to(k.dtype), eps)
    c = cos[:t].to(q.dtype).unsqueeze(0).unsqueeze(2)
    s = sin[:t].to(q.dtype).unsqueeze(0).unsqueeze(2)
    q1, q2 = qn[..., :half_d], qn[..., half_d:]
    k1, k2 = kn[..., :half_d], kn[..., half_d:]
    if _rope_sign == 1.0:
        return (
            torch.cat([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1),
            torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1),
        )
    return (
        torch.cat([q1 * c - _rope_sign * (q2 * s), q2 * c + _rope_sign * (q1 * s)], dim=-1),
        torch.cat([k1 * c - _rope_sign * (k2 * s), k2 * c + _rope_sign * (k1 * s)], dim=-1),
    )


def fp32_reference_rope_qknorm(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64-accumulated -> FP32 mathematical ground-truth reference."""
    _, t, _, _, d, half_d = _validate_inputs(q, k, wq, wk, cos, sin)
    qf = q.double()
    kf = k.double()
    wqf = wq.double().view(1, 1, 1, d)
    wkf = wk.double().view(1, 1, 1, d)
    cf = cos[:t].double().view(1, t, 1, half_d)
    sf = sin[:t].double().view(1, t, 1, half_d)

    rrms_q = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
    rrms_k = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    uq = qf * rrms_q * wqf
    uk = kf * rrms_k * wkf

    yq = torch.cat([uq[..., :half_d] * cf - uq[..., half_d:] * sf, uq[..., half_d:] * cf + uq[..., :half_d] * sf], dim=-1)
    yk = torch.cat([uk[..., :half_d] * cf - uk[..., half_d:] * sf, uk[..., half_d:] * cf + uk[..., :half_d] * sf], dim=-1)
    return yq.float(), yk.float()


if HAS_TRITON_OP:
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def _rope_qknorm_fwd_strided_kernel(
        Q_ptr,
        K_ptr,
        WQ_ptr,
        WK_ptr,
        COS_ptr,
        SIN_ptr,
        Q_OUT_ptr,
        K_OUT_ptr,
        RRMS_Q_ptr,
        RRMS_K_ptr,
        stride_q_b,
        stride_q_t,
        stride_q_h,
        stride_k_b,
        stride_k_t,
        stride_k_h,
        stride_cos_t,
        stride_sin_t,
        T,
        Hq,
        Hkv,
        eps,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HQ: tl.constexpr,
        BLOCK_HKV: tl.constexpr,
        ROPE_SIGN: tl.constexpr,
    ):
        bt = tl.program_id(0) + tl.zeros([], dtype=tl.int64)
        b = bt // T
        t = bt % T

        offs_d_1d = tl.arange(0, HALF_D)
        offs_d = offs_d_1d[None, :]
        cos = tl.load(COS_ptr + t * stride_cos_t + offs_d_1d).to(tl.float32)[None, :]
        sin = tl.load(SIN_ptr + t * stride_sin_t + offs_d_1d).to(tl.float32)[None, :]

        wq1 = tl.load(WQ_ptr + offs_d_1d).to(tl.float32)[None, :]
        wq2 = tl.load(WQ_ptr + HALF_D + offs_d_1d).to(tl.float32)[None, :]

        offs_hq_1d = tl.arange(0, BLOCK_HQ)
        offs_hq = offs_hq_1d[:, None]
        mask_hq = offs_hq < Hq
        q_in_base = b * stride_q_b + t * stride_q_t + offs_hq * stride_q_h
        q1 = tl.load(Q_ptr + q_in_base + offs_d, mask=mask_hq, other=0.0).to(tl.float32)
        q2 = tl.load(Q_ptr + q_in_base + HALF_D + offs_d, mask=mask_hq, other=0.0).to(tl.float32)

        mean_sq_q = (tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) * (1.0 / D)
        rrms_q = tl.rsqrt(mean_sq_q + eps)
        tl.store(RRMS_Q_ptr + bt * Hq + offs_hq_1d, rrms_q, mask=offs_hq_1d < Hq)

        rrms_q_2d = rrms_q[:, None]
        uq1 = q1 * rrms_q_2d * wq1
        uq2 = q2 * rrms_q_2d * wq2
        yq1 = uq1 * cos - ROPE_SIGN * (uq2 * sin)
        yq2 = uq2 * cos + ROPE_SIGN * (uq1 * sin)

        q_out_base = bt * (Hq * D) + offs_hq * D
        tl.store(Q_OUT_ptr + q_out_base + offs_d, yq1.to(Q_OUT_ptr.dtype.element_ty), mask=mask_hq)
        tl.store(Q_OUT_ptr + q_out_base + HALF_D + offs_d, yq2.to(Q_OUT_ptr.dtype.element_ty), mask=mask_hq)

        wk1 = tl.load(WK_ptr + offs_d_1d).to(tl.float32)[None, :]
        wk2 = tl.load(WK_ptr + HALF_D + offs_d_1d).to(tl.float32)[None, :]

        offs_hkv_1d = tl.arange(0, BLOCK_HKV)
        offs_hkv = offs_hkv_1d[:, None]
        mask_hkv = offs_hkv < Hkv
        k_in_base = b * stride_k_b + t * stride_k_t + offs_hkv * stride_k_h
        k1 = tl.load(K_ptr + k_in_base + offs_d, mask=mask_hkv, other=0.0).to(tl.float32)
        k2 = tl.load(K_ptr + k_in_base + HALF_D + offs_d, mask=mask_hkv, other=0.0).to(tl.float32)

        mean_sq_k = (tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * (1.0 / D)
        rrms_k = tl.rsqrt(mean_sq_k + eps)
        tl.store(RRMS_K_ptr + bt * Hkv + offs_hkv_1d, rrms_k, mask=offs_hkv_1d < Hkv)

        rrms_k_2d = rrms_k[:, None]
        uk1 = k1 * rrms_k_2d * wk1
        uk2 = k2 * rrms_k_2d * wk2
        yk1 = uk1 * cos - ROPE_SIGN * (uk2 * sin)
        yk2 = uk2 * cos + ROPE_SIGN * (uk1 * sin)

        k_out_base = bt * (Hkv * D) + offs_hkv * D
        tl.store(K_OUT_ptr + k_out_base + offs_d, yk1.to(K_OUT_ptr.dtype.element_ty), mask=mask_hkv)
        tl.store(K_OUT_ptr + k_out_base + HALF_D + offs_d, yk2.to(K_OUT_ptr.dtype.element_ty), mask=mask_hkv)

    @triton.jit
    def _rope_qknorm_bwd_strided_kernel(
        DYQ_ptr,
        DYK_ptr,
        Q_ptr,
        K_ptr,
        WQ_ptr,
        WK_ptr,
        COS_ptr,
        SIN_ptr,
        RRMS_Q_ptr,
        RRMS_K_ptr,
        DXQ_ptr,
        DXK_ptr,
        DWQ_PART_ptr,
        DWK_PART_ptr,
        stride_dyq_b,
        stride_dyq_t,
        stride_dyq_h,
        stride_dyk_b,
        stride_dyk_t,
        stride_dyk_h,
        stride_q_b,
        stride_q_t,
        stride_q_h,
        stride_k_b,
        stride_k_t,
        stride_k_h,
        stride_cos_t,
        stride_sin_t,
        BT,
        T,
        Hq,
        Hkv,
        NUM_CTAS,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HQ: tl.constexpr,
        BLOCK_HKV: tl.constexpr,
        ROPE_SIGN: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d_1d = tl.arange(0, HALF_D)
        offs_d = offs_d_1d[None, :]

        wq1 = tl.load(WQ_ptr + offs_d_1d).to(tl.float32)[None, :]
        wq2 = tl.load(WQ_ptr + HALF_D + offs_d_1d).to(tl.float32)[None, :]
        wk1 = tl.load(WK_ptr + offs_d_1d).to(tl.float32)[None, :]
        wk2 = tl.load(WK_ptr + HALF_D + offs_d_1d).to(tl.float32)[None, :]

        dwq1_acc = tl.zeros([HALF_D], dtype=tl.float32)
        dwq2_acc = tl.zeros([HALF_D], dtype=tl.float32)
        dwk1_acc = tl.zeros([HALF_D], dtype=tl.float32)
        dwk2_acc = tl.zeros([HALF_D], dtype=tl.float32)

        offs_hq_1d = tl.arange(0, BLOCK_HQ)
        offs_hq = offs_hq_1d[:, None]
        mask_hq_1d = offs_hq_1d < Hq
        mask_hq = offs_hq < Hq

        offs_hkv_1d = tl.arange(0, BLOCK_HKV)
        offs_hkv = offs_hkv_1d[:, None]
        mask_hkv_1d = offs_hkv_1d < Hkv
        mask_hkv = offs_hkv < Hkv

        inv_d = 1.0 / D

        for bt in range(pid, BT, NUM_CTAS):
            bt64 = bt + tl.zeros([], dtype=tl.int64)
            b = bt64 // T
            t = bt64 % T
            cos = tl.load(COS_ptr + t * stride_cos_t + offs_d_1d).to(tl.float32)[None, :]
            sin = tl.load(SIN_ptr + t * stride_sin_t + offs_d_1d).to(tl.float32)[None, :]

            dyq_base = b * stride_dyq_b + t * stride_dyq_t + offs_hq * stride_dyq_h
            q_in_base = b * stride_q_b + t * stride_q_t + offs_hq * stride_q_h
            dyq1 = tl.load(DYQ_ptr + dyq_base + offs_d, mask=mask_hq, other=0.0).to(tl.float32)
            dyq2 = tl.load(DYQ_ptr + dyq_base + HALF_D + offs_d, mask=mask_hq, other=0.0).to(tl.float32)
            q1 = tl.load(Q_ptr + q_in_base + offs_d, mask=mask_hq, other=0.0).to(tl.float32)
            q2 = tl.load(Q_ptr + q_in_base + HALF_D + offs_d, mask=mask_hq, other=0.0).to(tl.float32)
            rrms_q = tl.load(RRMS_Q_ptr + bt64 * Hq + offs_hq_1d, mask=mask_hq_1d, other=0.0)[:, None]

            duq1 = dyq1 * cos + ROPE_SIGN * (dyq2 * sin)
            duq2 = -ROPE_SIGN * (dyq1 * sin) + dyq2 * cos

            qhat1 = q1 * rrms_q
            qhat2 = q2 * rrms_q
            dwq1_acc += tl.sum(duq1 * qhat1, axis=0)
            dwq2_acc += tl.sum(duq2 * qhat2, axis=0)

            dqhat1 = duq1 * wq1
            dqhat2 = duq2 * wq2
            cq = (tl.sum(dqhat1 * qhat1, axis=1) + tl.sum(dqhat2 * qhat2, axis=1))[:, None] * inv_d
            dxq1 = rrms_q * (dqhat1 - qhat1 * cq)
            dxq2 = rrms_q * (dqhat2 - qhat2 * cq)

            dxq_base = bt64 * (Hq * D) + offs_hq * D
            tl.store(DXQ_ptr + dxq_base + offs_d, dxq1.to(DXQ_ptr.dtype.element_ty), mask=mask_hq)
            tl.store(DXQ_ptr + dxq_base + HALF_D + offs_d, dxq2.to(DXQ_ptr.dtype.element_ty), mask=mask_hq)

            dyk_base = b * stride_dyk_b + t * stride_dyk_t + offs_hkv * stride_dyk_h
            k_in_base = b * stride_k_b + t * stride_k_t + offs_hkv * stride_k_h
            dyk1 = tl.load(DYK_ptr + dyk_base + offs_d, mask=mask_hkv, other=0.0).to(tl.float32)
            dyk2 = tl.load(DYK_ptr + dyk_base + HALF_D + offs_d, mask=mask_hkv, other=0.0).to(tl.float32)
            k1 = tl.load(K_ptr + k_in_base + offs_d, mask=mask_hkv, other=0.0).to(tl.float32)
            k2 = tl.load(K_ptr + k_in_base + HALF_D + offs_d, mask=mask_hkv, other=0.0).to(tl.float32)
            rrms_k = tl.load(RRMS_K_ptr + bt64 * Hkv + offs_hkv_1d, mask=mask_hkv_1d, other=0.0)[:, None]

            duk1 = dyk1 * cos + ROPE_SIGN * (dyk2 * sin)
            duk2 = -ROPE_SIGN * (dyk1 * sin) + dyk2 * cos

            khat1 = k1 * rrms_k
            khat2 = k2 * rrms_k
            dwk1_acc += tl.sum(duk1 * khat1, axis=0)
            dwk2_acc += tl.sum(duk2 * khat2, axis=0)

            dkhat1 = duk1 * wk1
            dkhat2 = duk2 * wk2
            ck = (tl.sum(dkhat1 * khat1, axis=1) + tl.sum(dkhat2 * khat2, axis=1))[:, None] * inv_d
            dxk1 = rrms_k * (dkhat1 - khat1 * ck)
            dxk2 = rrms_k * (dkhat2 - khat2 * ck)

            dxk_base = bt64 * (Hkv * D) + offs_hkv * D
            tl.store(DXK_ptr + dxk_base + offs_d, dxk1.to(DXK_ptr.dtype.element_ty), mask=mask_hkv)
            tl.store(DXK_ptr + dxk_base + HALF_D + offs_d, dxk2.to(DXK_ptr.dtype.element_ty), mask=mask_hkv)

        tl.store(DWQ_PART_ptr + pid * D + offs_d_1d, dwq1_acc)
        tl.store(DWQ_PART_ptr + pid * D + HALF_D + offs_d_1d, dwq2_acc)
        tl.store(DWK_PART_ptr + pid * D + offs_d_1d, dwk1_acc)
        tl.store(DWK_PART_ptr + pid * D + HALF_D + offs_d_1d, dwk2_acc)

    @triton_op("gb10_rope_qknorm::fwd", mutates_args=())
    def _rope_qknorm_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        rope_sign: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_in = q if q.stride(-1) == 1 else q.contiguous()
        k_in = k if k.stride(-1) == 1 else k.contiguous()
        wq_c = wq if wq.stride(-1) == 1 else wq.contiguous()
        wk_c = wk if wk.stride(-1) == 1 else wk.contiguous()
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()

        b, t, hq, d = q_in.shape
        _, _, hkv, _ = k_in.shape
        half_d = d // 2
        bt = b * t

        q_out = torch.empty((b, t, hq, d), device=q_in.device, dtype=q_in.dtype)
        k_out = torch.empty((b, t, hkv, d), device=k_in.device, dtype=k_in.dtype)
        rrms_q = torch.empty((bt * hq,), device=q_in.device, dtype=torch.float32)
        rrms_k = torch.empty((bt * hkv,), device=k_in.device, dtype=torch.float32)

        block_hq = max(1, triton.next_power_of_2(hq))
        block_hkv = max(1, triton.next_power_of_2(hkv))
        num_warps = _select_num_warps(max(block_hq, block_hkv), half_d)

        wrap_triton(_rope_qknorm_fwd_strided_kernel)[(bt,)](
            q_in,
            k_in,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            q_out,
            k_out,
            rrms_q,
            rrms_k,
            q_in.stride(0),
            q_in.stride(1),
            q_in.stride(2),
            k_in.stride(0),
            k_in.stride(1),
            k_in.stride(2),
            cos_c.stride(0),
            sin_c.stride(0),
            t,
            hq,
            hkv,
            eps,
            D=d,
            HALF_D=half_d,
            BLOCK_HQ=block_hq,
            BLOCK_HKV=block_hkv,
            ROPE_SIGN=rope_sign,
            num_warps=num_warps,
            num_stages=1,
        )
        return q_out, k_out, rrms_q, rrms_k

    @triton_op("gb10_rope_qknorm::bwd", mutates_args=())
    def _rope_qknorm_bwd_op(
        dyq: torch.Tensor,
        dyk: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rrms_q: torch.Tensor,
        rrms_k: torch.Tensor,
        rope_sign: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dyq_in = dyq if dyq.stride(-1) == 1 else dyq.contiguous()
        dyk_in = dyk if dyk.stride(-1) == 1 else dyk.contiguous()
        q_in = q if q.stride(-1) == 1 else q.contiguous()
        k_in = k if k.stride(-1) == 1 else k.contiguous()
        wq_c = wq if wq.stride(-1) == 1 else wq.contiguous()
        wk_c = wk if wk.stride(-1) == 1 else wk.contiguous()
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()

        b, t, hq, d = q_in.shape
        _, _, hkv, _ = k_in.shape
        half_d = d // 2
        bt = b * t

        dxq = torch.empty((b, t, hq, d), device=q_in.device, dtype=q_in.dtype)
        dxk = torch.empty((b, t, hkv, d), device=k_in.device, dtype=k_in.dtype)
        num_sms = _get_device_sm_count(q_in.device)
        num_ctas = _wave_aligned_cta_count(bt, num_sms=num_sms, max_waves=4)
        dwq_part = torch.empty((num_ctas, d), device=q_in.device, dtype=torch.float32)
        dwk_part = torch.empty((num_ctas, d), device=k_in.device, dtype=torch.float32)

        block_hq = max(1, triton.next_power_of_2(hq))
        block_hkv = max(1, triton.next_power_of_2(hkv))
        num_warps = _select_num_warps(max(block_hq, block_hkv), half_d)

        wrap_triton(_rope_qknorm_bwd_strided_kernel)[(num_ctas,)](
            dyq_in,
            dyk_in,
            q_in,
            k_in,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            rrms_q,
            rrms_k,
            dxq,
            dxk,
            dwq_part,
            dwk_part,
            dyq_in.stride(0),
            dyq_in.stride(1),
            dyq_in.stride(2),
            dyk_in.stride(0),
            dyk_in.stride(1),
            dyk_in.stride(2),
            q_in.stride(0),
            q_in.stride(1),
            q_in.stride(2),
            k_in.stride(0),
            k_in.stride(1),
            k_in.stride(2),
            cos_c.stride(0),
            sin_c.stride(0),
            bt,
            t,
            hq,
            hkv,
            num_ctas,
            D=d,
            HALF_D=half_d,
            BLOCK_HQ=block_hq,
            BLOCK_HKV=block_hkv,
            ROPE_SIGN=rope_sign,
            num_warps=num_warps,
            num_stages=1,
        )
        dwq = dwq_part.sum(dim=0).to(wq.dtype)
        dwk = dwk_part.sum(dim=0).to(wk.dtype)
        return dxq, dxk, dwq, dwk

    def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
        q, k, wq, wk, cos, sin, _eps, rope_sign = inputs
        _q_out, _k_out, rrms_q, rrms_k = output
        ctx.save_for_backward(q, k, wq, wk, cos, sin, rrms_q, rrms_k)
        ctx.rope_sign = float(rope_sign)

    def _backward(
        ctx: Any,
        dyq: torch.Tensor,
        dyk: torch.Tensor,
        _drrms_q: torch.Tensor | None,
        _drrms_k: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        q, k, wq, wk, cos, sin, rrms_q, rrms_k = ctx.saved_tensors
        dxq, dxk, dwq, dwk = _rope_qknorm_bwd_op(
            dyq, dyk, q, k, wq, wk, cos, sin, rrms_q, rrms_k, ctx.rope_sign
        )
        return dxq, dxk, dwq, dwk, None, None, None, None

    _rope_qknorm_fwd_op.register_autograd(_backward, setup_context=_setup_context)

    @_rope_qknorm_fwd_op.register_kernel("cpu")
    def _rope_qknorm_cpu_fallback(
        q: torch.Tensor,
        k: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        rope_sign: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_out, k_out = eager_rope_qknorm(q, k, wq, wk, cos, sin, eps=eps, _rope_sign=rope_sign)
        b, t, hq, _ = q.shape
        hkv = k.shape[2]
        rrms_q = torch.rsqrt(q.float().pow(2).mean(dim=-1) + eps).reshape(b * t * hq)
        rrms_k = torch.rsqrt(k.float().pow(2).mean(dim=-1) + eps).reshape(b * t * hkv)
        return q_out, k_out, rrms_q, rrms_k


def fused_rope_qknorm(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    *,
    allow_fallback: bool = True,
    _rope_sign: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + NeoX half-split RoPE forward and backward.

    Args:
        q: `[B, T, Hq, D]` query tensor (`bfloat16`, `float16`, or `float32`).
        k: `[B, T, Hkv, D]` key tensor (`Hq` and `Hkv` may differ for GQA/MQA).
        wq: `[D]` RMSNorm scale weight for queries.
        wk: `[D]` RMSNorm scale weight for keys.
        cos: `[>=T, D // 2]` RoPE cosine cache.
        sin: `[>=T, D // 2]` RoPE sine cache.
        eps: RMSNorm epsilon (default `1e-6`).
        allow_fallback: When `True` (default), valid inputs outside Triton kernel
            constraints (e.g. CPU tensors or non-power-of-two `D`) fall back cleanly
            to PyTorch `eager_rope_qknorm`. Set `False` to require the Triton kernel
            or raise `RuntimeError`. Malformed shapes/devices always raise `ValueError`.
    """
    _, t, _, _, _, _ = _validate_inputs(q, k, wq, wk, cos, sin)
    if is_triton_k1_supported(q, k, wq, wk, cos, sin):
        q_out, k_out, _, _ = _rope_qknorm_fwd_op(
            q, k, wq, wk, cos[:t], sin[:t], float(eps), float(_rope_sign)
        )
        return q_out, k_out
    if not allow_fallback:
        raise RuntimeError(
            f"Triton fused_rope_qknorm unsupported for q(shape={tuple(q.shape)}, "
            f"dtype={q.dtype}, device={q.device}) with allow_fallback=False"
        )
    return eager_rope_qknorm(q, k, wq, wk, cos, sin, eps=eps, _rope_sign=_rope_sign)
