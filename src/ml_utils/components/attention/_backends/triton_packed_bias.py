"""Triton flash-attention-2 kernels for packed (cu_seqlens) self-attention with bias.

Two independent kernels, addressed purely by which function you call - neither
is a mode of the other:

- `packed_dense_bias_attention`: packed q/k/v, bias stays dense
  `(batch_size, H, Lmax, Lmax)`.
- `packed_full_bias_attention`: packed q/k/v *and* packed bias
  `(total_pairs, H)`, built from a dense bias via `pack_bias_matrix`.

Both are self-attention only (one `cu_seqlens` for query and key) and require
a bias (there is no padding left to mask once q/k/v are packed).
"""

import math

import torch as th
import triton
import triton.language as tl

from ml_utils.torch_utils.misc import is_increasing_sequence
from ml_utils.torch_utils.types import (
    BatchedMatrixTensor,
    CulensTensor,
    PackedBiasTensor,
    PackedMHATensor,
)

from .triton_bias import (
    LN2,
    LN2_REC,
    _bwd_configs,
    _fwd_configs,
    _get_bias_strides,
    _next_power_of_2,
    _next_power_of_2_above_value,
    _prune_configs,
)

# Packed q/k/v, dense bias
# --------------------------------------------------------------------------


@triton.autotune(
    configs=_fwd_configs(),
    key=["BUCKET_SEQ", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit
def _attn_fwd_packed_dense_bias(
    Q,
    K,
    V,
    B,
    CuSeqlens,
    Out,
    Lse,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_om,
    stride_oh,
    stride_od,
    stride_lsem,
    stride_lseh,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_SEQ: tl.constexpr,
):
    off_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    off_h = tl.program_id(2)

    cu_start = tl.load(CuSeqlens + off_b).to(tl.int32)
    cu_end = tl.load(CuSeqlens + off_b + 1).to(tl.int32)
    seqlen = cu_end - cu_start

    if pid_m * BLOCK_M >= seqlen:
        return

    Q += cu_start * stride_qm + off_h * stride_qh
    K += cu_start * stride_kn + off_h * stride_kh
    V += cu_start * stride_vn + off_h * stride_vh
    Out += cu_start * stride_om + off_h * stride_oh
    B += off_b * stride_bb + off_h * stride_bh
    Lse += cu_start * stride_lsem + off_h * stride_lseh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < seqlen

    q = tl.load(
        Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=q_mask[:, None],
        other=0.0,
    )
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, seqlen, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < seqlen

        k = tl.load(
            K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=kv_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k))

        b = tl.load(
            B + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
            mask=q_mask[:, None] & kv_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        qk = qk * qk_scale + b * LN2_REC
        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        safe_m = tl.where(m_ij == float("-inf"), tl.zeros_like(m_ij), m_ij)
        alpha = tl.math.exp2(m_i - safe_m)
        p = tl.math.exp2(qk - safe_m[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        m_i = m_ij

        v = tl.load(
            V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=kv_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)

    has_attn = l_i > 0.0
    acc = tl.where(has_attn[:, None], acc / l_i[:, None], 0.0)
    lse = tl.where(has_attn, m_i + tl.math.log2(l_i), float("-inf"))

    tl.store(Lse + offs_m * stride_lsem, lse, mask=q_mask)
    tl.store(
        Out + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        acc.to(Out.dtype.element_ty),
        mask=q_mask[:, None],
    )


@triton.autotune(
    configs=_bwd_configs(),
    key=["BUCKET_SEQ", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
    reset_to_zero=["dB"],
    restore_value=["dK", "dV"],
)
@triton.jit
def _attn_bwd_dkdv_packed_dense_bias(
    Q,
    K,
    V,
    B,
    CuSeqlens,
    Lse,
    dO,
    dK,
    dV,
    dB,
    Delta,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_dkn,
    stride_dkh,
    stride_dkd,
    stride_dvn,
    stride_dvh,
    stride_dvd,
    stride_dbb,
    stride_dbh,
    stride_dbm,
    stride_dbn,
    stride_lsem,
    stride_lseh,
    qk_scale,
    BIAS_REQUIRES_ATOMIC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_SEQ: tl.constexpr,
):
    off_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    off_h = tl.program_id(2)

    cu_start = tl.load(CuSeqlens + off_b).to(tl.int32)
    cu_end = tl.load(CuSeqlens + off_b + 1).to(tl.int32)
    seqlen = cu_end - cu_start

    start_n = pid_n * BLOCK_N
    if start_n >= seqlen:
        return

    Q += cu_start * stride_qm + off_h * stride_qh
    K += cu_start * stride_kn + off_h * stride_kh
    V += cu_start * stride_vn + off_h * stride_vh
    dO += cu_start * stride_dom + off_h * stride_doh
    dK += cu_start * stride_dkn + off_h * stride_dkh
    dV += cu_start * stride_dvn + off_h * stride_dvh
    B += off_b * stride_bb + off_h * stride_bh
    dB += off_b * stride_dbb + off_h * stride_dbh
    Lse += cu_start * stride_lsem + off_h * stride_lseh
    Delta += cu_start * stride_lsem + off_h * stride_lseh

    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    kv_mask = offs_n < seqlen

    k = tl.load(
        K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=kv_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=kv_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    for start_m in range(0, seqlen, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q_mask = offs_m < seqlen
        valid = q_mask[:, None] & kv_mask[None, :]

        q = tl.load(
            Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            dO + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        lse = tl.load(Lse + offs_m * stride_lsem, mask=q_mask, other=float("-inf"))
        delta = tl.load(Delta + offs_m * stride_lsem, mask=q_mask, other=0.0)

        qk = tl.dot(q.to(k.dtype), tl.trans(k)).to(tl.float32)
        b = tl.load(
            B + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        qk = qk * qk_scale + b * LN2_REC
        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        p = tl.where(
            lse[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - lse[:, None])
        )

        dv += tl.dot(tl.trans(p.to(do.dtype)), do.to(p.dtype)).to(tl.float32)

        dp = tl.dot(do.to(v.dtype), tl.trans(v)).to(tl.float32)
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)

        dk += tl.dot(tl.trans((ds * (qk_scale * LN2)).to(q.dtype)), q).to(tl.float32)

        db_ptrs = dB + offs_m[:, None] * stride_dbm + offs_n[None, :] * stride_dbn
        if BIAS_REQUIRES_ATOMIC:
            tl.atomic_add(db_ptrs, ds.to(dB.dtype.element_ty), mask=valid)
        else:
            tl.store(db_ptrs, ds.to(dB.dtype.element_ty), mask=valid)

    tl.store(
        dK + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk.to(dK.dtype.element_ty),
        mask=kv_mask[:, None],
    )
    tl.store(
        dV + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(dV.dtype.element_ty),
        mask=kv_mask[:, None],
    )


@triton.autotune(
    configs=_bwd_configs(),
    key=["BUCKET_SEQ", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
    restore_value=["dQ"],
)
@triton.jit
def _attn_bwd_dq_packed_dense_bias(
    Q,
    K,
    V,
    B,
    CuSeqlens,
    Lse,
    dO,
    dQ,
    Delta,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_dqm,
    stride_dqh,
    stride_dqd,
    stride_lsem,
    stride_lseh,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_SEQ: tl.constexpr,
):
    off_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    off_h = tl.program_id(2)

    cu_start = tl.load(CuSeqlens + off_b).to(tl.int32)
    cu_end = tl.load(CuSeqlens + off_b + 1).to(tl.int32)
    seqlen = cu_end - cu_start

    start_m = pid_m * BLOCK_M
    if start_m >= seqlen:
        return

    Q += cu_start * stride_qm + off_h * stride_qh
    K += cu_start * stride_kn + off_h * stride_kh
    V += cu_start * stride_vn + off_h * stride_vh
    dO += cu_start * stride_dom + off_h * stride_doh
    dQ += cu_start * stride_dqm + off_h * stride_dqh
    B += off_b * stride_bb + off_h * stride_bh
    Lse += cu_start * stride_lsem + off_h * stride_lseh
    Delta += cu_start * stride_lsem + off_h * stride_lseh

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < seqlen

    q = tl.load(
        Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        dO + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    lse = tl.load(Lse + offs_m * stride_lsem, mask=q_mask, other=float("-inf"))
    delta = tl.load(Delta + offs_m * stride_lsem, mask=q_mask, other=0.0)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, seqlen, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < seqlen
        valid = q_mask[:, None] & kv_mask[None, :]

        k = tl.load(
            K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q.to(k.dtype), tl.trans(k)).to(tl.float32)
        b = tl.load(
            B + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        qk = qk * qk_scale + b * LN2_REC
        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        p = tl.where(
            lse[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - lse[:, None])
        )
        dp = tl.dot(do.to(v.dtype), tl.trans(v)).to(tl.float32)
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)

        dq += tl.dot((ds * (qk_scale * LN2)).to(k.dtype), k).to(tl.float32)

    tl.store(
        dQ + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq.to(dQ.dtype.element_ty),
        mask=q_mask[:, None],
    )


def _bias_requires_atomic(
    bias: th.Tensor, batch_size: int, num_heads: int, max_seqlen: int
) -> bool:
    """Whether the dense bias broadcasts (needs atomic accumulation in dB)."""
    target_shape = (batch_size, num_heads, max_seqlen, max_seqlen)
    return any(
        target > 1 and actual == 1
        for target, actual in zip(target_shape, bias.shape, strict=True)
    )


def _forward_packed_dense_bias(
    q: PackedMHATensor,
    k: PackedMHATensor,
    v: PackedMHATensor,
    cu_seqlens: CulensTensor,
    bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor]:
    """Launches the packed/dense-bias forward kernel and returns (out, lse)."""
    total_len, num_heads, head_dim = q.shape
    batch_size = cu_seqlens.numel() - 1
    BLOCK_D = _next_power_of_2(head_dim)
    if head_dim < 16 or head_dim != BLOCK_D:
        raise ValueError(f"head dim must be a power of 2, >= 16, got {head_dim}")

    qk_scale = sm_scale * LN2_REC
    out = th.empty_like(q, memory_format=th.contiguous_format)
    lse = th.empty((total_len, num_heads), dtype=th.float32, device=q.device)
    cu_seqlens_i32 = cu_seqlens.to(th.int32)
    sbb, sbh, sbm, sbn = _get_bias_strides(bias)
    bucket_seq = _next_power_of_2_above_value(max_seqlen)

    def grid(args: dict) -> tuple[int, int, int]:
        return (
            batch_size,
            int(triton.cdiv(max_seqlen, args["BLOCK_M"])),
            num_heads,
        )

    _attn_fwd_packed_dense_bias[grid](
        q,
        k,
        v,
        bias,
        cu_seqlens_i32,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        sbb,
        sbh,
        sbm,
        sbn,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        qk_scale,
        BLOCK_D=BLOCK_D,
        BUCKET_SEQ=bucket_seq,
    )
    return out, lse


def _backward_packed_dense_bias(
    dout: th.Tensor,
    q: PackedMHATensor,
    k: PackedMHATensor,
    v: PackedMHATensor,
    out: th.Tensor,
    lse: th.Tensor,
    cu_seqlens: CulensTensor,
    bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    """Launches the packed/dense-bias backward kernels; returns (dq, dk, dv, dbias)."""
    _, num_heads, head_dim = q.shape
    batch_size = cu_seqlens.numel() - 1
    BLOCK_D = _next_power_of_2(head_dim)
    qk_scale = sm_scale * LN2_REC

    dq = th.empty_like(q)
    dk = th.empty_like(k)
    dv = th.empty_like(v)
    dbias = th.zeros_like(bias, dtype=th.float32)

    delta = (out.float() * dout.float()).sum(-1)

    cu_seqlens_i32 = cu_seqlens.to(th.int32)
    sbb, sbh, sbm, sbn = _get_bias_strides(bias)
    sdbb, sdbh, sdbm, sdbn = _get_bias_strides(dbias)
    bias_requires_atomic = _bias_requires_atomic(
        bias, batch_size, num_heads, max_seqlen
    )
    bucket_seq = _next_power_of_2_above_value(max_seqlen)

    def dkdv_grid(args: dict) -> tuple[int, int, int]:
        return (
            batch_size,
            int(triton.cdiv(max_seqlen, args["BLOCK_N"])),
            num_heads,
        )

    _attn_bwd_dkdv_packed_dense_bias[dkdv_grid](
        q,
        k,
        v,
        bias,
        cu_seqlens_i32,
        lse,
        dout,
        dk,
        dv,
        dbias,
        delta,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        sbb,
        sbh,
        sbm,
        sbn,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        sdbb,
        sdbh,
        sdbm,
        sdbn,
        lse.stride(0),
        lse.stride(1),
        qk_scale,
        BIAS_REQUIRES_ATOMIC=bias_requires_atomic,
        BLOCK_D=BLOCK_D,
        BUCKET_SEQ=bucket_seq,
    )

    def dq_grid(args: dict) -> tuple[int, int, int]:
        return (
            batch_size,
            int(triton.cdiv(max_seqlen, args["BLOCK_M"])),
            num_heads,
        )

    _attn_bwd_dq_packed_dense_bias[dq_grid](
        q,
        k,
        v,
        bias,
        cu_seqlens_i32,
        lse,
        dout,
        dq,
        delta,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        sbb,
        sbh,
        sbm,
        sbn,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        lse.stride(0),
        lse.stride(1),
        qk_scale,
        BLOCK_D=BLOCK_D,
        BUCKET_SEQ=bucket_seq,
    )

    return dq, dk, dv, dbias.to(bias.dtype)


@th.library.custom_op("ml_utils::packed_dense_bias_attention_fwd", mutates_args=())
def _packed_dense_bias_attention_fwd(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    cu_seqlens: th.Tensor,
    bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor]:
    # Force a concrete Python int: under th.compile(dynamic=True), a SymInt
    # can otherwise flow through into the Triton grid computation and cause
    # an incorrect (too-small) launch grid -> CUDA illegal memory access.
    max_seqlen = int(max_seqlen)
    return _forward_packed_dense_bias(q, k, v, cu_seqlens, bias, max_seqlen, sm_scale)


@_packed_dense_bias_attention_fwd.register_fake
def _packed_dense_bias_attention_fwd_fake(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    cu_seqlens: th.Tensor,
    bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor]:
    total_len, num_heads, _ = q.shape
    return (
        th.empty_like(q, memory_format=th.contiguous_format),
        th.empty((total_len, num_heads), dtype=th.float32, device=q.device),
    )


@th.library.custom_op("ml_utils::packed_dense_bias_attention_bwd", mutates_args=())
def _packed_dense_bias_attention_bwd_op(
    dout: th.Tensor,
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    out: th.Tensor,
    lse: th.Tensor,
    cu_seqlens: th.Tensor,
    bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    max_seqlen = int(max_seqlen)
    return _backward_packed_dense_bias(
        dout, q, k, v, out, lse, cu_seqlens, bias, max_seqlen, sm_scale
    )


@_packed_dense_bias_attention_bwd_op.register_fake
def _packed_dense_bias_attention_bwd_op_fake(
    dout: th.Tensor,
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    out: th.Tensor,
    lse: th.Tensor,
    cu_seqlens: th.Tensor,
    bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    return (
        th.empty_like(q),
        th.empty_like(k),
        th.empty_like(v),
        # Must match the real op's actual return dtype (bias.dtype, cast back
        # down from the internal float32 accumulation - see
        # `_backward_packed_dense_bias`'s `dbias.to(bias.dtype)`), not
        # float32: a fake-rule dtype that disagrees with the real kernel's
        # output silently mismatches the byte-size Inductor plans buffers
        # with, causing CUDA illegal-memory-access crashes.
        th.empty_like(bias),
    )


def _packed_dense_bias_attention_setup_context(
    ctx: th.autograd.function.FunctionCtx,
    inputs: tuple,
    output: tuple[th.Tensor, th.Tensor],
) -> None:
    """Saves tensors/scalars from the forward call for use in the backward pass."""
    q, k, v, cu_seqlens, bias, max_seqlen, sm_scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, bias)
    ctx.max_seqlen = max_seqlen
    ctx.sm_scale = sm_scale


def _packed_dense_bias_attention_backward(
    ctx: th.autograd.function.FunctionCtx,
    grad_out: th.Tensor,
    grad_lse: th.Tensor,  # always zero - lse is not used downstream
) -> tuple:
    """Autograd backward: dispatches to the registered backward custom op."""
    q, k, v, out, lse, cu_seqlens, bias = ctx.saved_tensors
    dq, dk, dv, dbias = _packed_dense_bias_attention_bwd_op(
        grad_out.contiguous(),
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        bias,
        ctx.max_seqlen,
        ctx.sm_scale,
    )
    return dq, dk, dv, None, dbias, None, None


_packed_dense_bias_attention_fwd.register_autograd(
    _packed_dense_bias_attention_backward,
    setup_context=_packed_dense_bias_attention_setup_context,
)


def packed_dense_bias_attention(
    q: PackedMHATensor,
    k: PackedMHATensor,
    v: PackedMHATensor,
    cu_seqlens: CulensTensor,
    bias: BatchedMatrixTensor,
    max_seqlen: int | None = None,
    sm_scale: float | None = None,
) -> PackedMHATensor:
    """Packed self-attention (q/k/v via `cu_seqlens`) with a dense additive bias.

    Args:
        q: Query, packed self-attention layout. Shape (total_len, H, D). D must
            be a power of 2, >= 16.
        k: Key, same layout as q.
        v: Value, same layout as q.
        cu_seqlens: Cumulative sequence lengths. Shape (batch_size + 1,).
        bias: Additive attention bias, broadcastable to
            (batch_size, H, max_seqlen, max_seqlen). Differentiable.
        max_seqlen: Longest sequence length; computed from `cu_seqlens` if
            omitted.
        sm_scale: Pre-softmax scale factor; defaults to 1 / sqrt(D).

    Returns:
        Output tensor, packed layout, shape (total_len, H, D).
    """
    assert is_increasing_sequence(cu_seqlens)
    if max_seqlen is None:
        max_seqlen = int(th.diff(cu_seqlens).max().item())
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    out, _lse = _packed_dense_bias_attention_fwd(
        q, k, v, cu_seqlens, bias, max_seqlen, sm_scale
    )
    return out


# Packed q/k/v, packed bias
# --------------------------------------------------------------------------


def _cu_seqlens_sq(cu_seqlens: CulensTensor) -> CulensTensor:
    """Cumulative sum of squared per-sequence lengths, derived from `cu_seqlens`.

    Not a second piece of caller-supplied state: `packed_bias`'s per-batch
    block size is `seqlen_b ** 2` (not `seqlen_b`), so it needs its own
    prefix sum to be addressed - but that prefix sum is fully determined by
    `cu_seqlens` and is always recomputed from it here.
    """
    lengths = th.diff(cu_seqlens)
    squared = lengths.to(th.int64).pow(2)
    return th.cat([
        th.zeros(1, device=cu_seqlens.device, dtype=th.int32),
        th.cumsum(squared, dim=0).to(th.int32),
    ])


def pack_bias_matrix(
    bias_dense: BatchedMatrixTensor, cu_seqlens: CulensTensor
) -> PackedBiasTensor:
    """Packs a dense pairwise bias into the block-diagonal packed-bias layout.

    Args:
        bias_dense: Dense bias, shape (batch_size, Lmax, Lmax, H).
        cu_seqlens: Cumulative sequence lengths. Shape (batch_size + 1,).

    Returns:
        packed_bias: Shape (total_pairs, H), where
            total_pairs = sum(seqlen_b ** 2). Row-major per batch: the entry
            for local (i, j) within sequence b lives at
            `cu_seqlens_sq[b] + i * seqlen_b + j`.
    """
    assert is_increasing_sequence(cu_seqlens)
    max_len = bias_dense.shape[1]
    lengths = th.diff(cu_seqlens)
    positions = th.arange(max_len, device=cu_seqlens.device)
    valid = positions < lengths.unsqueeze(1)  # (batch_size, Lmax)
    pair_mask = valid.unsqueeze(1) & valid.unsqueeze(2)  # (batch_size, Lmax, Lmax)
    return bias_dense[pair_mask]


@triton.autotune(
    configs=_fwd_configs(),
    key=["BUCKET_SEQ", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit
def _attn_fwd_packed_full_bias(
    Q,
    K,
    V,
    PackedBias,
    CuSeqlens,
    CuSeqlensSq,
    Out,
    Lse,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_bp,
    stride_bh,
    stride_om,
    stride_oh,
    stride_od,
    stride_lsem,
    stride_lseh,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_SEQ: tl.constexpr,
):
    off_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    off_h = tl.program_id(2)

    cu_start = tl.load(CuSeqlens + off_b).to(tl.int32)
    cu_end = tl.load(CuSeqlens + off_b + 1).to(tl.int32)
    seqlen = cu_end - cu_start
    pair_start = tl.load(CuSeqlensSq + off_b).to(tl.int32)

    if pid_m * BLOCK_M >= seqlen:
        return

    Q += cu_start * stride_qm + off_h * stride_qh
    K += cu_start * stride_kn + off_h * stride_kh
    V += cu_start * stride_vn + off_h * stride_vh
    Out += cu_start * stride_om + off_h * stride_oh
    PackedBias += pair_start * stride_bp + off_h * stride_bh
    Lse += cu_start * stride_lsem + off_h * stride_lseh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < seqlen

    q = tl.load(
        Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=q_mask[:, None],
        other=0.0,
    )
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, seqlen, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < seqlen

        k = tl.load(
            K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=kv_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k))

        pair_idx = offs_m[:, None] * seqlen + offs_n[None, :]
        b = tl.load(
            PackedBias + pair_idx * stride_bp,
            mask=q_mask[:, None] & kv_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        qk = qk * qk_scale + b * LN2_REC
        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        safe_m = tl.where(m_ij == float("-inf"), tl.zeros_like(m_ij), m_ij)
        alpha = tl.math.exp2(m_i - safe_m)
        p = tl.math.exp2(qk - safe_m[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        m_i = m_ij

        v = tl.load(
            V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=kv_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)

    has_attn = l_i > 0.0
    acc = tl.where(has_attn[:, None], acc / l_i[:, None], 0.0)
    lse = tl.where(has_attn, m_i + tl.math.log2(l_i), float("-inf"))

    tl.store(Lse + offs_m * stride_lsem, lse, mask=q_mask)
    tl.store(
        Out + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        acc.to(Out.dtype.element_ty),
        mask=q_mask[:, None],
    )


@triton.autotune(
    configs=_bwd_configs(),
    key=["BUCKET_SEQ", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
    restore_value=["dK", "dV"],
)
@triton.jit
def _attn_bwd_dkdv_packed_full_bias(
    Q,
    K,
    V,
    PackedBias,
    CuSeqlens,
    CuSeqlensSq,
    Lse,
    dO,
    dK,
    dV,
    dPackedBias,
    Delta,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_bp,
    stride_bh,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_dkn,
    stride_dkh,
    stride_dkd,
    stride_dvn,
    stride_dvh,
    stride_dvd,
    stride_dbp,
    stride_dbh,
    stride_lsem,
    stride_lseh,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_SEQ: tl.constexpr,
):
    off_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    off_h = tl.program_id(2)

    cu_start = tl.load(CuSeqlens + off_b).to(tl.int32)
    cu_end = tl.load(CuSeqlens + off_b + 1).to(tl.int32)
    seqlen = cu_end - cu_start
    pair_start = tl.load(CuSeqlensSq + off_b).to(tl.int32)

    start_n = pid_n * BLOCK_N
    if start_n >= seqlen:
        return

    Q += cu_start * stride_qm + off_h * stride_qh
    K += cu_start * stride_kn + off_h * stride_kh
    V += cu_start * stride_vn + off_h * stride_vh
    dO += cu_start * stride_dom + off_h * stride_doh
    dK += cu_start * stride_dkn + off_h * stride_dkh
    dV += cu_start * stride_dvn + off_h * stride_dvh
    PackedBias += pair_start * stride_bp + off_h * stride_bh
    dPackedBias += pair_start * stride_dbp + off_h * stride_dbh
    Lse += cu_start * stride_lsem + off_h * stride_lseh
    Delta += cu_start * stride_lsem + off_h * stride_lseh

    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    kv_mask = offs_n < seqlen

    k = tl.load(
        K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=kv_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=kv_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    for start_m in range(0, seqlen, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q_mask = offs_m < seqlen
        valid = q_mask[:, None] & kv_mask[None, :]

        q = tl.load(
            Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            dO + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        lse = tl.load(Lse + offs_m * stride_lsem, mask=q_mask, other=float("-inf"))
        delta = tl.load(Delta + offs_m * stride_lsem, mask=q_mask, other=0.0)

        qk = tl.dot(q.to(k.dtype), tl.trans(k)).to(tl.float32)
        pair_idx = offs_m[:, None] * seqlen + offs_n[None, :]
        b = tl.load(
            PackedBias + pair_idx * stride_bp, mask=valid, other=0.0
        ).to(tl.float32)
        qk = qk * qk_scale + b * LN2_REC
        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        p = tl.where(
            lse[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - lse[:, None])
        )

        dv += tl.dot(tl.trans(p.to(do.dtype)), do.to(p.dtype)).to(tl.float32)

        dp = tl.dot(do.to(v.dtype), tl.trans(v)).to(tl.float32)
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)

        dk += tl.dot(tl.trans((ds * (qk_scale * LN2)).to(q.dtype)), q).to(tl.float32)

        # Each (off_b, off_h, offs_m, offs_n) tile is written by exactly one
        # program (pid_n fixes a disjoint offs_n range per batch/head, and
        # packed_bias never broadcasts) - a plain store is safe, no atomic
        # accumulation needed here (unlike the dense-bias kernel).
        tl.store(
            dPackedBias + pair_idx * stride_dbp,
            ds.to(dPackedBias.dtype.element_ty),
            mask=valid,
        )

    tl.store(
        dK + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk.to(dK.dtype.element_ty),
        mask=kv_mask[:, None],
    )
    tl.store(
        dV + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(dV.dtype.element_ty),
        mask=kv_mask[:, None],
    )


@triton.autotune(
    configs=_bwd_configs(),
    key=["BUCKET_SEQ", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
    restore_value=["dQ"],
)
@triton.jit
def _attn_bwd_dq_packed_full_bias(
    Q,
    K,
    V,
    PackedBias,
    CuSeqlens,
    CuSeqlensSq,
    Lse,
    dO,
    dQ,
    Delta,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_bp,
    stride_bh,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_dqm,
    stride_dqh,
    stride_dqd,
    stride_lsem,
    stride_lseh,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_SEQ: tl.constexpr,
):
    off_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    off_h = tl.program_id(2)

    cu_start = tl.load(CuSeqlens + off_b).to(tl.int32)
    cu_end = tl.load(CuSeqlens + off_b + 1).to(tl.int32)
    seqlen = cu_end - cu_start
    pair_start = tl.load(CuSeqlensSq + off_b).to(tl.int32)

    start_m = pid_m * BLOCK_M
    if start_m >= seqlen:
        return

    Q += cu_start * stride_qm + off_h * stride_qh
    K += cu_start * stride_kn + off_h * stride_kh
    V += cu_start * stride_vn + off_h * stride_vh
    dO += cu_start * stride_dom + off_h * stride_doh
    dQ += cu_start * stride_dqm + off_h * stride_dqh
    PackedBias += pair_start * stride_bp + off_h * stride_bh
    Lse += cu_start * stride_lsem + off_h * stride_lseh
    Delta += cu_start * stride_lsem + off_h * stride_lseh

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < seqlen

    q = tl.load(
        Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        dO + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    lse = tl.load(Lse + offs_m * stride_lsem, mask=q_mask, other=float("-inf"))
    delta = tl.load(Delta + offs_m * stride_lsem, mask=q_mask, other=0.0)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, seqlen, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < seqlen
        valid = q_mask[:, None] & kv_mask[None, :]

        k = tl.load(
            K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=kv_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q.to(k.dtype), tl.trans(k)).to(tl.float32)
        pair_idx = offs_m[:, None] * seqlen + offs_n[None, :]
        b = tl.load(
            PackedBias + pair_idx * stride_bp, mask=valid, other=0.0
        ).to(tl.float32)
        qk = qk * qk_scale + b * LN2_REC
        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        p = tl.where(
            lse[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - lse[:, None])
        )
        dp = tl.dot(do.to(v.dtype), tl.trans(v)).to(tl.float32)
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)

        dq += tl.dot((ds * (qk_scale * LN2)).to(k.dtype), k).to(tl.float32)

    tl.store(
        dQ + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq.to(dQ.dtype.element_ty),
        mask=q_mask[:, None],
    )


def _forward_packed_full_bias(
    q: PackedMHATensor,
    k: PackedMHATensor,
    v: PackedMHATensor,
    cu_seqlens: CulensTensor,
    packed_bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, CulensTensor]:
    """Launches the packed/packed-bias forward kernel.

    Returns:
        (out, lse, cu_seqlens_sq).
    """
    total_len, num_heads, head_dim = q.shape
    batch_size = cu_seqlens.numel() - 1
    BLOCK_D = _next_power_of_2(head_dim)
    if head_dim < 16 or head_dim != BLOCK_D:
        raise ValueError(f"head dim must be a power of 2, >= 16, got {head_dim}")

    qk_scale = sm_scale * LN2_REC
    out = th.empty_like(q, memory_format=th.contiguous_format)
    lse = th.empty((total_len, num_heads), dtype=th.float32, device=q.device)
    cu_seqlens_i32 = cu_seqlens.to(th.int32)
    cu_seqlens_sq = _cu_seqlens_sq(cu_seqlens)
    bucket_seq = _next_power_of_2_above_value(max_seqlen)

    def grid(args: dict) -> tuple[int, int, int]:
        return (
            batch_size,
            int(triton.cdiv(max_seqlen, args["BLOCK_M"])),
            num_heads,
        )

    _attn_fwd_packed_full_bias[grid](
        q,
        k,
        v,
        packed_bias,
        cu_seqlens_i32,
        cu_seqlens_sq,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        packed_bias.stride(0),
        packed_bias.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        qk_scale,
        BLOCK_D=BLOCK_D,
        BUCKET_SEQ=bucket_seq,
    )
    return out, lse, cu_seqlens_sq


def _backward_packed_full_bias(
    dout: th.Tensor,
    q: PackedMHATensor,
    k: PackedMHATensor,
    v: PackedMHATensor,
    out: th.Tensor,
    lse: th.Tensor,
    cu_seqlens: CulensTensor,
    cu_seqlens_sq: CulensTensor,
    packed_bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    """Launches the packed/packed-bias backward kernels.

    Returns:
        (dq, dk, dv, dpacked_bias).
    """
    _, num_heads, head_dim = q.shape
    batch_size = cu_seqlens.numel() - 1
    BLOCK_D = _next_power_of_2(head_dim)
    qk_scale = sm_scale * LN2_REC

    dq = th.empty_like(q)
    dk = th.empty_like(k)
    dv = th.empty_like(v)
    dpacked_bias = th.empty_like(packed_bias, dtype=th.float32)

    delta = (out.float() * dout.float()).sum(-1)

    cu_seqlens_i32 = cu_seqlens.to(th.int32)
    bucket_seq = _next_power_of_2_above_value(max_seqlen)

    def dkdv_grid(args: dict) -> tuple[int, int, int]:
        return (
            batch_size,
            int(triton.cdiv(max_seqlen, args["BLOCK_N"])),
            num_heads,
        )

    _attn_bwd_dkdv_packed_full_bias[dkdv_grid](
        q,
        k,
        v,
        packed_bias,
        cu_seqlens_i32,
        cu_seqlens_sq,
        lse,
        dout,
        dk,
        dv,
        dpacked_bias,
        delta,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        packed_bias.stride(0),
        packed_bias.stride(1),
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        dpacked_bias.stride(0),
        dpacked_bias.stride(1),
        lse.stride(0),
        lse.stride(1),
        qk_scale,
        BLOCK_D=BLOCK_D,
        BUCKET_SEQ=bucket_seq,
    )

    def dq_grid(args: dict) -> tuple[int, int, int]:
        return (
            batch_size,
            int(triton.cdiv(max_seqlen, args["BLOCK_M"])),
            num_heads,
        )

    _attn_bwd_dq_packed_full_bias[dq_grid](
        q,
        k,
        v,
        packed_bias,
        cu_seqlens_i32,
        cu_seqlens_sq,
        lse,
        dout,
        dq,
        delta,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        packed_bias.stride(0),
        packed_bias.stride(1),
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        lse.stride(0),
        lse.stride(1),
        qk_scale,
        BLOCK_D=BLOCK_D,
        BUCKET_SEQ=bucket_seq,
    )

    return dq, dk, dv, dpacked_bias.to(packed_bias.dtype)


@th.library.custom_op("ml_utils::packed_full_bias_attention_fwd", mutates_args=())
def _packed_full_bias_attention_fwd(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    cu_seqlens: th.Tensor,
    packed_bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
    # Force a concrete Python int: under th.compile(dynamic=True), a SymInt
    # can otherwise flow through into the Triton grid computation and cause
    # an incorrect (too-small) launch grid -> CUDA illegal memory access.
    max_seqlen = int(max_seqlen)
    return _forward_packed_full_bias(
        q, k, v, cu_seqlens, packed_bias, max_seqlen, sm_scale
    )


@_packed_full_bias_attention_fwd.register_fake
def _packed_full_bias_attention_fwd_fake(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    cu_seqlens: th.Tensor,
    packed_bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
    total_len, num_heads, _ = q.shape
    batch_size = cu_seqlens.numel() - 1
    return (
        th.empty_like(q, memory_format=th.contiguous_format),
        th.empty((total_len, num_heads), dtype=th.float32, device=q.device),
        th.empty((batch_size + 1,), dtype=th.int32, device=cu_seqlens.device),
    )


@th.library.custom_op("ml_utils::packed_full_bias_attention_bwd", mutates_args=())
def _packed_full_bias_attention_bwd_op(
    dout: th.Tensor,
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    out: th.Tensor,
    lse: th.Tensor,
    cu_seqlens: th.Tensor,
    cu_seqlens_sq: th.Tensor,
    packed_bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    max_seqlen = int(max_seqlen)
    return _backward_packed_full_bias(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        cu_seqlens_sq,
        packed_bias,
        max_seqlen,
        sm_scale,
    )


@_packed_full_bias_attention_bwd_op.register_fake
def _packed_full_bias_attention_bwd_op_fake(
    dout: th.Tensor,
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    out: th.Tensor,
    lse: th.Tensor,
    cu_seqlens: th.Tensor,
    cu_seqlens_sq: th.Tensor,
    packed_bias: th.Tensor,
    max_seqlen: int,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    return (
        th.empty_like(q),
        th.empty_like(k),
        th.empty_like(v),
        # Must match the real op's actual return dtype (packed_bias.dtype,
        # cast back down from the internal float32 accumulation - see
        # `_backward_packed_full_bias`'s `dpacked_bias.to(packed_bias.dtype)`),
        # not float32: a fake-rule dtype that disagrees with the real
        # kernel's output silently mismatches the byte-size Inductor plans
        # buffers with, causing CUDA illegal-memory-access crashes.
        th.empty_like(packed_bias),
    )


def _packed_full_bias_attention_setup_context(
    ctx: th.autograd.function.FunctionCtx,
    inputs: tuple,
    output: tuple[th.Tensor, th.Tensor, th.Tensor],
) -> None:
    """Saves tensors/scalars from the forward call for use in the backward pass."""
    q, k, v, cu_seqlens, packed_bias, max_seqlen, sm_scale = inputs
    out, lse, cu_seqlens_sq = output
    ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, cu_seqlens_sq, packed_bias)
    ctx.max_seqlen = max_seqlen
    ctx.sm_scale = sm_scale


def _packed_full_bias_attention_backward(
    ctx: th.autograd.function.FunctionCtx,
    grad_out: th.Tensor,
    grad_lse: th.Tensor,  # always zero - lse is not used downstream
    grad_cu_seqlens_sq: th.Tensor,  # always zero - cu_seqlens_sq is an int tensor
) -> tuple:
    """Autograd backward: dispatches to the registered backward custom op."""
    q, k, v, out, lse, cu_seqlens, cu_seqlens_sq, packed_bias = ctx.saved_tensors
    dq, dk, dv, dpacked_bias = _packed_full_bias_attention_bwd_op(
        grad_out.contiguous(),
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens,
        cu_seqlens_sq,
        packed_bias,
        ctx.max_seqlen,
        ctx.sm_scale,
    )
    return dq, dk, dv, None, dpacked_bias, None, None


_packed_full_bias_attention_fwd.register_autograd(
    _packed_full_bias_attention_backward,
    setup_context=_packed_full_bias_attention_setup_context,
)


def packed_full_bias_attention(
    q: PackedMHATensor,
    k: PackedMHATensor,
    v: PackedMHATensor,
    cu_seqlens: CulensTensor,
    packed_bias: PackedBiasTensor,
    max_seqlen: int | None = None,
    sm_scale: float | None = None,
) -> PackedMHATensor:
    """Fully packed self-attention: packed q/k/v and packed bias.

    Args:
        q: Query, packed self-attention layout. Shape (total_len, H, D). D must
            be a power of 2, >= 16.
        k: Key, same layout as q.
        v: Value, same layout as q.
        cu_seqlens: Cumulative sequence lengths. Shape (batch_size + 1,). Also
            the sole source of truth for the bias's block boundaries - see
            `pack_bias_matrix` / `_cu_seqlens_sq`.
        packed_bias: Additive attention bias from `pack_bias_matrix`. Shape
            (total_pairs, H), total_pairs = sum(seqlen_b ** 2). Differentiable.
        max_seqlen: Longest sequence length; computed from `cu_seqlens` if
            omitted.
        sm_scale: Pre-softmax scale factor; defaults to 1 / sqrt(D).

    Returns:
        Output tensor, packed layout, shape (total_len, H, D).
    """
    assert is_increasing_sequence(cu_seqlens)
    if max_seqlen is None:
        max_seqlen = int(th.diff(cu_seqlens).max().item())
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    out, _lse, _cu_seqlens_sq_out = _packed_full_bias_attention_fwd(
        q, k, v, cu_seqlens, packed_bias, max_seqlen, sm_scale
    )
    return out
