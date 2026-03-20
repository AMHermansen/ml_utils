"""Flash Attention 2 — Triton implementation with per-head additive bias and attention mask.

    A[b, h, i, j] = Q[b,h,i,:] · K[b,h,j,:] / sqrt(d) + B[b, h, i, j]
    A[b, h, i, j] = -inf  when mask[b, h, i, j] is False
    O[b, h, i, :] = softmax_j(A[b, h, i, :]) · V[b, h, j, :]

Mask broadcasting: accepts (..., seq_q, seq_k) where batch/head dims may be 1.

References:
    https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
"""

import math

import torch
import triton
import triton.language as tl


def _fwd_configs():
    return [
        triton.Config({"BLOCK_M": BM, "BLOCK_N": BN}, num_stages=s, num_warps=w)
        for BM in [64, 128]
        for BN in [32, 64]
        for s in [2, 3, 4]
        for w in [4, 8]
    ]


def _prune_fwd_configs(configs, named_args, **kwargs):
    """Drop configs whose shared-memory footprint would exceed the hardware limit.
    The forward kernel keeps Q resident throughout the KV loop:
        shmem = Q tile + num_stages × (K tile + V tile)
    A 20 % margin covers Triton's own synchronisation overhead.
    """
    BLOCK_D = kwargs["BLOCK_D"]
    max_shmem = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).shared_memory_per_block

    def _est(cfg):
        BM, BN, s = cfg.kwargs["BLOCK_M"], cfg.kwargs["BLOCK_N"], cfg.num_stages
        return (BM * BLOCK_D + s * 2 * BN * BLOCK_D) * 2  # ×2 for fp16

    safe = [cfg for cfg in configs if _est(cfg) * 1.2 < max_shmem]
    return safe or [min(configs, key=_est)]


@triton.autotune(
    configs=_fwd_configs(),
    key=["N_CTX_Q", "N_CTX_K", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_fwd_configs},
)
@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    B,
    Mask,
    Out,
    Lse,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_mb,
    stride_mh,
    stride_mm,
    stride_mn,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    B_SIZE,
    H,
    N_CTX_Q,
    N_CTX_K,
    qk_scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    off_b, off_h = pid_bh // H, pid_bh % H

    Q += off_b * stride_qb + off_h * stride_qh
    K += off_b * stride_kb + off_h * stride_kh
    V += off_b * stride_vb + off_h * stride_vh
    Out += off_b * stride_ob + off_h * stride_oh
    if HAS_BIAS:
        B += off_b * stride_bb + off_h * stride_bh
    if HAS_MASK:
        Mask += off_b * stride_mb + off_h * stride_mh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=offs_m[:, None] < N_CTX_Q,
        other=0.0,
    )
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, N_CTX_K, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < N_CTX_K

        k = tl.load(
            K + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=kv_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k))

        if HAS_BIAS:
            b = tl.load(
                B + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
                mask=(offs_m[:, None] < N_CTX_Q) & kv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = qk * qk_scale + b * 1.4426950408889634
        else:
            qk = qk * qk_scale

        if HAS_MASK:
            attn_mask = tl.load(
                Mask + offs_m[:, None] * stride_mm + offs_n[None, :] * stride_mn,
                mask=(offs_m[:, None] < N_CTX_Q) & kv_mask[None, :],
                other=False,
            )
            qk = tl.where(attn_mask, qk, float("-inf"))

        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        # Guard: if m_ij is still -inf (entire tile masked) use m_i so that
        # exp2(m_i − m_i) = 1 rather than exp2(-inf − -inf) = exp2(nan).
        safe_m_ij = tl.where(m_ij == float("-inf"), m_i, m_ij)
        alpha = tl.math.exp2(m_i - safe_m_ij)
        p = tl.math.exp2(qk - safe_m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        m_i = m_ij

        v = tl.load(
            V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=kv_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)

    # Epilogue: rows where every key was masked have l_i == 0; output zeros
    # and store -inf as the LSE so the backward contributes nothing.
    has_attn = l_i > 0.0
    acc = tl.where(has_attn[:, None], acc / l_i[:, None], 0.0)
    lse = tl.where(has_attn, m_i + tl.math.log2(l_i), float("-inf"))

    tl.store(Lse + pid_bh * N_CTX_Q + offs_m, lse, mask=offs_m < N_CTX_Q)
    tl.store(
        Out + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        acc.to(Out.dtype.element_ty),
        mask=offs_m[:, None] < N_CTX_Q,
    )


@triton.jit
def _attn_bwd_preprocess(
    O,
    dO,
    Delta,
    N_CTX_Q,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    O += pid_bh * N_CTX_Q * BLOCK_D
    dO += pid_bh * N_CTX_Q * BLOCK_D
    o = tl.load(
        O + offs_m[:, None] * BLOCK_D + offs_d[None, :], mask=offs_m[:, None] < N_CTX_Q
    ).to(tl.float32)
    do = tl.load(
        dO + offs_m[:, None] * BLOCK_D + offs_d[None, :], mask=offs_m[:, None] < N_CTX_Q
    ).to(tl.float32)
    tl.store(
        Delta + pid_bh * N_CTX_Q + offs_m, tl.sum(o * do, 1), mask=offs_m < N_CTX_Q
    )


@triton.jit
def _attn_bwd(
    Q,
    K,
    V,
    B,
    Mask,
    Lse,
    dO,
    dQ,
    dK,
    dV,
    dB,
    Delta,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_mb,
    stride_mh,
    stride_mm,
    stride_mn,
    stride_dqb,
    stride_dqh,
    stride_dqm,
    stride_dqd,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dkd,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    stride_dvd,
    stride_dbb,
    stride_dbh,
    stride_dbm,
    stride_dbn,
    B_SIZE,
    H,
    N_CTX_Q,
    N_CTX_K,
    qk_scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    RCP_LN2: tl.constexpr = 1.4426950408889634

    start_n = tl.program_id(0) * BLOCK_N
    pid_bh = tl.program_id(1)
    off_b, off_h = pid_bh // H, pid_bh % H

    Q += off_b * stride_qb + off_h * stride_qh
    K += off_b * stride_kb + off_h * stride_kh
    V += off_b * stride_vb + off_h * stride_vh
    dO += off_b * stride_qb + off_h * stride_qh
    dQ += off_b * stride_dqb + off_h * stride_dqh
    dK += off_b * stride_dkb + off_h * stride_dkh
    dV += off_b * stride_dvb + off_h * stride_dvh
    if HAS_BIAS:
        B += off_b * stride_bb + off_h * stride_bh
        dB += off_b * stride_dbb + off_h * stride_dbh
    if HAS_MASK:
        Mask += off_b * stride_mb + off_h * stride_mh

    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    kv_mask = offs_n < N_CTX_K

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

    for start_m in range(0, N_CTX_Q, BLOCK_M):
        start_m = tl.multiple_of(start_m, BLOCK_M)
        offs_m = start_m + tl.arange(0, BLOCK_M)
        q_mask = offs_m < N_CTX_Q

        q = tl.load(
            Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            dO + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=q_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        lse = tl.load(Lse + pid_bh * N_CTX_Q + offs_m, mask=q_mask, other=float("-inf"))
        delta = tl.load(Delta + pid_bh * N_CTX_Q + offs_m, mask=q_mask, other=0.0)

        qk = tl.dot(q, tl.trans(k))
        if HAS_BIAS:
            b = tl.load(
                B + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
                mask=q_mask[:, None] & kv_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            qk = qk * qk_scale + b * RCP_LN2
        else:
            qk = qk * qk_scale

        valid = q_mask[:, None] & kv_mask[None, :]
        if HAS_MASK:
            attn_mask = tl.load(
                Mask + offs_m[:, None] * stride_mm + offs_n[None, :] * stride_mn,
                mask=q_mask[:, None] & kv_mask[None, :],
                other=False,
            )
            valid = valid & attn_mask
            qk = tl.where(attn_mask, qk, float("-inf"))

        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        # Rows with lse == -inf were fully masked in the forward pass; their
        # softmax probability is 0 everywhere, so p, ds and all gradient
        # contributions are zero — tl.where keeps them that way.
        p = tl.where(
            lse[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - lse[:, None])
        )
        dv += tl.dot(tl.trans(p.to(do.dtype)), do.to(p.dtype)).to(tl.float32)

        dp = tl.dot(do.to(v.dtype), tl.trans(v)).to(tl.float32)
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
        ds_scaled = ds * (qk_scale / RCP_LN2)

        tl.atomic_add(
            dQ + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
            tl.dot(ds_scaled.to(k.dtype), k).to(dQ.dtype.element_ty),
            mask=q_mask[:, None],
        )
        dk += tl.dot(tl.trans(ds_scaled.to(q.dtype)), q).to(tl.float32)

        if HAS_BIAS:
            tl.atomic_add(
                dB + offs_m[:, None] * stride_dbm + offs_n[None, :] * stride_dbn,
                ds.to(dB.dtype.element_ty),
                mask=q_mask[:, None] & kv_mask[None, :],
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


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _prepare_mask(
    mask: torch.Tensor, batch: int, heads: int, seq_q: int, seq_k: int
) -> torch.Tensor:
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be bool, got {mask.dtype}")
    while mask.dim() < 4:
        mask = mask.unsqueeze(0)
    mb, mh, msq, msk = mask.shape
    if msq != seq_q or msk != seq_k:
        raise ValueError(
            f"mask spatial dims ({msq}, {msk}) don't match seq_q={seq_q}, seq_k={seq_k}"
        )
    if mb not in (1, batch) or mh not in (1, heads):
        raise ValueError(
            f"mask shape {mask.shape} incompatible with batch={batch}, heads={heads}"
        )
    return mask.expand(batch, heads, seq_q, seq_k)


def _pad_head_dim(x: torch.Tensor, target: int) -> torch.Tensor:
    if x.shape[-1] == target:
        return x
    pad = [0] * (2 * x.dim())
    pad[1] = target - x.shape[-1]
    return torch.nn.functional.pad(x, list(reversed(pad)))


def flash_attn_forward(q, k, v, bias=None, mask=None, sm_scale=None):
    b, h, sq, d = q.shape
    sk = k.shape[2]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d)

    qk_scale = sm_scale * 1.4426950408889634
    BLOCK_D = _next_power_of_2(d)
    q, k, v = (
        _pad_head_dim(q, BLOCK_D),
        _pad_head_dim(k, BLOCK_D),
        _pad_head_dim(v, BLOCK_D),
    )
    out = torch.empty_like(q)
    lse = torch.empty((b * h, sq), dtype=torch.float32, device=q.device)

    if mask is not None:
        mask = _prepare_mask(mask, b, h, sq, sk)
        sm, smh, smm, smn = mask.stride()
    else:
        sm = smh = smm = smn = 0

    sb, sbh, sbm, sbn = bias.stride() if bias is not None else (0, 0, 0, 0)

    grid = (triton.cdiv(sq, 64), b * h)
    _attn_fwd[grid](
        q,
        k,
        v,
        bias if bias is not None else q,
        mask if mask is not None else q,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        sb,
        sbh,
        sbm,
        sbn,
        sm,
        smh,
        smm,
        smn,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        b,
        h,
        sq,
        sk,
        qk_scale,
        HAS_BIAS=bias is not None,
        HAS_MASK=mask is not None,
        BLOCK_D=BLOCK_D,
    )
    return out[..., :d], lse


def flash_attn_backward(dout, q, k, v, out, lse, bias=None, mask=None, sm_scale=None):
    b, h, sq, d = q.shape
    sk = k.shape[2]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d)

    qk_scale = sm_scale * 1.4426950408889634
    BLOCK_D = _next_power_of_2(d)
    q, k, v = (
        _pad_head_dim(q, BLOCK_D),
        _pad_head_dim(k, BLOCK_D),
        _pad_head_dim(v, BLOCK_D),
    )
    out = _pad_head_dim(out, BLOCK_D)
    dout = _pad_head_dim(dout, BLOCK_D)

    dq = torch.zeros_like(q, dtype=torch.float32)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    dbias = torch.zeros_like(bias, dtype=torch.float32) if bias is not None else None

    BLOCK_M, BLOCK_N = 64, 32
    delta = torch.empty_like(lse)
    pre_grid = (triton.cdiv(sq, BLOCK_M), b * h)
    _attn_bwd_preprocess[pre_grid](
        out.reshape(b * h, sq, BLOCK_D).contiguous(),
        dout.reshape(b * h, sq, BLOCK_D).contiguous(),
        delta,
        sq,
        BLOCK_M=BLOCK_M,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )

    if mask is not None:
        mask = _prepare_mask(mask, b, h, sq, sk)
        sm, smh, smm, smn = mask.stride()
    else:
        sm = smh = smm = smn = 0

    sb, sbh, sbm, sbn = bias.stride() if bias is not None else (0, 0, 0, 0)
    sdb, sdbh, sdbm, sdbn = dbias.stride() if dbias is not None else (0, 0, 0, 0)

    bwd_grid = (triton.cdiv(sk, BLOCK_N), b * h)
    _attn_bwd[bwd_grid](
        q,
        k,
        v,
        bias if bias is not None else q,
        mask if mask is not None else q,
        lse,
        dout,
        dq,
        dk,
        dv,
        dbias if dbias is not None else dq,
        delta,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        sb,
        sbh,
        sbm,
        sbn,
        sm,
        smh,
        smm,
        smn,
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dq.stride(3),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dk.stride(3),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        dv.stride(3),
        sdb,
        sdbh,
        sdbm,
        sdbn,
        b,
        h,
        sq,
        sk,
        qk_scale,
        HAS_BIAS=bias is not None,
        HAS_MASK=mask is not None,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        num_warps=4,
        num_stages=2,
    )

    dq = dq[..., :d].to(q.dtype)
    dk = dk[..., :d]
    dv = dv[..., :d]
    if dbias is not None:
        dbias = dbias.to(bias.dtype)
    return dq, dk, dv, dbias


class FlashAttentionFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, mask, sm_scale):
        out, lse = flash_attn_forward(q, k, v, bias=bias, mask=mask, sm_scale=sm_scale)
        ctx.save_for_backward(q, k, v, bias, out, lse)
        ctx.mask, ctx.sm_scale = mask, sm_scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, bias, out, lse = ctx.saved_tensors
        dq, dk, dv, dbias = flash_attn_backward(
            dout.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            bias=bias,
            mask=ctx.mask,
            sm_scale=ctx.sm_scale,
        )
        return dq, dk, dv, dbias, None, None


def bias_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Efficient implementation of flash attention with masking / bias flexibility.

    Args:
        q: Query tensor of shape (B, H, Sq, C). C must be a power of 2, greater than 16.
        k: Key tensor of shape (B, H, Sk, C). C must be a power of 2, greater than 16.
        v: Value tensor of shape (B, H, Sk, C). C must be a power of 2, greater than 16.
        bias: Attention bias term of shape (B, H, Sq, Sk).
        mask: bool tensor broadcastable to (batch, heads, seq_q, seq_k).
                 True = attend, False = masked out. Accepted shapes:
                 (b,h,sq,sk), (b,1,sq,sk), (1,h,sq,sk), (1,1,sq,sk), (sq,sk).
        sm_scale: Score matrix scale (qk * sm_scale)

    Returns:
        Output tensor of shape (B, H, Sq, C).

    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return FlashAttentionFunc.apply(q, k, v, bias, mask, sm_scale)
