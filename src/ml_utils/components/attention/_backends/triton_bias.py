"""Flash Attention 2: Triton implementation with per-head additive bias and mask.

Formula
    A[b, h, i, j] = Q[b,i,h,:] * K[b,j,h,:] / sqrt(d) + Bias[b, h, i, j]
    O[b, i, h, :] = softmax_j(A[b, h, i, j], where Mask[b, h, i, j]) · V[b, j, h, :]

Mask and bias are applied independently inside the Triton kernels — no pre-fusion
into the bias is performed.  Masked positions (Mask == False) receive −inf so
their softmax weight is exactly 0.  No gradient flows through masked positions.

The op is registered with torch.library under "flash_attn_bias::attention_fwd" so
that torch.compile can trace shapes and dispatch correctly.  The public entry point
is `bias_flash_attention`.

References:
    https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
"""

import math

import torch as th
import triton
import triton.language as tl

LN2_REC = tl.constexpr(1.4426950408889634)
LN2 = tl.constexpr(0.6931471805599453)


# ── Autotune helpers ────────────────────────────────────────────────────────


def _fwd_configs():
    return [
        triton.Config({"BLOCK_M": BM, "BLOCK_N": BN}, num_stages=s, num_warps=w)
        for BM in [16, 32, 64, 128]
        for BN in [16, 32, 64]
        for s in [2, 3, 4]
        for w in [4, 8]
    ]


def _bwd_configs():
    return [
        triton.Config({"BLOCK_M": BM, "BLOCK_N": BN}, num_stages=s, num_warps=w)
        for BM in [16, 32, 64, 128]
        for BN in [16, 32, 64]
        for s in [2, 3, 4]
        for w in [4, 8]
    ]


def _prune_configs(configs, named_args, **kwargs):
    """Drop configs whose shared-memory footprint exceeds the hardware limit.

    The forward kernel keeps the Q tile resident across the KV loop:
        shmem ≈ BM·D·2 + num_stages·2·BN·D·2   (fp16, ×2 bytes)
    """
    BLOCK_D = kwargs["BLOCK_D"]
    max_shmem = th.cuda.get_device_properties(
        th.cuda.current_device()
    ).shared_memory_per_block

    def _est(cfg):
        BM, BN, s = cfg.kwargs["BLOCK_M"], cfg.kwargs["BLOCK_N"], cfg.num_stages
        return (BM * BLOCK_D + s * 2 * BN * BLOCK_D) * 2

    safe = [cfg for cfg in configs if _est(cfg) * 1.5 < max_shmem]
    return safe or [min(configs, key=_est)]


# ── Triton Kernels ──────────────────────────────────────────────────────────


@triton.autotune(
    configs=_fwd_configs(),
    key=["BUCKET_Q", "BUCKET_K", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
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
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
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
    stride_om,
    stride_oh,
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
    BUCKET_Q: tl.constexpr,
    BUCKET_K: tl.constexpr,
):
    full_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(N_CTX_Q, BLOCK_M)
    pid_m = full_pid % num_pid_m
    pid_bh = full_pid // num_pid_m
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
            qk = qk * qk_scale + b * LN2_REC
        else:
            qk = qk * qk_scale

        # Sequence-length padding: positions past N_CTX_K attend to nothing.
        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        # Caller-supplied boolean mask (True = attend, False = ignore).
        # Loaded as uint8; zero means masked, any nonzero means attend.
        # `other=1` keeps out-of-bounds positions at "attend" so the
        # padding mask above remains the sole -inf source there.
        if HAS_MASK:
            mask_val = tl.load(
                Mask + offs_m[:, None] * stride_mm + offs_n[None, :] * stride_mn,
                mask=(offs_m[:, None] < N_CTX_Q) & kv_mask[None, :],
                other=1,
            )
            qk = tl.where(mask_val != 0, qk, float("-inf"))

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
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    H,
    N_CTX_Q,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    full_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(N_CTX_Q, BLOCK_M)
    pid_m = full_pid % num_pid_m
    pid_bh = full_pid // num_pid_m
    off_b, off_h = pid_bh // H, pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    O += off_b * stride_ob + off_h * stride_oh
    dO += off_b * stride_dob + off_h * stride_doh

    o = tl.load(
        O + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        mask=offs_m[:, None] < N_CTX_Q,
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        dO + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=offs_m[:, None] < N_CTX_Q,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        Delta + pid_bh * N_CTX_Q + offs_m,
        tl.sum(o * do, 1),
        mask=offs_m < N_CTX_Q,
    )


@triton.autotune(
    configs=_bwd_configs(),
    key=["BUCKET_Q", "BUCKET_K", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
    reset_to_zero=["dB"],
    restore_value=["dK", "dV"],
)
@triton.jit
def _attn_bwd_dkdv(
    Q,
    K,
    V,
    B,
    Mask,
    Lse,
    dO,
    dK,
    dV,
    dB,
    Delta,
    stride_qb,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_mb,
    stride_mh,
    stride_mm,
    stride_mn,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_dkb,
    stride_dkn,
    stride_dkh,
    stride_dkd,
    stride_dvb,
    stride_dvn,
    stride_dvh,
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
    BIAS_REQUIRES_ATOMIC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_Q: tl.constexpr,
    BUCKET_K: tl.constexpr,
):
    full_pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N_CTX_K, BLOCK_N)
    pid_n = full_pid % num_pid_n
    pid_bh = full_pid // num_pid_n

    start_n = pid_n * BLOCK_N
    off_b = pid_bh // H
    off_h = pid_bh % H

    Q += off_b * stride_qb + off_h * stride_qh
    K += off_b * stride_kb + off_h * stride_kh
    V += off_b * stride_vb + off_h * stride_vh
    dO += off_b * stride_dob + off_h * stride_doh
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
        lse = tl.load(Lse + pid_bh * N_CTX_Q + offs_m, mask=q_mask, other=float("-inf"))
        delta = tl.load(Delta + pid_bh * N_CTX_Q + offs_m, mask=q_mask, other=0.0)

        qk = tl.dot(q.to(k.dtype), tl.trans(k)).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(
                B + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            qk = qk * qk_scale + b * LN2_REC
        else:
            qk = qk * qk_scale

        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        # Re-apply attention mask to correctly reconstruct softmax weights.
        if HAS_MASK:
            mask_val = tl.load(
                Mask + offs_m[:, None] * stride_mm + offs_n[None, :] * stride_mn,
                mask=valid,
                other=1,
            )
            qk = tl.where(mask_val != 0, qk, float("-inf"))

        p = tl.where(
            lse[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - lse[:, None])
        )

        dv += tl.dot(tl.trans(p.to(do.dtype)), do.to(p.dtype)).to(tl.float32)

        dp = tl.dot(do.to(v.dtype), tl.trans(v)).to(tl.float32)
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)

        dk += tl.dot(tl.trans((ds * (qk_scale * LN2)).to(q.dtype)), q).to(tl.float32)

        if HAS_BIAS:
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
    key=["BUCKET_Q", "BUCKET_K", "BLOCK_D"],
    prune_configs_by={"early_config_prune": _prune_configs},
    restore_value=["dQ"],
)
@triton.jit
def _attn_bwd_dq(
    Q,
    K,
    V,
    B,
    Mask,
    Lse,
    dO,
    dQ,
    Delta,
    stride_qb,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    stride_mb,
    stride_mh,
    stride_mm,
    stride_mn,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_dqb,
    stride_dqm,
    stride_dqh,
    stride_dqd,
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
    BUCKET_Q: tl.constexpr,
    BUCKET_K: tl.constexpr,
):
    full_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(N_CTX_Q, BLOCK_M)
    pid_m = full_pid % num_pid_m
    pid_bh = full_pid // num_pid_m

    start_m = pid_m * BLOCK_M
    off_b = pid_bh // H
    off_h = pid_bh % H

    Q += off_b * stride_qb + off_h * stride_qh
    K += off_b * stride_kb + off_h * stride_kh
    V += off_b * stride_vb + off_h * stride_vh
    dO += off_b * stride_dob + off_h * stride_doh
    dQ += off_b * stride_dqb + off_h * stride_dqh
    if HAS_BIAS:
        B += off_b * stride_bb + off_h * stride_bh
    if HAS_MASK:
        Mask += off_b * stride_mb + off_h * stride_mh

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_m < N_CTX_Q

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
    lse = tl.load(Lse + pid_bh * N_CTX_Q + offs_m, mask=q_mask, other=float("-inf"))
    delta = tl.load(Delta + pid_bh * N_CTX_Q + offs_m, mask=q_mask, other=0.0)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, N_CTX_K, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n < N_CTX_K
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
        if HAS_BIAS:
            b = tl.load(
                B + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            qk = qk * qk_scale + b * LN2_REC
        else:
            qk = qk * qk_scale

        qk = tl.where(kv_mask[None, :], qk, float("-inf"))

        # Re-apply attention mask to correctly reconstruct softmax weights.
        if HAS_MASK:
            mask_val = tl.load(
                Mask + offs_m[:, None] * stride_mm + offs_n[None, :] * stride_mn,
                mask=valid,
                other=1,
            )
            qk = tl.where(mask_val != 0, qk, float("-inf"))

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


# Helpers
def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _next_power_of_2_above_value(x: int, value: int = 16) -> int:
    return max(_next_power_of_2(x), value)


def _to_4d_mask(mask: th.Tensor, batch: int, heads: int) -> th.Tensor:
    """Normalize a boolean mask to shape (B_or_1, H_or_1, Sq, Sk).

    Accepts 2-D (Sq, Sk), 3-D (B, Sq, Sk), or 4-D (B, H, Sq, Sk) inputs and
    validates batch / head broadcast dimensions.
    """
    if mask.dtype != th.bool:
        raise TypeError(f"mask must be bool, got {mask.dtype}")
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError(f"mask must be 2-D, 3-D, or 4-D, got {mask.dim()}-D")
    mb, mh = mask.shape[0], mask.shape[1]
    if mb not in (1, batch) or mh not in (1, heads):
        raise ValueError(
            f"mask shape {mask.shape} is incompatible with batch={batch}, heads={heads}"
        )
    return mask


def _get_bias_strides(bias: th.Tensor | None) -> tuple[int, int, int, int]:
    """Return strides for the bias tensor, zeroing broadcast dimensions."""
    if bias is None:
        return (0, 0, 0, 0)
    strides = list(bias.stride())
    for i, s in enumerate(bias.shape):
        if s == 1:
            strides[i] = 0
    return tuple(strides)  # type: ignore[return-value]


def _get_mask_strides(mask: th.Tensor | None) -> tuple[int, int, int, int]:
    """Return strides for the mask tensor, zeroing broadcast dimensions."""
    if mask is None:
        return (0, 0, 0, 0)
    strides = list(mask.stride())
    for i, s in enumerate(mask.shape):
        if s == 1:
            strides[i] = 0
    return tuple(strides)  # type: ignore[return-value]


def _flash_attn_forward(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    bias: th.Tensor | None,
    mask: th.Tensor | None,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor]:
    """Run the Triton forward kernel, returning (output, log-sum-exp)."""
    b, sq, h, d = q.shape
    sk = k.shape[1]
    if d < 16:
        raise ValueError("head dim must be ≥ 16")
    BLOCK_D = _next_power_of_2(d)
    if d != BLOCK_D:
        raise ValueError(f"head dim must be a power of 2, got {d}")

    # Prepare mask to 4-D with correct broadcast strides.
    if mask is not None:
        mask = _to_4d_mask(mask, b, h)
        # Triton loads uint8; ensure contiguous bool storage.
        mask = mask.contiguous()

    qk_scale = sm_scale * LN2_REC

    out = th.empty_like(q, memory_format=th.contiguous_format)
    lse = th.empty(
        (b * h, sq),
        dtype=th.float32,
        device=q.device,
        memory_format=th.contiguous_format,
    )

    sbb, sbh, sbm, sbn = _get_bias_strides(bias)
    smb, smh, smm, smn = _get_mask_strides(mask)

    bucket_q = _next_power_of_2_above_value(sq)
    bucket_k = _next_power_of_2_above_value(sk)

    # Pass a dummy pointer when a tensor is absent; the constexpr HAS_* flag
    # prevents the kernel from ever dereferencing it.
    _bias_ptr = bias if bias is not None else q
    _mask_ptr = mask if mask is not None else q

    grid = lambda args: (triton.cdiv(sq, args["BLOCK_M"]) * b * h,)
    _attn_fwd[grid](
        q,
        k,
        v,
        _bias_ptr,
        _mask_ptr,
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
        sbb,
        sbh,
        sbm,
        sbn,
        smb,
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
        BUCKET_Q=bucket_q,
        BUCKET_K=bucket_k,
    )
    return out, lse


def _flash_attn_backward(
    dout: th.Tensor,
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    out: th.Tensor,
    lse: th.Tensor,
    bias: th.Tensor | None,
    mask: th.Tensor | None,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor | None]:
    """Run the Triton backward kernels, returning (dq, dk, dv, dbias)."""
    b, sq, h, d = q.shape
    sk = k.shape[1]
    BLOCK_D = _next_power_of_2(d)
    if d != BLOCK_D:
        raise ValueError(f"head dim must be a power of 2, got {d}")

    # Mask is already 4-D from the forward path; just ensure contiguous.
    if mask is not None:
        mask = _to_4d_mask(mask, b, h)
    if not mask.is_contiguous():
        mask = mask.contiguous()

    qk_scale = sm_scale * LN2_REC

    dq = th.empty_like(q)
    dk = th.empty_like(k)
    dv = th.empty_like(v)
    dbias = th.zeros_like(bias, dtype=th.float32) if bias is not None else None

    bias_requires_atomic = False
    if bias is not None:
        if (
            (b > 1 and bias.shape[0] == 1)
            or (h > 1 and bias.shape[1] == 1)
            or (sq > 1 and bias.shape[2] == 1)
            or (sk > 1 and bias.shape[3] == 1)
        ):
            bias_requires_atomic = True

    sbb, sbh, sbm, sbn = _get_bias_strides(bias)
    sdbb, sdbh, sdbm, sdbn = _get_bias_strides(dbias)
    smb, smh, smm, smn = _get_mask_strides(mask)

    _bias_ptr = bias if bias is not None else q
    _dbias_ptr = (
        dbias if dbias is not None else th.empty(1, dtype=th.float32, device=dq.device)
    )
    _mask_ptr = mask if mask is not None else q

    bucket_q = _next_power_of_2_above_value(sq)
    bucket_k = _next_power_of_2_above_value(sk)

    BM_PRE = 64
    delta = th.empty_like(lse)
    pre_grid = (triton.cdiv(sq, BM_PRE) * b * h,)
    _attn_bwd_preprocess[pre_grid](
        out,
        dout,
        delta,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        h,
        sq,
        BLOCK_M=BM_PRE,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )

    dkdv_grid = lambda args: (triton.cdiv(sk, args["BLOCK_N"]) * b * h,)
    _attn_bwd_dkdv[dkdv_grid](
        q,
        k,
        v,
        _bias_ptr,
        _mask_ptr,
        lse,
        dout,
        dk,
        dv,
        _dbias_ptr,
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
        sbb,
        sbh,
        sbm,
        sbn,
        smb,
        smh,
        smm,
        smn,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dk.stride(3),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        dv.stride(3),
        sdbb,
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
        BIAS_REQUIRES_ATOMIC=bias_requires_atomic,
        BLOCK_D=BLOCK_D,
        BUCKET_Q=bucket_q,
        BUCKET_K=bucket_k,
    )

    dq_grid = lambda args: (triton.cdiv(sq, args["BLOCK_M"]) * b * h,)
    _attn_bwd_dq[dq_grid](
        q,
        k,
        v,
        _bias_ptr,
        _mask_ptr,
        lse,
        dout,
        dq,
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
        sbb,
        sbh,
        sbm,
        sbn,
        smb,
        smh,
        smm,
        smn,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dq.stride(3),
        b,
        h,
        sq,
        sk,
        qk_scale,
        HAS_BIAS=bias is not None,
        HAS_MASK=mask is not None,
        BLOCK_D=BLOCK_D,
        BUCKET_Q=bucket_q,
        BUCKET_K=bucket_k,
    )

    dq = dq[..., :d]
    dk = dk[..., :d]
    dv = dv[..., :d]
    if dbias is not None:
        dbias = dbias.to(bias.dtype)
    return dq, dk, dv, dbias


# Torch library registration
@th.library.custom_op("ml_utils::bias_attention_fwd", mutates_args=())
def _attention_fwd(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    bias: th.Tensor | None,
    mask: th.Tensor | None,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor]:
    """Triton flash-attention forward (out, lse).  Registered as a custom op."""
    return _flash_attn_forward(q, k, v, bias=bias, mask=mask, sm_scale=sm_scale)


@_attention_fwd.register_fake
def _attention_fwd_fake(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    bias: th.Tensor | None,
    mask: th.Tensor | None,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor]:
    """Shape/dtype inference for torch.compile tracing."""
    b, sq, h, _ = q.shape
    return (
        th.empty_like(q, memory_format=th.contiguous_format),
        th.empty((b * h, sq), dtype=th.float32, device=q.device),
    )


@th.library.custom_op("ml_utils::bias_attention_bwd", mutates_args=())
def _attention_forward_bwd(
    dout: th.Tensor,
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    out: th.Tensor,
    lse: th.Tensor,
    bias: th.Tensor | None,
    mask: th.Tensor | None,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    """Triton flash-attention backward. Registered as a custom op."""
    return _flash_attn_backward(
        dout, q, k, v, out, lse, bias=bias, mask=mask, sm_scale=sm_scale
    )


@_attention_forward_bwd.register_fake
def _attention_forward_bwd_fake(
    dout: th.Tensor,
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    out: th.Tensor,
    lse: th.Tensor,
    bias: th.Tensor | None,
    mask: th.Tensor | None,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    """Fake tracking for the backward pass during torch.compile."""
    dq = th.empty_like(q)
    dk = th.empty_like(k)
    dv = th.empty_like(v)
    if bias is not None:
        dbias = th.empty_like(bias)
    else:
        dbias = th.empty(0, dtype=q.dtype, device=q.device)
    return dq, dk, dv, dbias


def _attention_fwd_setup_context(
    ctx: th.autograd.function.FunctionCtx,
    inputs: tuple,
    output: tuple[th.Tensor, th.Tensor],
) -> None:
    """Save tensors required for the backward pass."""
    q, k, v, bias, mask, sm_scale = inputs
    out, lse = output

    # save_for_backward cannot hold None; pack optional tensors at the tail.
    tensors_to_save: list = [q, k, v, out, lse]
    if bias is not None:
        tensors_to_save.append(bias)
    if mask is not None:
        # mask is already 4-D and contiguous after flash_attn_forward.
        tensors_to_save.append(mask)

    ctx.save_for_backward(*tensors_to_save)
    ctx.sm_scale = sm_scale
    ctx.had_bias = bias is not None
    ctx.had_mask = mask is not None
    ctx.bias_shape = bias.shape if bias is not None else None


def _attention_bwd(
    ctx: th.autograd.function.FunctionCtx,
    grad_out: th.Tensor,
    grad_lse: th.Tensor,  # always zero — lse is not used downstream
) -> tuple:
    """Compute gradients w.r.t. q, k, v, bias (mask and sm_scale have none)."""
    saved = ctx.saved_tensors
    q, k, v, out, lse = saved[:5]
    idx = 5
    bias = saved[idx] if ctx.had_bias else None
    if ctx.had_bias:
        idx += 1
    mask = saved[idx] if ctx.had_mask else None

    dq, dk, dv, dbias = _attention_forward_bwd(
        grad_out.contiguous(),
        q,
        k,
        v,
        out,
        lse,
        bias,
        mask,
        ctx.sm_scale,
    )

    # Reduce broadcasted bias dimensions back to the original bias shape.
    if ctx.had_bias and dbias is not None:
        for dim, (gs, ts) in enumerate(zip(dbias.shape, ctx.bias_shape)):
            if ts == 1 and gs > 1:
                dbias = dbias.sum(dim=dim, keepdim=True)

    return (
        dq,
        dk,
        dv,
        dbias if ctx.had_bias else None,
        None,  # mask — no gradient
        None,  # sm_scale — no gradient
    )


_attention_fwd.register_autograd(
    _attention_bwd,
    setup_context=_attention_fwd_setup_context,
)


# Public interface functions
def bias_flash_attention(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    bias: th.Tensor | None = None,
    mask: th.Tensor | None = None,
    sm_scale: float | None = None,
) -> th.Tensor:
    """Flash attention with an optional per-head additive bias and/or mask.

    Args:
        q:        Query  (B, N,  H, D).  D must be a power of 2, ≥ 16.
        k:        Key    (B, Nk, H, D).
        v:        Value  (B, Nk, H, D).
        bias:     Additive attention bias broadcastable to (B, H, N, Nk).
                  Differentiable; receives gradients during backward.
        mask:     Boolean mask broadcastable to (B, H, N, Nk).
                  True  = attend, False = ignore (−inf logit, zero weight).
                  Accepted shapes: (Sq, Sk), (B, Sq, Sk), (B, H, Sq, Sk).
                  Applied directly inside the Triton kernel — no pre-fusion
                  into the bias is performed.  No gradient flows through mask.
        sm_scale: Pre-softmax scale factor; defaults to 1 / sqrt(D).

    Returns:
        Output tensor of shape (B, N, H, D).
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    out, _lse = _attention_fwd(q, k, v, bias, mask, sm_scale)
    return out


def math_bias_attention(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    bias: th.Tensor | None = None,
    mask: th.Tensor | None = None,
    sm_scale: float | None = None,
) -> th.Tensor:
    """Reference (non-Triton) implementation mathematically equivalent to
    bias_flash_attention.  Useful for unit-testing and numerical comparison.

    Args:
        q:        Query  (B, N,  H, D).
        k:        Key    (B, Nk, H, D).
        v:        Value  (B, Nk, H, D).
        bias:     Additive attention bias broadcastable to (B, H, N, Nk).
        mask:     Boolean mask broadcastable to (B, H, N, Nk).
                  True = attend, False = ignore.
        sm_scale: Pre-softmax scale; defaults to 1 / sqrt(D).

    Returns:
        Output tensor of shape (B, N, H, D).
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    # scores: (B, H, N, Nk)
    scores = th.einsum("bihd,bjhd->bhij", q.float(), k.float()) * sm_scale

    if bias is not None:
        scores = scores + bias.float()

    if mask is not None:
        scores = scores.masked_fill(~mask.bool(), float("-inf"))

    # Rows that are fully masked produce nan from softmax; map them to 0.
    attn = th.softmax(scores, dim=-1).nan_to_num(0.0)
    return th.einsum("bhij,bjhd->bihd", attn, v.float()).to(q.dtype)


@_attention_fwd.register_kernel("cpu")
def _(
    q: th.Tensor,
    k: th.Tensor,
    v: th.Tensor,
    bias: th.Tensor | None,
    mask: th.Tensor | None,
    sm_scale: float,
) -> tuple[th.Tensor, th.Tensor]:
    return math_bias_attention(q, k, v, bias, mask, sm_scale)
