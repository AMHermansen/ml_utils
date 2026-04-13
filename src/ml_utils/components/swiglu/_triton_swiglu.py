import jaxtyping as jt
import torch as th
import triton
import triton.language as tl


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()

# Configs
def _swiglu_configs():
    return [
        triton.Config({"BLOCK_M": BM, "BLOCK_D": BD}, num_stages=s, num_warps=w)
        for BM in [16, 32, 64, 128]
        for BD in [16, 32, 64]
        for s in [2, 3, 4]
        for w in [4, 8]
    ]


# Triton Kernels
@triton.autotune(configs=_swiglu_configs(), key=["BUCKET_M", "D"])
@triton.jit
def _swiglu_fwd_kernel(
    x_ptr,
    out_ptr,
    stride_xm,
    stride_xd,
    stride_om,
    stride_od,
    M,
    D,
    inner_factor: tl.constexpr,  # Should be fixed by SwiGLU module
    inv_outer_factor: tl.constexpr,  # Should be fixed by SwiGLU module
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_M: tl.constexpr,
):
    pid_m, pid_d = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_m[:, None] < M) & (offs_d[None, :] < D)

    # x1 is 'x', x2 is 'gate'
    x1_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_d[None, :] * stride_xd
    x2_ptrs = x_ptr + offs_m[:, None] * stride_xm + (D + offs_d[None, :]) * stride_xd
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0).to(tl.float32)

    # O = x * silu(inner_factor * gate) * (1 / outer_factor)
    z = x2 * inner_factor
    sig = tl.sigmoid(z)
    silu_val = z * sig
    out = x1 * silu_val * inv_outer_factor

    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.autotune(configs=_swiglu_configs(), key=["BUCKET_M", "D"])
@triton.jit
def _swiglu_bwd_kernel(
    x_ptr,
    dout_ptr,
    dx_ptr,
    stride_xm,
    stride_xd,
    stride_doutm,
    stride_doutd,
    M,
    D,
    inner_factor: tl.constexpr,  # Should be fixed by SwiGLU module
    inv_outer_factor: tl.constexpr,  # Should be fixed by SwiGLU module
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUCKET_M: tl.constexpr,
):
    pid_m, pid_d = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_m[:, None] < M) & (offs_d[None, :] < D)

    x1_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_d[None, :] * stride_xd
    x2_ptrs = x_ptr + offs_m[:, None] * stride_xm + (D + offs_d[None, :]) * stride_xd
    dout_ptrs = (
        dout_ptr + offs_m[:, None] * stride_doutm + offs_d[None, :] * stride_doutd
    )

    dx1_ptrs = dx_ptr + offs_m[:, None] * stride_xm + offs_d[None, :] * stride_xd
    dx2_ptrs = dx_ptr + offs_m[:, None] * stride_xm + (D + offs_d[None, :]) * stride_xd

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptrs, mask=mask, other=0.0).to(tl.float32)

    # Recompute forward pass intermediates
    z = x2 * inner_factor
    sig = tl.sigmoid(z)
    silu_val = z * sig

    # Gradient w.r.t 'x' (first chunk)
    dx1 = dout * silu_val * inv_outer_factor

    # Gradient w.r.t 'gate' (second chunk)
    dsilu_dz = sig * (1.0 + z * (1.0 - sig))
    dx2 = dout * (x1 * inner_factor * inv_outer_factor) * dsilu_dz

    tl.store(dx1_ptrs, dx1.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dx2_ptrs, dx2.to(dx_ptr.dtype.element_ty), mask=mask)


# Pytorch Function
class FusedSwiGLUFunction(th.autograd.Function):
    @staticmethod
    def forward(ctx, x, inner_factor: float, outer_factor: float):
        x = x.contiguous()
        original_shape = x.shape
        if original_shape[-1] % 2 == 1:
            raise ValueError(
                f"Dimension must be even for SwiGLU activation, but received {original_shape[-1]}"
            )
        D = original_shape[-1] // 2
        M = x.numel() // original_shape[-1]

        x_2d = x.view(M, 2 * D)
        out_2d = th.empty((M, D), device=x.device, dtype=x.dtype)

        # Precompute the inverse of outer_factor so the GPU does multiplication instead of division
        inv_outer_factor = 1.0 / outer_factor

        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            triton.cdiv(D, meta["BLOCK_D"]),
        )

        _swiglu_fwd_kernel[grid](
            x_2d,
            out_2d,
            x_2d.stride(0),
            x_2d.stride(1),
            out_2d.stride(0),
            out_2d.stride(1),
            M,
            D,
            inner_factor,
            inv_outer_factor,
            BUCKET_M=_next_power_of_2(M),
        )

        ctx.save_for_backward(x)
        ctx.inner_factor = inner_factor
        ctx.inv_outer_factor = inv_outer_factor
        ctx.original_shape = original_shape
        return out_2d.view(*original_shape[:-1], D)

    @staticmethod
    @th.autograd.function.once_differentiable
    def backward(ctx, dout):
        (x,) = ctx.saved_tensors
        dout = dout.contiguous()
        original_shape = ctx.original_shape
        D = original_shape[-1] // 2
        M = x.numel() // original_shape[-1]

        x_2d = x.view(M, 2 * D)
        dout_2d = dout.view(M, D)
        dx_2d = th.empty_like(x_2d)

        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            triton.cdiv(D, meta["BLOCK_D"]),
        )

        _swiglu_bwd_kernel[grid](
            x_2d,
            dout_2d,
            dx_2d,
            x_2d.stride(0),
            x_2d.stride(1),
            dout_2d.stride(0),
            dout_2d.stride(1),
            M,
            D,
            ctx.inner_factor,
            ctx.inv_outer_factor,
            BUCKET_M=_next_power_of_2(M),
        )

        return dx_2d.view(original_shape), None, None


# Pytorch API
def triton_swiglu(
    tensor: jt.Float[th.Tensor, "... in_features"],
    inner_factor: float = 1.0,
    outer_factor: float = 1.0,
) -> jt.Float[th.Tensor, "... in_features // 2"]:
    """SwiGLU activation function.

    Applies the SwiGLU activation function to the input tensor.
    The input tensor is split into two halves along the last dimension.

    If the scaling factors are equal it corresponds to changing the multiplicative
    factor inside sigmoid alone of silu. If they are different it corresponds to a more
    general form of SwiGLU.

    Args:
        tensor: Input tensor of shape (..., in_features)
        inner_factor: Scaling factor applied inside silu. Defaults to 1.0.
        outer_factor: Scaling factor applied outside silu. Defaults to 1.0.

    Returns:
        Output tensor of shape (..., in_features // 2)
    """
    return FusedSwiGLUFunction.apply(tensor, inner_factor, outer_factor)
