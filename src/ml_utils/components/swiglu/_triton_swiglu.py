import jaxtyping as jt
import torch as th
import torch.library
import triton
import triton.language as tl
from torch.nn.functional import silu


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _swiglu_configs():
    return [
        triton.Config({"BLOCK_M": BM, "BLOCK_D": BD}, num_stages=s, num_warps=w)
        for BM in [16, 32, 64, 128]
        for BD in [16, 32, 64]
        for s in [2, 3, 4]
        for w in [4, 8]
    ]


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
    inner_factor: tl.constexpr,
    inv_outer_factor: tl.constexpr,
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
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od

    x1 = tl.load(x1_ptrs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2_ptrs, mask=mask, other=0.0).to(tl.float32)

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
    inner_factor: tl.constexpr,
    inv_outer_factor: tl.constexpr,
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

    z = x2 * inner_factor
    sig = tl.sigmoid(z)
    silu_val = z * sig

    dx1 = dout * silu_val * inv_outer_factor
    dsilu_dz = sig * (1.0 + z * (1.0 - sig))
    dx2 = dout * (x1 * inner_factor * inv_outer_factor) * dsilu_dz

    tl.store(dx1_ptrs, dx1.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dx2_ptrs, dx2.to(dx_ptr.dtype.element_ty), mask=mask)


# custom_op (not triton_op): BUCKET_M below feeds a Triton constexpr, which
# must resolve to one concrete value - tracing into that would force a guard,
# and a recompile, on every bucket crossing.
@th.library.custom_op("ml_utils::swiglu_fwd", mutates_args=())
def _swiglu_fwd(
    x: th.Tensor, inner_factor: float, inv_outer_factor: float
) -> th.Tensor:
    original_shape = x.shape
    D = original_shape[-1] // 2
    M = x.numel() // original_shape[-1]
    x_2d = x.view(M, 2 * D)
    out_2d = th.empty((M, D), device=x.device, dtype=x.dtype)

    def grid(meta):
        return (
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
    return out_2d.view(*original_shape[:-1], D)


@th.library.custom_op("ml_utils::swiglu_bwd", mutates_args=())
def _swiglu_bwd(
    x: th.Tensor, dout: th.Tensor, inner_factor: float, inv_outer_factor: float
) -> th.Tensor:
    original_shape = x.shape
    D = original_shape[-1] // 2
    M = x.numel() // original_shape[-1]
    x_2d = x.view(M, 2 * D)
    dout_2d = dout.contiguous().view(M, D)
    dx_2d = th.empty_like(x_2d)

    def grid(meta):
        return (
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
        inner_factor,
        inv_outer_factor,
        BUCKET_M=_next_power_of_2(M),
    )
    return dx_2d.view(original_shape)


@_swiglu_fwd.register_fake
def _swiglu_fwd_fake(
    x: th.Tensor, inner_factor: float, inv_outer_factor: float
) -> th.Tensor:
    return x.new_empty(*x.shape[:-1], x.shape[-1] // 2)


@_swiglu_bwd.register_fake
def _swiglu_bwd_fake(
    x: th.Tensor, dout: th.Tensor, inner_factor: float, inv_outer_factor: float
) -> th.Tensor:
    return th.empty_like(x)


def _setup_context(ctx, inputs: tuple, output: th.Tensor) -> None:
    x, inner_factor, inv_outer_factor = inputs
    ctx.save_for_backward(x)
    ctx.inner_factor = inner_factor
    ctx.inv_outer_factor = inv_outer_factor


def _swiglu_bwd_(
    ctx: th.autograd.function.FunctionCtx,
    grad_out: th.Tensor,
) -> th.Tensor:
    saved = ctx.saved_tensors
    x = saved[0]
    inner_factor = ctx.inner_factor
    inv_outer_factor = ctx.inv_outer_factor
    return _swiglu_bwd(x, grad_out, inner_factor, inv_outer_factor), None, None


_swiglu_fwd.register_autograd(
    _swiglu_bwd_,
    setup_context=_setup_context,
)


def triton_swiglu(
    tensor: jt.Float[th.Tensor, "... in_features"],
    inner_factor: float = 1.0,
    outer_factor: float = 1.0,
) -> jt.Float[th.Tensor, "... in_features // 2"]:
    """SwiGLU activation function backed by a fused Triton kernel.

    Registered via torch.library.custom_op, transparent to torch.compile.
    """
    return _swiglu_fwd(tensor.contiguous(), inner_factor, 1.0 / outer_factor)


@_swiglu_fwd.register_kernel("cpu")
def _(
    tensor: th.Tensor, inner_factor: float = 1.0, outer_factor: float = 1.0
) -> th.Tensor:
    x, gate = tensor.chunk(2, dim=-1)
    return x * silu(inner_factor * gate) / outer_factor


def math_swiglu(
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
    x, gate = tensor.chunk(2, dim=-1)
    return x * silu(inner_factor * gate) / outer_factor


def gated_linear_unit(
    tensor: jt.Float[th.Tensor, "... in_features"],
):
    """GLU activation function.

    Applies the GLU activation function to the input tensor.
    The input tensor is split into two halves along the last dimension.

    Args:
        tensor (jt.Float[th.Tensor, "... in_features"]): Input tensor of shape (..., in_features)

    Returns:
        jt.Float[th.Tensor, "... in_features // 2"]: Output tensor of shape (..., in_features // 2)
    """
    x, gate = tensor.chunk(2, dim=-1)
    return x * th.sigmoid(gate)
