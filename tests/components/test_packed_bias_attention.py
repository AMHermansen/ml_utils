import pytest
import torch as th

from ml_utils.components.attention._backends import (
    math_bias_attention as _ref_attention,
)
from ml_utils.components.attention._backends import (
    pack_bias_matrix,
    packed_dense_bias_attention,
    packed_full_bias_attention,
)
from ml_utils.torch_utils.packing import pack_tensor, unpack_tensor

CUDA_AVAILABLE = th.cuda.is_available()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"

th.manual_seed(0)


def _cosine_similarity(x: th.Tensor, y: th.Tensor) -> th.Tensor:
    """Scale-independent similarity between two tensors, flattened."""
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    return (x * y).sum() / (x.norm() * y.norm() + 1e-8)


def _build_packed_inputs(
    seq_lens: list[int], num_heads: int, head_dim: int, dtype: th.dtype
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor, th.Tensor, int]:
    """Builds a ragged-length mask plus packed random q/k/v for one test case."""
    batch_size = len(seq_lens)
    max_seqlen = max(seq_lens)

    mask = th.zeros(batch_size, max_seqlen, dtype=th.bool, device=DEVICE)
    for row, length in enumerate(seq_lens):
        mask[row, :length] = True

    def randn(*shape: int) -> th.Tensor:
        return th.randn(*shape, device=DEVICE, dtype=th.float32).to(dtype)

    q_dense = randn(batch_size, max_seqlen, num_heads, head_dim)
    k_dense = randn(batch_size, max_seqlen, num_heads, head_dim)
    v_dense = randn(batch_size, max_seqlen, num_heads, head_dim)

    cu_seqlens, q_packed = pack_tensor(mask, q_dense)
    _, k_packed = pack_tensor(mask, k_dense)
    _, v_packed = pack_tensor(mask, v_dense)
    return mask, cu_seqlens, q_packed, k_packed, v_packed, max_seqlen


@pytest.mark.parametrize("dtype", [th.float16, th.bfloat16])
def test_packed_dense_bias_attention_matches_math_reference(dtype: th.dtype) -> None:
    """Packed q/k/v + dense bias kernel agrees with the math reference."""
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")

    seq_lens = [7, 13, 5, 11]
    num_heads, head_dim = 4, 32
    mask, cu_seqlens, q_packed, k_packed, v_packed, max_seqlen = _build_packed_inputs(
        seq_lens, num_heads, head_dim, dtype
    )
    batch_size = len(seq_lens)

    def randn(*shape: int) -> th.Tensor:
        return th.randn(*shape, device=DEVICE, dtype=th.float32).to(dtype)

    bias = randn(batch_size, num_heads, max_seqlen, max_seqlen).requires_grad_(True)
    q_packed, k_packed, v_packed = (
        t.clone().requires_grad_(True) for t in (q_packed, k_packed, v_packed)
    )

    out_packed = packed_dense_bias_attention(
        q_packed, k_packed, v_packed, cu_seqlens, bias, max_seqlen=max_seqlen
    )

    q_ref, k_ref, v_ref = (
        unpack_tensor(cu_seqlens, t.detach(), max_length=max_seqlen)[1]
        .clone()
        .requires_grad_(True)
        for t in (q_packed, k_packed, v_packed)
    )
    bias_ref = bias.detach().clone().requires_grad_(True)
    pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
    attn_mask = pair_mask.unsqueeze(1).expand(-1, num_heads, -1, -1)
    out_dense = _ref_attention(q_ref, k_ref, v_ref, bias_ref, attn_mask)
    _, out_ref_packed = pack_tensor(mask, out_dense)

    assert _cosine_similarity(out_packed, out_ref_packed) > 0.99

    out_packed.sum().backward()
    out_dense.sum().backward()

    assert q_ref.grad is not None
    assert k_ref.grad is not None
    assert v_ref.grad is not None
    _, dq_ref = pack_tensor(mask, q_ref.grad)
    _, dk_ref = pack_tensor(mask, k_ref.grad)
    _, dv_ref = pack_tensor(mask, v_ref.grad)
    for grad_packed, grad_ref in [
        (q_packed.grad, dq_ref),
        (k_packed.grad, dk_ref),
        (v_packed.grad, dv_ref),
        (bias.grad, bias_ref.grad),
    ]:
        assert grad_packed is not None
        assert grad_ref is not None
        assert _cosine_similarity(grad_packed, grad_ref) > 0.95


@pytest.mark.parametrize("dtype", [th.float16, th.bfloat16])
def test_packed_full_bias_attention_matches_math_reference(dtype: th.dtype) -> None:
    """Fully packed (q/k/v and bias) kernel agrees with the math reference."""
    if not CUDA_AVAILABLE:
        pytest.skip("Need CUDA for the Triton packed bias attention kernel")

    seq_lens = [7, 13, 5, 11]
    num_heads, head_dim = 4, 32
    mask, cu_seqlens, q_packed, k_packed, v_packed, max_seqlen = _build_packed_inputs(
        seq_lens, num_heads, head_dim, dtype
    )
    batch_size = len(seq_lens)

    def randn(*shape: int) -> th.Tensor:
        return th.randn(*shape, device=DEVICE, dtype=th.float32).to(dtype)

    # Feature-last (batch_size, Lmax, Lmax, H): pack_bias_matrix's layout.
    bias_dense = randn(batch_size, max_seqlen, max_seqlen, num_heads)
    bias_dense.requires_grad_(True)
    q_packed, k_packed, v_packed = (
        t.clone().requires_grad_(True) for t in (q_packed, k_packed, v_packed)
    )
    packed_bias = pack_bias_matrix(bias_dense, cu_seqlens)
    packed_bias.retain_grad()

    out_packed = packed_full_bias_attention(
        q_packed, k_packed, v_packed, cu_seqlens, packed_bias, max_seqlen=max_seqlen
    )

    q_ref, k_ref, v_ref = (
        unpack_tensor(cu_seqlens, t.detach(), max_length=max_seqlen)[1]
        .clone()
        .requires_grad_(True)
        for t in (q_packed, k_packed, v_packed)
    )
    bias_ref_dense = bias_dense.detach().clone().requires_grad_(True)
    # math_bias_attention wants head-first (batch_size, H, Lmax, Lmax).
    bias_ref = bias_ref_dense.permute(0, 3, 1, 2)
    pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
    attn_mask = pair_mask.unsqueeze(1).expand(-1, num_heads, -1, -1)
    out_dense = _ref_attention(q_ref, k_ref, v_ref, bias_ref, attn_mask)
    _, out_ref_packed = pack_tensor(mask, out_dense)

    assert _cosine_similarity(out_packed, out_ref_packed) > 0.99

    out_packed.sum().backward()
    out_dense.sum().backward()

    assert q_ref.grad is not None
    assert k_ref.grad is not None
    assert v_ref.grad is not None
    assert bias_ref_dense.grad is not None
    assert packed_bias.grad is not None
    _, dq_ref = pack_tensor(mask, q_ref.grad)
    _, dk_ref = pack_tensor(mask, k_ref.grad)
    _, dv_ref = pack_tensor(mask, v_ref.grad)
    dbias_ref = pack_bias_matrix(bias_ref_dense.grad, cu_seqlens)
    for grad_packed, grad_ref in [
        (q_packed.grad, dq_ref),
        (k_packed.grad, dk_ref),
        (v_packed.grad, dv_ref),
        (packed_bias.grad, dbias_ref),
    ]:
        assert grad_packed is not None
        assert grad_ref is not None
        assert _cosine_similarity(grad_packed, grad_ref) > 0.95


def test_pack_bias_matrix_matches_boolean_mask_indexing() -> None:
    """pack_bias_matrix agrees with direct boolean-mask indexing of the pair mask."""
    seq_lens = [3, 5, 2]
    max_seqlen = max(seq_lens)
    num_heads = 4
    device = "cpu"

    mask = th.zeros(len(seq_lens), max_seqlen, dtype=th.bool, device=device)
    for row, length in enumerate(seq_lens):
        mask[row, :length] = True
    cu_seqlens, _ = pack_tensor(mask, th.zeros(len(seq_lens), max_seqlen, 1))

    bias_dense = th.randn(len(seq_lens), max_seqlen, max_seqlen, num_heads)
    pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)

    packed = pack_bias_matrix(bias_dense, cu_seqlens)
    expected = bias_dense[pair_mask]

    assert th.equal(packed, expected)
    assert packed.shape == (sum(length**2 for length in seq_lens), num_heads)
