import pytest
import torch as th
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_utils.components.pairformer.triangle_attention import TriangleAttention
from ml_utils.components.pairformer.utils import TriangleAttentionConfig
from tests.helpers import float_tensors, int_tensors

CUDA_AVAILABLE = th.cuda.is_available()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"

th.manual_seed(0)
th.cuda.manual_seed(0)


def _select_tolerances(dtype):
    if dtype == th.bfloat16:
        # bfloat16 has huge dynamic range but very low precision (7 mantissa bits)
        tolerances = {
            "l1_tol": 1e-1,
            "rms_tol": 1e-1,
            "rel_rms_tol": 1e-1,
            "cos_tol": 1e-3,
        }
    elif dtype == th.float16:
        tolerances = {
            "l1_tol": 5e-2,
            "rms_tol": 5e-2,
            "rel_rms_tol": 5e-2,
            "cos_tol": 1e-3,
        }
    else:
        tolerances = {}
    return tolerances


def _compute_close_metrics(x, y):
    diff = x - y
    l1 = diff.abs().mean()
    rms = (diff.pow(2).mean()).sqrt()
    denom = (x.pow(2).mean()).sqrt() + 1e-8
    rel_rms = rms / denom
    cos_sim = (x * y).sum() / (x.norm() * y.norm() + 1e-8)
    return cos_sim, l1, rel_rms, rms


def _assert_close_metrics(
    x, y, l1_tol=5e-2, rms_tol=5e-2, rel_rms_tol=5e-2, cos_tol=1e-3
):
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    cos_sim, l1, rel_rms, rms = _compute_close_metrics(x, y)
    if x.norm() < 1e-6 or y.norm() < 1e-6:
        cos_sim = 1  # avoid instability around 0

    assert l1 < l1_tol, f"L1 too large: {l1}"
    assert rms < rms_tol, f"RMS too large: {rms}"
    assert rel_rms < rel_rms_tol, f"Rel RMS too large: {rel_rms}"
    assert cos_sim > (1 - cos_tol), f"Cosine similarity too low: {cos_sim}"


@pytest.mark.slow
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=16, max_value=48),
    # head_dim must be power-of-2 and ≥ 16 for the Triton kernel
    num_heads=st.integers(min_value=1, max_value=4),
    head_dim=st.sampled_from([16, 32, 64]),
    direction=st.sampled_from(["starting", "ending"]),
    dtype=st.sampled_from([th.float16, th.bfloat16]),
    variable_lengths=st.booleans(),
    data=st.data(),
)
@settings(deadline=None, max_examples=10)
def test_triangle_attention_triton_vs_math(
    batch_size,
    seq_len,
    num_heads,
    head_dim,
    direction,
    dtype,
    variable_lengths,
    data,
):
    if not CUDA_AVAILABLE:
        pytest.skip("Triton triangle attention requires CUDA")

    tolerances = _select_tolerances(dtype)

    in_features = num_heads * head_dim

    # Optionally make sequence lengths shorter than the padded max to exercise masking
    if variable_lengths:
        seq_lens = data.draw(
            int_tensors(
                shape=(batch_size,),
                min_value=max(1, seq_len // 2),
                max_value=seq_len,
            )
        ).to(DEVICE)
    else:
        seq_lens = th.full((batch_size,), seq_len, device=DEVICE)

    x = data.draw(
        float_tensors(shape=(batch_size, seq_len, seq_len, in_features))
    ).to(dtype=dtype, device=DEVICE)

    config = TriangleAttentionConfig(
        num_heads=num_heads,
        bias_attention_mode="math",
    )

    # Build the reference (math) module
    module_math = (
        TriangleAttention(in_features=in_features, direction=direction, config=config)
        .to(DEVICE)
        .to(dtype)
    )

    # Build the triton module with identical weights
    module_triton = (
        TriangleAttention(in_features=in_features, direction=direction, config=config)
        .to(DEVICE)
        .to(dtype)
    )
    module_triton.load_state_dict(module_math.state_dict())
    module_triton.attention_bias_mode = "triton"

    # ---- Forward ----
    x_math = x.detach().requires_grad_(True)
    x_triton = x.detach().requires_grad_(True)

    out_math = module_math._math_attention_forward(x_math, seq_lens)
    out_triton = module_triton(x_triton, seq_lens)

    assert out_math.shape == out_triton.shape, (
        f"Shape mismatch: math={out_math.shape}, triton={out_triton.shape}"
    )
    _assert_close_metrics(out_triton, out_math, **tolerances)

    # ---- Backward ----
    out_math.sum().backward()
    out_triton.sum().backward()

    # TODO: Hypothesis's minimal shrunk counterexample has `x` as a constant
    # tensor (all elements equal, e.g. 10.0). At bfloat16 this makes the
    # gradient comparison between the Triton and math backends diverge well
    # past tolerance (L1 ~4.1 vs required <0.1) - plausibly softmax-tie /
    # row-max-subtraction handling differing between the two backward kernels
    # for degenerate constant-valued rows. Needs kernel-level investigation,
    # not a data-generation issue.
    _assert_close_metrics(x_triton.grad, x_math.grad, **tolerances)

    for (name_math, p_math), (name_triton, p_triton) in zip(
        module_math.named_parameters(), module_triton.named_parameters()
    ):
        assert name_math == name_triton, "Parameter name mismatch between modules"
        if p_math.grad is not None and p_triton.grad is not None:
            _assert_close_metrics(p_triton.grad, p_math.grad, **tolerances)
        else:
            assert p_math.grad is None and p_triton.grad is None, (
                f"Gradient missing in one backend for: {name_math}"
            )
