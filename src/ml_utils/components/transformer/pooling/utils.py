from typing import Literal, TypeAlias

import torch as th
from torch import nn

from ml_utils.components.wrapper.residual import ResidualConfig
from ml_utils.torch_utils import get_packed_mean_aggregation, get_packed_sum_aggregation
from ml_utils.torch_utils.types import CulensTensor, PackedTensor

PoolingType: TypeAlias = Literal["mean", "sum", "both"]

_POOLING_MULTIPLIER: dict[PoolingType | None, int] = {
    None: 1,
    "mean": 2,
    "sum": 2,
    "both": 3,
}


def build_conditional_projection(
    in_features: int, out_features: int
) -> nn.Linear | nn.Identity:
    """Builds a linear projection, or an identity if the dimensions already match.

    Args:
        in_features: Input feature dimension.
        out_features: Output feature dimension.

    Returns:
        A `nn.Linear` mapping `in_features` to `out_features`, or `nn.Identity` if
        `in_features == out_features`.
    """
    if in_features == out_features:
        return nn.Identity()
    return nn.Linear(in_features=in_features, out_features=out_features)


def build_pooling_out_mapping(
    latent_dim: int,
    out_features: int,
    pooling_type: PoolingType | None,
) -> nn.Module:
    """Builds the pooling-aware output projection.

    Args:
        latent_dim: Feature dimension of a single pooled component (e.g. the class
            token).
        out_features: Desired output feature dimension.
        pooling_type: Which pooling components are concatenated before this
            projection. One of "mean", "sum", "both", or None.

    Returns:
        A `nn.Sequential(RMSNorm, Linear)` mapping the concatenated pooled features
        to `out_features`, or `nn.Identity` if the dimensions already match.
    """
    combined_dim = latent_dim * _POOLING_MULTIPLIER[pooling_type]
    if combined_dim == out_features:
        return nn.Identity()
    return nn.Sequential(
        nn.RMSNorm(combined_dim),
        nn.Linear(in_features=combined_dim, out_features=out_features),
    )


def compute_pooled_features(
    packed_values: PackedTensor,
    cu_seqlens: CulensTensor,
    pooling_type: PoolingType | None,
) -> th.Tensor:
    """Aggregates packed tokens according to `pooling_type`.

    Args:
        packed_values: Packed tokens to aggregate. Shape (total_len, features).
        cu_seqlens: Cumulative sequence lengths. Shape (batch_size + 1,).
        pooling_type: One of "mean", "sum", "both". Must not be None.

    Returns:
        The concatenated pooled features. Shape
        (batch_size, features * n_pooling_terms).
    """
    pooled_components = []
    if pooling_type in {"mean", "both"}:
        pooled_components.append(get_packed_mean_aggregation(packed_values, cu_seqlens))
    if pooling_type in {"sum", "both"}:
        pooled_components.append(get_packed_sum_aggregation(packed_values, cu_seqlens))
    return th.cat(pooled_components, dim=-1)


def _default_residual_config_pooling_factory(
    norm_name: Literal["layer", "rms"] | None = "rms",
    norm_eps: float = 1e-5,
    use_layer_scale: bool = False,  # Default no layer scale in pooling
    drop_path_rate: float = 0.0,
    input_format: Literal["packed", "unpacked"] = "packed",
    dropout_rate: float = 0.0,
) -> ResidualConfig:
    return ResidualConfig(
        norm_name=norm_name,
        norm_eps=norm_eps,
        use_layer_scale=use_layer_scale,
        drop_path_rate=drop_path_rate,
        input_format=input_format,
        dropout_rate=dropout_rate,
    )
