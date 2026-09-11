"""Optional, reference-free weighting of valid FESTiVE training examples."""

from typing import Literal

import torch

LossWeighting = Literal["none", "time_count", "high_k"]


def make_loss_weights(
    weights: torch.Tensor,
    mode: LossWeighting = "none",
    times: torch.Tensor | None = None,
    radii: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reweight valid examples, retaining zeros and a mean of one over valid data.

    ``time_count`` uses inverse counts at each exact acquired timestamp, not
    normalized feature bins or inverse signal magnitude. ``high_k`` uses
    ``1 + (radius / max_valid_radius)**2``: a smooth 2x edge:center ratio.
    Times/radii must have the same shape and sample order as the input weights.
    The ``none`` mode leaves existing weights and their normalization unchanged.
    """
    if mode not in ("none", "time_count", "high_k"):
        raise ValueError(f"Unknown loss weighting: {mode}")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Training weights must be finite and nonnegative")
    if mode == "none":
        return weights
    valid = weights > 0
    if not valid.any():
        raise ValueError("Loss weighting requires at least one valid example")
    selected = weights[valid].float()
    values = times if mode == "time_count" else radii
    if values is None or values.shape != weights.shape:
        raise ValueError(f"{mode} requires aligned times/radii matching the weights")
    values = values.to(weights.device)[valid]
    if not torch.isfinite(values).all():
        raise ValueError("Valid-example times/radii must be finite")
    if mode == "time_count":
        _, inverse, counts = torch.unique(
            values, return_inverse=True, return_counts=True
        )
        selected = selected / counts[inverse]
    else:
        if (values < 0).any():
            raise ValueError("K-space radii must be nonnegative")
        values = values.float()
        radius = values / values.max().clamp_min(torch.finfo(values.dtype).eps)
        selected = selected * (1 + radius.square())
    result = torch.zeros_like(weights, dtype=selected.dtype)
    result[valid] = selected / selected.mean()
    return result


def training_radii(trajectory: torch.Tensor, slice_count: int) -> torch.Tensor:
    """Expand offset-adjusted (repeat,time,shot,coordinate) trajectories for fitting.

    Output order is (repeat, time*slice*shot), matching FestivePipeline.preprocess.
    """
    if trajectory.ndim != 4 or slice_count < 1:
        raise ValueError(
            "Expected (repeat,time,shot,coordinate) trajectories and slices"
        )
    radii = trajectory.norm(dim=-1)
    return radii[:, :, None, :].expand(-1, -1, slice_count, -1).flatten(1)
