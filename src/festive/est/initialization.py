"""Bounded feature clustering and data-driven latent FESTiVE kernel initialization."""

import torch

from .festive_transform import FestiveTransform


@torch.no_grad()
def cluster_features(features, count, iterations=12, max_points=24000):
    """Farthest-point seeding followed by bounded Lloyd updates on the fit device."""
    if features.ndim != 2 or not len(features) or count < 1:
        raise ValueError(
            "Expected nonempty feature vectors and a positive cluster count"
        )
    if not torch.isfinite(features).all():
        raise ValueError("Cluster features must be finite")
    points = features[
        torch.linspace(
            0, len(features) - 1, min(max_points, len(features)), device=features.device
        ).long()
    ]
    centers = [points[len(points) // 2]]
    nearest = torch.full((len(points),), float("inf"), device=points.device)
    for _ in range(1, count):
        nearest = torch.minimum(nearest, (points - centers[-1]).square().sum(-1))
        centers.append(points[nearest.argmax()])
    centers = torch.stack(centers)
    for _ in range(iterations):
        labels = torch.cdist(points, centers).argmin(-1)
        counts = torch.bincount(labels, minlength=count)
        sums = torch.zeros_like(centers).index_add_(0, labels, points)
        centers = torch.where(
            counts[:, None] > 0, sums / counts[:, None].clamp_min(1), centers
        )
    return centers


@torch.no_grad()
def initialize_clustered_kernels(
    model,
    features,
    source,
    target,
    weights,
    kernel_coords,
    maps,
    slice_indices=None,
):
    """Initialize latent kernels from valid data; no coefficients or warmup are used.

    Each feature cluster fits a trace-regularized k-space least-squares kernel.
    FestiveTransform.lin_solve expects image phasors, so its projection follows
    the data solve, using the nearest observed feature point's actual slice maps.
    Explicit slice indices avoid assumptions about z-feature order/normalization.
    Constant source-kernel geometry and a latent last-layer model are required.
    """
    if not hasattr(model, "latent_width") or not hasattr(model, "last_layer"):
        raise ValueError("Clustered initialization requires a latent-kernel model")
    if kernel_coords.shape[0] != 1:
        raise ValueError(
            "Clustered initialization requires constant source-kernel geometry"
        )
    device = torch.device(model.device)
    valid = weights.flatten() > 0
    if not valid.any():
        raise ValueError("Clustered initialization requires valid training examples")
    features = features[valid.to(features.device)].to(device)
    source = source[valid.to(source.device)].to(device)
    target = target[valid.to(target.device)].to(device)
    maps = maps.to(device)
    if maps.ndim == 3:
        maps = maps[..., None]
    if slice_indices is None:
        if maps.shape[-1] != 1:
            raise ValueError(
                "Multislice clustering requires explicit training slice indices"
            )
        slices = torch.zeros(len(features), dtype=torch.long, device=device)
    else:
        if slice_indices.numel() != valid.numel():
            raise ValueError("Slice indices must match training examples")
        slices = (
            slice_indices.flatten()[valid.to(slice_indices.device)].to(device).long()
        )
    if (slices < 0).any() or (slices >= maps.shape[-1]).any():
        raise ValueError("Training slice index is outside the sensitivity-map volume")
    centers = cluster_features(features, model.latent_width)
    labels = torch.empty(len(features), device=device, dtype=torch.long)
    for start in range(0, len(features), 65536):
        labels[start : start + 65536] = torch.cdist(
            features[start : start + 65536], centers
        ).argmin(-1)
    kernels, representatives = [], []
    transforms = {}
    for index, center in enumerate(centers):
        distance = (features - center).square().sum(-1)
        slice_index = int(slices[distance.argmin()])
        representatives.append(slice_index)
        selected = (labels == index).nonzero().flatten()
        if not selected.numel():
            selected = distance.topk(min(512, len(features)), largest=False).indices
        selected = selected[
            torch.linspace(
                0, len(selected) - 1, min(4096, len(selected)), device=device
            ).long()
        ]
        design = source[selected].flatten(1)
        normal = design.mH @ design
        ridge = normal.diagonal().real.mean().clamp_min(1e-10) * 0.01
        normal.diagonal().add_(ridge)
        fitted = torch.linalg.solve(normal, design.mH @ target[selected])
        fitted = fitted.reshape(model.n_coil_in, model.n_src, model.n_coil_out)
        if slice_index not in transforms:
            transforms[slice_index] = FestiveTransform(
                maps[: model.n_coil_in, ..., slice_index],
                maps[: model.n_coil_out, ..., slice_index],
                kernel_coords=kernel_coords.to(device),
                device=device,
            )
        transform = transforms[slice_index]
        kernels.append(transform.lin_solve(transform(fitted[None]), tik=1e-3)[0])
    model.initialize_kernels(torch.stack(kernels), freeze=False)
    if model.last_layer.bias is not None:
        model.last_layer.bias.zero_()
    return dict(
        cluster_counts=torch.bincount(labels, minlength=model.latent_width)
        .cpu()
        .tolist(),
        representative_slices=representatives,
        kernel_norms=torch.stack(kernels).flatten(1).norm(dim=1).cpu().tolist(),
    )
