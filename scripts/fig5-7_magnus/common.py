"""Paths and shared data handling for the MAGNUS paper experiments."""

from pathlib import Path
import random

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "fig5-7"
RUN_NAMES = ("short", "long")


def offset_indices(count):
    # Offset subsets used by the original MAGNUS ablation sweep.
    grid = torch.arange(81).reshape(9, 9)
    if count == 5:
        return grid[::4, ::4].reshape(-1)[::2]
    if count == 9:
        return grid[::4, ::4].reshape(-1)
    if count == 13:
        return torch.cat((offset_indices(9), torch.tensor([20, 24, 56, 60])))
    if count == 25:
        return grid[::2, ::2].reshape(-1)
    if count == 41:
        return grid.reshape(-1)[::2]
    if count == 81:
        return grid.reshape(-1)
    raise ValueError("Offset count must be one of 5, 9, 13, 25, 41, 81")


def output_path(path):
    # Resolve before checking so a symlink cannot redirect writes to legacy data.
    path = Path(path).resolve()
    if not path.is_relative_to(DATA_ROOT.resolve()):
        raise ValueError(f"Outputs must stay inside {DATA_ROOT}: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_tensor(path, mmap=False):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=mmap)


def save_tensor(value, path):
    torch.save(value, output_path(path))


def seed_everything(seed=12051999):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_coefficients(scan_folder, folder="festive_archive"):
    data = load_tensor(scan_folder / folder / "coeffs.pt")
    times = load_tensor(scan_folder / "target" / "times.pt")
    if data["coeffs"].shape != (*times.shape, 16):
        raise ValueError(f"Coefficient shape does not match target times in {folder}")
    torch.testing.assert_close(data["times"], times, atol=1e-7, rtol=0)
    return data


def normalize_magnitude(image, reference):
    # Figure 5 uses one least-squares magnitude scale per slice.
    image = image.abs()
    reference = reference.abs()
    scale = (image * reference).sum(dim=(0, 1), keepdim=True)
    scale /= image.square().sum(dim=(0, 1), keepdim=True).clamp_min(1e-20)
    return image * scale
