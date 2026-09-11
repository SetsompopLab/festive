"""Shared temporal selection for phase expansion and spatial rescaling."""

import numpy as np


def rescaling_time_indices(count: int, undersampling: int) -> np.ndarray:
    """Use the original endpoint-inclusive grid, retaining two points when possible."""
    if count < 1 or undersampling < 1:
        raise ValueError("Time count and undersampling must be positive")
    retained = min(count, max(2, count // undersampling))
    return np.unique(np.linspace(0, count - 1, retained, endpoint=True).astype(int))
