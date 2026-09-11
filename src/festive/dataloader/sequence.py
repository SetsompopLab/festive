"""
FESTIVE sequence math shared by both vendor loaders (GE and Siemens): source
ky-coordinate selection and target-offset construction. These are Python
companions to the C helpers in ``festive_helpers.c`` (``festive_make_source_coords``,
``festive_make_target_offsets``), not vendor-specific parsing, so they live
here rather than under ``siemens/`` or ``ge/``.
"""

import warnings

import numpy as np

MAX_TAR_NOFS_AXIS = 15


def festive_make_src_coords(src_ny: int, src_nfs: int, src_ry: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Companion python function for festive_make_source_coords() from the festive sequence
    (``festive_helpers.c``). Shared by both vendor loaders since it implements sequence
    math, not vendor-specific parsing.

    Parameters
    ----------
    src_ny : int
        y matrix dim for source data.
    src_nfs : int
        num lines retained fully sampled in src.
    src_ry : int
        y acceleration for source

    Returns
    -------
    ky_locs : np.ndarray
        ky coords in cycles/image
    ky_arr_inds : np.ndarray
        locs that are non-zero in src array
    """

    if src_ny == 1:
        return np.array([0.0], dtype=np.float32), np.array([0], dtype=np.int32)

    nshot = 0
    ky_locs = []
    ky_arr_inds = []

    k_ext = max(1, (src_ny - 1) // 2)
    k_ext_cent = max(0, (src_nfs - 1) // 2)

    for ky in range(-k_ext, k_ext + 1):
        if abs(ky) <= k_ext_cent or ((ky + k_ext) % src_ry == 0):
            ky_locs.append(ky)
            ky_arr_inds.append(ky + k_ext)
            nshot += 1
    ky_locs = np.array(ky_locs, dtype=np.float32)
    ky_arr_inds = np.array(ky_arr_inds, dtype=np.int32)

    return ky_locs, ky_arr_inds


def festive_tar_compute_offsets(
    ofs_width_x: int, # width, -1 for default
    ofs_width_y: int, # width, -1 for default
    fov_x: float, # [cm]
    fov_y: float, # [cm]
    src_nx: int,  # [pixels]
    src_ny: int,  # [pixels]
    tar_kmax_x: int, # [cycles/image]
    tar_kmax_y: int, # [cycles/image]
    npad_ofs: int, # [cycles/image]
    blip_kmax: float, # [cycles/cm]
    caipi: bool = False,
) -> np.ndarray:
    """Compute the target offsets used by ``Festive::festive_tar_compute_offsets``.

    The returned x and y values are normalized by ``blip_kmax``, as they are in
    the sequence. An offset width of -1 selects the minimum odd width providing
    full target coverage. ``max_nofs_axis`` can be set to the sequence build's
    ``MAX_TAR_NOFS_AXIS`` value to reproduce its clipping behavior.

    Returns a 2D array of shape (n_offsets, 2) containing the x and y offsets in [cycles/image].
    """
    if src_nx <= 0 or src_ny <= 0 or tar_kmax_x <= 0 or tar_kmax_y <= 0:
        raise ValueError(
            "src_nx, src_ny, tar_kmax_x, and tar_kmax_y must be positive"
        )
    if npad_ofs < 0:
        raise ValueError("npad_ofs must be non-negative")
    if fov_x <= 0 or fov_y <= 0:
        raise ValueError("fov_x and fov_y must be positive")
    if not ((ofs_width_x == -1) or (ofs_width_x % 2 == 1)):
        raise ValueError(f"ofs_width_x must be -1 or a positive odd integer, but got {ofs_width_x}")
    if not ((ofs_width_y == -1) or (ofs_width_y % 2 == 1)):
        raise ValueError(f"ofs_width_y must be -1 or a positive odd integer, but got {ofs_width_y}")

    src_kmax_x = max(1, (src_nx - 1) // 2 - npad_ofs)
    src_kmax_y = max(1, (src_ny - 1) // 2 - npad_ofs)
    if src_kmax_x > 1 and src_kmax_x > tar_kmax_x:
        raise ValueError(
            f"src_kmax_x is greater than tar_kmax_x: "
            f"{src_kmax_x} > {tar_kmax_x}"
        )
    if src_kmax_y > 1 and src_kmax_y > tar_kmax_y:
        raise ValueError(
            f"src_kmax_y is greater than tar_kmax_y: "
            f"{src_kmax_y} > {tar_kmax_y}"
        )

    width_x_min = (tar_kmax_x + src_kmax_x - 1) // src_kmax_x
    width_y_min = (tar_kmax_y + src_kmax_y - 1) // src_kmax_y
    if caipi:
        width_x_min = width_x_min * 2 - 1
        width_y_min = width_y_min * 2 - 1
    else:
        if width_x_min % 2 == 0:
            width_x_min += 1
        if width_y_min % 2 == 0:
            width_y_min += 1

    width_x = width_x_min if ofs_width_x == -1 else ofs_width_x
    width_y = width_y_min if ofs_width_y == -1 else ofs_width_y
    if ofs_width_x != -1 and width_x < width_x_min:
        warnings.warn(
            f"ofs_width_x ({width_x}) is less than the computed minimum "
            f"({width_x_min})",
            stacklevel=2,
        )
    if ofs_width_y != -1 and width_y < width_y_min:
        warnings.warn(
            f"ofs_width_y ({width_y}) is less than the computed minimum "
            f"({width_y_min})",
            stacklevel=2,
        )

    width_x = min(width_x, MAX_TAR_NOFS_AXIS)
    width_y = min(width_y, MAX_TAR_NOFS_AXIS)

    if width_x == 1 and width_y == 1:
        return np.zeros((1, 2), dtype=np.float32)

    if width_x == 1:
        x_min = x_step = 0.0
        x_max = 0.0
    else:
        x_max = (tar_kmax_x - src_kmax_x) / fov_x
        x_min = -x_max
        x_step = (x_max - x_min) / (width_x - 1)
    if width_y == 1:
        y_min = y_step = 0.0
        y_max = 0.0
    else:
        y_max = (tar_kmax_y - src_kmax_y) / fov_y
        y_min = -y_max
        y_step = (y_max - y_min) / (width_y - 1)

    if abs(x_max) > blip_kmax:
        raise ValueError(
            f"calculated blip x max {x_max} exceeds maximum {blip_kmax}"
        )
    if abs(y_max) > blip_kmax:
        raise ValueError(
            f"calculated blip y max {y_max} exceeds maximum {blip_kmax}"
        )

    # Cpp implementation scales as a fraction of the saved blip kmax.
    scale = 1.0 / blip_kmax if abs(blip_kmax) > 0 else 0.0
    center_x = (width_x - 1) // 2
    center_y = (width_y - 1) // 2
    offsets = []
    has_zero = not caipi
    c = 0
    for i in range(width_x):
        for j in range(width_y):
            if not caipi or c % 2 == 0:
                x = (x_min + i * x_step) * scale
                y = (y_min + j * y_step) * scale
                if i == center_x and j == center_y:
                    x = y = 0.0
                    has_zero = True
                offsets.append((x, y))
            c += 1

    if not has_zero:
        offsets.append((0.0, 0.0))

    # offsets currently normalized to [-1, 1], so now we scale to [cycles/cm]
    offsets = np.asarray(offsets, dtype=np.float32) * blip_kmax

    # now convert to [cycles/image] by multiplying by fov_x and fov_y
    offsets[:, 0] *= fov_x
    offsets[:, 1] *= fov_y

    return offsets
