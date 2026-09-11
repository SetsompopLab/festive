from typing import Dict, Sequence, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from mr_util.utils import gen_grd

from ..fit import sh
from ..utils import tonp


def find_worst_case_phase_sphere(fovs, im_size=(200, 200, 200), order=3, coeff_inds=None):
    """
    Create coordinates on a ellipsoid with diameter fovs

    Parameters
    ----------
    fovs : tuple
        Field of view in each direction [m]
    im_size : tuple
        Size of the image
    order : int
        Order of spherical harmonics
    coeff_inds : list
        Indices of coefficients to include

    Returns
    -------
    max_vals : array
        Maximum values of the spatial bases per coefficient as (N,) array
    """

    # create coordinates
    if isinstance(fovs, (int, float)):
        fovs = (fovs, fovs, fovs)
    assert len(fovs) == 3, "fovs must be a tuple of length 3 or a scalar"
    coords = gen_grd(im_size, fovs=(1, 1, 1)) # (*im_size, 3)
    msk = coords.norm(dim=-1) < 0.5
    coords = coords * torch.tensor(fovs) # scale fovs

    # find worst case phase
    return find_worst_case_phase(coords, mask=msk, order=order, coeff_inds=coeff_inds)[0]



def find_worst_case_phase(coords: np.ndarray, mask: np.ndarray = None, order: int = 3, coeff_inds: Sequence[int] = None):
    """
    For a given set of spherical harmonics, find the locations where the phase
    would be the highest, as well as their respective spatial coefficients.

    Parameters
    ----------
    im_shape : tuple
        Shape of image
    fovs : float or tuple
        Field of view in each direction, in meters
    mask : array, optional
        Spatial mask to apply to bases (such as coil sensitivity support), by default None
    order : int, optional
        Order of spherical harmonics, by default 3
    coeff_inds : list, optional
        If provided, overrides order and instead returns only the bases
        corresponding to the indices in coeff_inds

    Returns
    -------
    max_vals : array
        Maximum values of the spatial bases per coefficient as (N,) array
    max_locs : array
        Spatial locations of the maximum values as (3, N) array
    """

    coords = tonp(coords)
    coords = torch.from_numpy(coords)
    X, Y, Z = coords[..., 0], coords[..., 1], coords[..., 2]
    im_size = X.shape

    sh_bases = sh.form_spherical_bases(X, Y, Z, order=order, coeff_inds=coeff_inds)
    sh_bases = sh_bases.numpy()

    # mask bases to only include areas in fov where signal defined
    if mask is not None:
        sh_bases = sh_bases * tonp(mask[..., None])

    # reshape into pixels
    sh_bases = sh_bases.reshape(-1, sh_bases.shape[-1])  # N x SH coeffs

    max_vals = np.max(np.abs(sh_bases), axis=0)
    max_locs = np.argmax(np.abs(sh_bases), axis=0)

    # unwrap max locs
    max_inds = [np.unravel_index(i, im_size) for i in max_locs]

    max_x_locs = [X[i].item() for i in max_inds]
    max_y_locs = [Y[i].item() for i in max_inds]
    if len(im_size) == 3:
        max_z_locs = [Z[i].item() for i in max_inds]
    else:
        max_z_locs = [0 for i in max_inds]

    max_locs = np.array([max_x_locs, max_y_locs, max_z_locs])

    return max_vals, max_locs


def plot_spherical_harmonic_coeffs(
    coeff_dict: Dict[str, np.ndarray],
    coords: Optional[np.ndarray] = None,
    mask: np.ndarray = None,
    coeff_inds: Sequence[int] = None,
    sphere_fovs: Tuple[float, float, float] = (0.2, 0.2, 0.2),
    t: np.ndarray = None,
    plot_2d: bool = False,
    same_scale: bool = True,
    dark_mode=True,
    ylim: Optional[Tuple[float, float]] = None,
    H = 6, W = 4,
    tpad = 0.95,
    legend_kwargs: dict = {},
):
    """
    Plot coefficient evolution over time, optionally at a specific location in the imaging FOV.

    Parameters
    ---------
    coeff_dict : Dict
        Ntype keys with arrays of shape (Nt, Nsh)
    coords : np.ndarray
        Spatial coordinates of the imaging volume, expected shape (*im_size, 3)
    coeff_inds : list[int]
        Indices of coeffs provided. If None, assumes coefficients are given in order
        as defined in festive.util.sh starting with index 0
    t : np.ndarray
        Time axis for coefficients. Expect (Nt, ). If None, will use sample index
    plot_2d : bool
        Whether to plot only 2D coefficients or all XYZ coefficients. Default is False

    Returns
    -------
    fig, ax : matplotlib figure and axis objects
    """

    if dark_mode:
        plt.style.use("dark_background")
    else:
        plt.style.use("default")

    coeff_titles = list(coeff_dict.keys())
    Nt, Nsh = coeff_dict[coeff_titles[0]].shape
    coeffs = []
    for k, v in coeff_dict.items():
        coeff_dict[k] = tonp(v)
        assert coeff_dict[k].shape == (
            Nt,
            Nsh,
        ), f"Shape mismatch for {k}: {coeff_dict[k].shape} != ({Nt}, {Nsh})"
        coeffs.append(coeff_dict[k])
    coeffs = np.array(coeffs)  # Ntype, Nt, Nsh

    if coeff_inds is not None:
        assert (
            len(coeff_inds) == Nsh
        ), "Number of coefficient indices must match number of coefficients"
    else:
        coeff_inds = np.arange(Nsh)

    # time axis
    if t is None:
        t = np.arange(coeffs.shape[1])
        tlab = "samples"
    else:
        assert len(t) == coeffs.shape[1], "Time axis must match number of time points"
        t = tonp(t)
        tlab = "time (ms)"

    if t.min() < 1:
        t = t * 1000  # [ms]

    # use coords to get worst case phase
    coefficient_units = ["rad"] * len(sh.SH_COEFFICIENT_UNITS)

    if coords is not None:
        scales, _ = find_worst_case_phase(coords, mask=mask, coeff_inds=coeff_inds)
        loc_str = f" at location of maximum phase per basis"
    else:
        scales = find_worst_case_phase_sphere(sphere_fovs, coeff_inds=coeff_inds)
        loc_str = f" at worst case location on 200mm sphere"
    

    if plot_2d:
        coeff_inds = [c for c in coeff_inds if c in sh.SH_2D_COEFFICIENT_INDICES]

    fig_kwargs = {"dpi": 200}
    # make axis rectangular
    Nsh_plot = len(coeff_inds)
    if Nsh_plot < 4:
        fig, ax = plt.subplots(Nsh_plot, 1, figsize=(H, W * Nsh_plot), **fig_kwargs)
        ax = ax[:, None]
    elif Nsh_plot == 4:
        fig, ax = plt.subplots(2, 2, figsize=(2 * H, 2 * W), **fig_kwargs)
    elif Nsh_plot <= 6:
        fig, ax = plt.subplots(3, 2, figsize=(2 * H, 2 * W), **fig_kwargs)
    elif Nsh_plot <= 9:
        fig, ax = plt.subplots(3, 3, figsize=(3 * H, 3 * W), **fig_kwargs)
    elif Nsh_plot <= 10:
        fig, ax = plt.subplots(2, 5, figsize=(4 * H, 3 * W), **fig_kwargs)
    elif Nsh_plot <= 12:
        fig, ax = plt.subplots(3, 4, figsize=(3 * H, 4 * W), **fig_kwargs)
    elif Nsh_plot <= 16:
        fig, ax = plt.subplots(4, 4, figsize=(4 * H, 4 * W), **fig_kwargs)
    elif Nsh_plot <= 20:
        fig, ax = plt.subplots(5, 4, figsize=(4 * H, 5 * W), **fig_kwargs)
    elif Nsh_plot <= 25:
        fig, ax = plt.subplots(5, 5, figsize=(5 * H, 5 * W), **fig_kwargs)
    elif Nsh_plot <= 30:
        fig, ax = plt.subplots(6, 5, figsize=(5 * H, 6 * W), **fig_kwargs)
    else:
        fig, ax = plt.subplots(6, 6, figsize=(6 * H, 6 * W), **fig_kwargs)

    Nrow, Ncol = ax.shape
    ax = ax.ravel()
    Nax = len(ax)
    bases_titles = sh.SH_2D_COEFFICIENT_NAMES if plot_2d else sh.SH_COEFFICIENT_NAMES

    if same_scale:
        rad_min = np.nanmin((coeffs[:, :, coeff_inds] * scales[None, None, coeff_inds])) * 1.01
        rad_max = np.nanmax((coeffs[:, :, coeff_inds] * scales[None, None, coeff_inds])) * 1.01

    for j in range(coeffs.shape[0]):

        for ax_idx, i in enumerate(coeff_inds):

            sign_scale = 1

            ax[ax_idx].plot(t, coeffs[j, :, i] * scales[i] * sign_scale, label=coeff_titles[j])

            if ax_idx > len(coeff_inds) - 1 - Nrow:
                ax[ax_idx].set_xlabel(tlab)
            else:
                ax[ax_idx].set_xticklabels([])

            if i == 0:
                ax[ax_idx].legend(**legend_kwargs)

            # ax[ax_idx].set_ylabel(coefficient_units[i])
            if (ax_idx % Ncol) == 0 or (not same_scale):
                ax[ax_idx].set_ylabel(coefficient_units[i])
            else:
                ax[ax_idx].set_yticklabels([])

            ax[ax_idx].set_title(rf"Coeff #{i}: ${bases_titles[i]}$")

            if same_scale:
                ax[ax_idx].set_ylim(rad_min, rad_max)

            # add grid to all aexs
            ax[ax_idx].grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)

            if ylim is not None:
                ax[ax_idx].set_ylim(ylim)

    # extra axes
    for i in range(len(coeff_inds), Nax):
        ax[i].axis("off")
    fig.suptitle(f"Evolution of Imperfection in Spherical Harmonic Coefficients{loc_str}")
    # plt.subplots_adjust(top=tpad)
    fig.tight_layout()

    return fig, ax
