import gc
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from jaxtyping import Float
from matplotlib import MatplotlibDeprecationWarning, cm
from matplotlib import colors as mcolors
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
from tqdm import tqdm
import imageio
from typing import Optional, Tuple

from festive.utils import tonp

warnings.filterwarnings("ignore", category=MatplotlibDeprecationWarning)


# Save Gif of recons
def save_phase_gif(recons, fname, mask = None, rot = False, fps=5, cmap='gray', phase_scale=1.0):
    # Save GIF of (T, X, Y) array across T
    recons = tonp(recons)

    if mask is not None:
        mask = tonp(mask).astype(np.bool)
        if mask.ndim == recons.ndim:
            recons[mask] = np.nan
        else:
            recons[:, mask] = np.nan

    if rot:
        recons = np.rot90(recons, k=1, axes=(1, 2))

    if cmap == 'gray':
        recons = recons / np.max(np.abs(recons))
        recons = (recons * 255).astype(np.uint8)
        frames = []
        for t in tqdm(range(recons.shape[0])):
            frame = recons[t, ...]
            frames.append(frame)
    elif cmap == 'jet':
        import matplotlib.pyplot as plt
        frames = []
        for t in tqdm(range(recons.shape[0])):
            frame = plt.cm.jet((recons[t, ...] + np.pi) / (2 * np.pi * phase_scale))[:, :, :3]
            frame = (frame * 255).astype(np.uint8)
            frames.append(frame)
    else:
        raise ValueError("Unsupported colormap. Use 'gray' or 'jet'.")
    imageio.mimsave(fname, frames, fps=fps, loop=0)

def save_trj_gif(
        trj: Float[np.ndarray, "Nt 2"],
        t: Float[np.ndarray, "Nt"],
        tt_inds: Float[np.ndarray, "T"],
        out_path: str,
        fps: int = 30,
        dot_color: str = "#00FFFF",
        line_color: str = "#BBBBBB",
        labels: bool = True,
        ksp_2d: Optional[Float[np.ndarray, "X Y"]] = None,
        ksp_2d_vlims: Optional[Tuple[float, float]] = None,
):
    """
    Save GIF of k-space trajectory with current position marker moving along it.
    """
    trj = tonp(trj)
    t = tonp(t)
    tt_inds = tonp(tt_inds)

    Nt = trj.shape[0]

    fig, ax = plt.subplots(figsize=(6, 6), dpi=200)

    # axis setup
    xmin, xmax = np.nanmin(trj[:, 0]), np.nanmax(trj[:, 0])
    ymin, ymax = np.nanmin(trj[:, 1]), np.nanmax(trj[:, 1])
    dx, dy = xmax - xmin, ymax - ymin
    pad = 0.05 * max(dx, dy)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal", adjustable="box")

    # plot ksp_2d overlayed on coordinates from xmin-xmax and ymin-ymax
    if ksp_2d is not None:
        ksp_2d = tonp(ksp_2d)
        extent = [xmin - pad, xmax + pad + 1, ymin - pad, ymax + pad - 1]
        if ksp_2d_vlims is not None:
            vmin, vmax = ksp_2d_vlims
        else:
            vmin = np.nanmin(ksp_2d)
            vmax = np.nanmax(ksp_2d)
        ax.imshow(
            ksp_2d,
            cmap='gray',
            origin='lower',
            extent=extent,
            aspect='auto',
            alpha=1.0,
            vmin=vmin,
            vmax=vmax,
        )

    # Plot full trajectory in background
    ax.plot(
        trj[:, 0], trj[:, 1], linestyle="None", marker=".", markersize=1, color=line_color, alpha=0.4
    )
    init_idx = int(tt_inds[0])


    # Current position marker
    (curr_pt,) = ax.plot(
        [trj[0, 0]],
        [trj[0, 1]],
        linestyle="None",
        marker="o",
        markersize=8,
        color=dot_color,
    )

    # Traversed path line (up to current point)
    (past_line,) = ax.plot(
        trj[: init_idx + 1, 0],
        trj[: init_idx + 1, 1],
        linestyle="-",
        linewidth=2,
        color=line_color,
        alpha=0.9,
    )

    # Axes settings
    if labels:
        ax.set_title("k-space Trajectory")
        ax.set_xlabel("kx")
        ax.set_ylabel("ky")
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_title("")
        ax.set_xlabel("")
        ax.set_ylabel("")
        # remove splines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.patch.set_alpha(0.0)
        # fig.patch.set_alpha(0.05)

    frames = tt_inds.shape[0]

    def _update(frame_idx):
        k = int(tt_inds[frame_idx])
        curr_pt.set_data([trj[k, 0]], [trj[k, 1]])
        past_line.set_data(trj[: k + 1, 0], trj[: k + 1, 1])
        return [past_line, curr_pt]

    ani = FuncAnimation(
        fig, _update, frames=frames, repeat=True, cache_frame_data=False, blit=True
    )
    ani.save(
        out_path,
        writer=PillowWriter(fps=fps),
        dpi=100,
    )

    return ani


def plot_contour_phasemaps(
    phase1: Float[np.ndarray, "T X Y Z"],
    phase2: Float[np.ndarray, "T X Y Z"],
    mask: Float[np.ndarray, "X Y Z"],
    trj: Float[np.ndarray, "Nt 2"],
    t: Float[np.ndarray, "Nt"],
    tt_inds: Float[np.ndarray, "T"],
    title1: str,
    title2: str,
    out_path: str,
    time_stride=2,
    contour_levels=64,
    phase_max=np.pi / 2,
    dpi=100,
    fps=None,
    writer="imagemagick",
    dark=False,
    label = True,
    cbar: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    box_aspect: Optional[Tuple[float, float, float]] = None,
    proj_args: dict = dict(elev=20, azim=15), # dict(elev=30, azim=-60)
):
    """
    Plot time-evolving phase in 3D at multiple slices as contour slices

    Parameters
    ----------
    phase1 : Float[np.ndarray, "T X Y Z"]
        The first phase map to plot.
    phase2 : Float[np.ndarray, "T X Y Z"]
        The second phase map to plot.
    mask : Float[np.ndarray, "X Y Z"]
        The mask to apply to the phase maps.
    trj : Float[np.ndarray, "Nt 2"]
        The trajectory data.
    t : Float[np.ndarray, "Nt"]
        The time data.
    tt_inds : Float[np.ndarray, "T"]
        The time indices for the trajectory.
    title1 : str
        The title for the first phase map.
    title2 : str
        The title for the second phase map.
    out_path : str
        The output path for the plot.
    time_stride : int
        The time stride for the animation.
    contour_levels : int
        The number of contour levels to use.
    phase_max : float
        The maximum phase value.
    dpi : int
        The DPI for the output plot.
    """

    # numpy
    phase1 = tonp(phase1)
    phase2 = tonp(phase2)
    mask = tonp(mask)
    trj = tonp(trj)
    t = tonp(t)
    tt_inds = tonp(tt_inds)

    mask = mask > 0

    Nt, Nx, Ny, Nz = phase1.shape
    assert phase1.shape == phase2.shape
    assert Nz <= 10, "Too many slices for phase plotting..."

    # generate coordinates and levels
    x = np.linspace(0, 1, Nx)
    y = np.linspace(0, 1, Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    levels = np.linspace(-phase_max, phase_max, contour_levels) * 1.05
    Nmax = phase_max * 1000
    level_ofs = np.linspace(-Nmax, Nmax, Nz)

    fig = plt.figure(figsize=(16, 6) if figsize is None else figsize)
    gs = fig.add_gridspec(1, 5, width_ratios=[1.3, 1.3, 0.2, 0.2, 1], wspace=0.01)
    ax1 = fig.add_subplot(gs[0, 0], projection="3d", **proj_args)
    ax2 = fig.add_subplot(gs[0, 1], projection="3d", **proj_args)

    # optional colorbar panel
    ax2b = fig.add_subplot(gs[0, 2])
    ax2c = fig.add_subplot(gs[0, 3])
    ax2b.axis("off")

    ax3 = fig.add_subplot(gs[0, 4])
    ax3.axis("off")

    if cbar:
        # put colorbar on ax2c from [-phase_max, phase_max]
        im_fake = ax2c.imshow(
            np.zeros((1, 1)) * np.nan, vmin=-phase_max, vmax=phase_max, cmap="jet"
        )
        ax2c.axis("off")
        ax2c.set_xticks([])
        ax2c.set_yticks([])

        # anchor colorbar to left
        fig.colorbar(
            im_fake,
            ax=ax2b,
            orientation="vertical",
            shrink=1,
            aspect=20,
            label="Radians",
            anchor=(0, 0.5),
        )
    else:
        ax2c.axis("off")
        ax2c.set_xticks([])
        ax2c.set_yticks([])

    # darken the 3D panes
    if dark:
        for ax in [ax1, ax2]:
            pcolor = (0.1, 0.1, 0.1, 1)
            ax.xaxis.set_pane_color(pcolor)
            ax.yaxis.set_pane_color(pcolor)
            ax.zaxis.set_pane_color(pcolor)

    if box_aspect is not None:
        for ax in (ax1, ax2):
            if hasattr(ax, "set_box_aspect"):
                ax.set_box_aspect(box_aspect)

    frames = list(range(0, Nt, max(1, int(time_stride))))

    # Index map from phase frame -> trajectory time index
    tt_inds_np = tt_inds.numpy() if hasattr(tt_inds, "numpy") else np.asarray(tt_inds)

    # Background dotted trajectory (low alpha)
    if dark:
        line_color = "#AAAAAA"
    else:
        line_color = "k"

    ax3.plot(
        trj[:, 0], trj[:, 1], linestyle="None", marker=".", markersize=1, color=line_color, alpha=0.15
    )

    # Current position marker (large dot)
    init_idx = int(tt_inds_np[frames[0]]) if len(frames) > 0 else 0
    (curr_pt,) = ax3.plot(
        [trj[init_idx, 0]],
        [trj[init_idx, 1]],
        linestyle="None",
        marker="o",
        markersize=8,
        color="crimson",
    )

    # Traversed path line (up to current point)
    (past_line,) = ax3.plot(
        trj[: init_idx + 1, 0],
        trj[: init_idx + 1, 1],
        linestyle="-",
        linewidth=1.5,
        color=line_color,
        alpha=0.6,
    )

    # Axes settings for trajectory plot
    xmin, xmax = np.nanmin(trj[:, 0]), np.nanmax(trj[:, 0])
    ymin, ymax = np.nanmin(trj[:, 1]), np.nanmax(trj[:, 1])
    dx, dy = xmax - xmin, ymax - ymin
    pad = 0.05 * max(dx, dy)
    ax3.set_xlim(xmin - pad, xmax + pad)
    ax3.set_ylim(ymin - pad, ymax + pad)
    ax3.set_aspect("equal", adjustable="box")
    if label:
        ax3.set_title("Trajectory (kx, ky)")
        ax3.set_xlabel("kx")
        ax3.set_ylabel("ky")

    def _clear_contours(ax):
        # Remove only contour/patch collections from this 3D axes
        for coll in list(ax.collections):
            coll.remove()

    def _style_3d(ax):
        ax.set_xlim3d(0, 1)
        ax.set_ylim3d(0, 1)
        ax.set_zlim3d(-Nmax * 1.2, Nmax * 1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        if label:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

    contour_args = dict(
        zdir = "z",
        alpha = 1.0 if Nz == 2 else 0.85,
        cmap = "jet",
        antialiased = False,
        # linewidths=0.1,
    )

    def _update(frame_idx):
        ti = frames[frame_idx]

        # Clear previous filled contours (robust across 3D contourf variants)
        _clear_contours(ax1)
        _clear_contours(ax2)

        # Re-draw all slices for phase1
        for z in range(Nz):
            slc = level_ofs[z] + np.clip(phase1[ti, ..., z], -phase_max, phase_max)
            slc[~mask[..., z]] = np.nan
            ax1.contourf(
                X,
                Y,
                slc,
                levels=level_ofs[z] + levels,
                **contour_args,
            )

        # Re-draw all slices for phase2
        for z in range(Nz):
            slc = level_ofs[z] + np.clip(phase2[ti, ..., z], -phase_max, phase_max)
            slc[~mask[..., z]] = np.nan
            ax2.contourf(
                X,
                Y,
                slc,
                levels=level_ofs[z] + levels,
                **contour_args,
            )

        # Re-apply static styling (cla() not used, so this is cheap)
        _style_3d(ax1)
        _style_3d(ax2)

        # Update trajectory
        k = int(tt_inds_np[ti])
        curr_pt.set_data([trj[k, 0]], [trj[k, 1]])
        past_line.set_data(trj[: k + 1, 0], trj[: k + 1, 1])

        return []  # blit=False

    for ax in [ax1, ax2]:
        ax.set_xlim3d(0, 1)
        ax.set_ylim3d(0, 1)
        ax.set_zlim3d(-Nmax * 1.2, Nmax * 1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        if label:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

    ax1.set_title(title1, y=0.93)
    ax2.set_title(title2, y=0.93)

    # Turn into gif
    ani = FuncAnimation(
        fig, _update, frames=len(frames), repeat=True, cache_frame_data=False, blit=False
    )
    update_func = lambda _i, _n: progress_bar.update(1)
    with tqdm(total=len(frames), desc="Saving gif") as progress_bar:
        ani.save(out_path, writer=writer, dpi=dpi, progress_callback=update_func, fps=fps)

    return ani


def plot_contour_phase1(
    phase1: Float[np.ndarray, "T X Y Z"],
    mask: Float[np.ndarray, "X Y Z"],
    title1: str,
    out_path: str,
    time_stride=2,
    contour_levels=64,
    phase_max=np.pi / 2,
    dpi=100,
    fps=None,
    writer="imagemagick",
    dark=False,
    label=True,
    cbar: bool = True,
    pspace_factor: float = 1.2,
    figsize: Optional[Tuple[float, float]] = None,
    box_aspect: Optional[Tuple[float, float, float]] = None,
    proj_args: dict = dict(elev=20, azim=15),  # dict(elev=30, azim=-60)
):
    """
    Plot time-evolving phase1 in 3D at multiple slices as contour slices, saved as a GIF.

    This is a simplified 1x1 version of `plot_contour_phasemaps`:
    - plots only `phase1`
    - no `phase2`
    - no trajectory panel
    """

    phase1 = tonp(phase1)
    mask = tonp(mask)
    mask = mask > 0

    Nt, Nx, Ny, Nz = phase1.shape
    assert Nz <= 10, "Too many slices for phase plotting..."

    # generate coordinates and levels
    x = np.linspace(0, 1, Nx)
    y = np.linspace(0, 1, Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    levels = np.linspace(-phase_max, phase_max, contour_levels) * 1.05
    Nmax = phase_max * 1000
    level_ofs = np.linspace(-Nmax, Nmax, Nz)

    fig = plt.figure(figsize=(7, 7) if figsize is None else figsize, dpi=dpi)
    ax1 = fig.add_subplot(1, 1, 1, projection="3d", **proj_args)

    # add gridlines to the plot
    ax1.grid(True)

    # darken the 3D panes
    if dark:
        pcolor = (0.1, 0.1, 0.1, 1)
        ax1.xaxis.set_pane_color(pcolor)
        ax1.yaxis.set_pane_color(pcolor)
        ax1.zaxis.set_pane_color(pcolor)

    if box_aspect is not None and hasattr(ax1, "set_box_aspect"):
        ax1.set_box_aspect(box_aspect)

    if cbar:
        # colorbar (match main function range + cmap)
        sm = cm.ScalarMappable(norm=mcolors.Normalize(vmin=-phase_max, vmax=phase_max), cmap="jet")
        sm.set_array([])
        fig.colorbar(
            sm,
            ax=ax1,
            orientation="vertical",
            shrink=0.7,
            aspect=25,
            pad=0.02,
            label="Radians",
        )

    frames = list(range(0, Nt, max(1, int(time_stride))))

    def _clear_contours(ax):
        for coll in list(ax.collections):
            coll.remove()

    def _style_3d(ax):
        ax.set_xlim3d(0, 1)
        ax.set_ylim3d(0, 1)
        ax.set_zlim3d(-Nmax * pspace_factor, Nmax * pspace_factor)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        if label:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

    contour_args = dict(
        zdir="z",
        alpha=1.0 if Nz == 2 else 0.85,
        cmap="jet",
        antialiased=False,
    )

    if title1 is not None:
        ax1.set_title(title1, y=0.93)
    _style_3d(ax1)

    def _update(frame_idx):
        ti = frames[frame_idx]

        _clear_contours(ax1)

        for z in range(Nz):
            slc = level_ofs[z] + np.clip(phase1[ti, ..., z], -phase_max, phase_max)
            slc[~mask[..., z]] = np.nan
            ax1.contourf(
                X,
                Y,
                slc,
                levels=level_ofs[z] + levels,
                **contour_args,
            )

        _style_3d(ax1)
        return []  # blit=False

    ani = FuncAnimation(
        fig, _update, frames=len(frames), repeat=True, cache_frame_data=False, blit=False
    )
    update_func = lambda _i, _n: progress_bar.update(1)
    with tqdm(total=len(frames), desc="Saving gif") as progress_bar:
        ani.save(out_path, writer=writer, dpi=dpi, progress_callback=update_func, fps=fps)

    return ani
