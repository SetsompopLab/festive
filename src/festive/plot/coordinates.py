"""
Plotting functions related to the coordinate system of the scan.
"""

from __future__ import annotations

from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, Polygon
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.figure import Figure

from festive.dataloader.psdconfig import PSDHeader, PSDHeaderFestive


def plot_scan_coordinates(
    coords: torch.Tensor,
    header: Union[PSDHeaderFestive, PSDHeader],
    plot_dummy_head: bool = True,
    ortho: bool = True,
    show_logicals: bool = True,
    show: bool = False,
    title: str = "Slice Orientation",
) -> Figure:
    """
    Makes a 3D plot of scan coordinates for reference.

    Parameters
    ----------
    coords: torch.Tensor
        Shape (Nslcx, Nslcy, Nslice, 3). Coordinates of the acquired slices, where "Nslcx" and "Nslcy" are the in-plane dimensions, and "Nslice" is the slice dimension.
        Coordinates are already in the RAS coordinate system.
    header: PSDHeaderFestive
        Header of the spiral scan. Just for reference.
    plot_dummy_head: bool
        Whether to plot the dummy head. If true, plots a roughly geometric dummy head. Model as:
            - a sphere with radius and center below
            - two eyes, with radius and center below. the left eye should be red.
    ortho: bool
        If False, single 3D plot. If True, 2x2 orthographic layout:
            top-left 3D; top-right Axial; bottom-left Sagittal; bottom-right Coronal.
    show_logicals: bool
        If True, plot logical in-plane / slice axes (RO / PH / SL) originating at the
        center of the top (+SL) slice, using the same colors as the RAS axes.

    NOTE
    - Coordinate system is RAS. so +x = right, +y = anterior (front), +z = superior (top of head).
    - 3D plot should have the +z axis pointing up and the +y axis going to the left, so +x axis is pointing out of screen, but slightly to the right so all 3 axes are in view.
    - Plot +X, +Y, and +Z unit vectors as arrows, with labels:
        - +X: "+X (R)"
        - +Y: "+Y (A)"
        - +Z: "+Z (S)"
    - Plot the principle planes (XY plane, XZ plane, YZ plane) as grey surfaces with alpha = 0.2.
    - if plot_dummy_head is True, plot the dummy head as a sphere and two eyes as spheres at this point with alpha 0.5. feel free to adjust the head geometry so it feels more realistic.
    - then, plot the scan coordinates as surfaces, looping over slice, with color coding as a gradient in red to orange. alpha = 0.8.
    - Ortho 2D conventions:
        Axial (top): +X right, +Y up.
        Sagittal (from left): +Y left, +Z up  (plot u=-Y, v=Z).
        Coronal (from back): +X right, +Z up.
    - If show_logicals, also plot:
        - Log. +X (RO), Log. +Y (PH), Log. +Z (SL) from the top-slice center.

    Returns
    -------
    Figure
        The figure containing the plot.
    """

    # convert coords [m] -> [mm] for ease
    coords_mm = coords.detach().cpu().float() * 1000.0
    x = coords_mm[..., 0]
    y = coords_mm[..., 1]
    z = coords_mm[..., 2]
    Nslc = coords_mm.shape[2]

    # logical unit vectors from the coords grid (RO / PH / SL)
    Nx, Ny, Nz = coords_mm.shape[:3]
    c_mm = coords_mm.numpy()
    inplane_xhat = c_mm[Nx - 1, Ny // 2, Nz // 2, :] - c_mm[Nx // 2, Ny // 2, Nz // 2, :]
    inplane_xhat = inplane_xhat / (np.linalg.norm(inplane_xhat) + 1e-12)
    inplane_yhat = c_mm[Nx // 2, Ny - 1, Nz // 2, :] - c_mm[Nx // 2, Ny // 2, Nz // 2, :]
    inplane_yhat = inplane_yhat / (np.linalg.norm(inplane_yhat) + 1e-12)

    if Nz == 1:
        inplane_zhat = np.cross(inplane_xhat, inplane_yhat)
    else:
        inplane_zhat = c_mm[Nx // 2, Ny // 2, Nz - 1, :] - c_mm[Nx // 2, Ny // 2, Nz // 2, :]
    inplane_zhat = inplane_zhat / (np.linalg.norm(inplane_zhat) + 1e-12)
    
    # "top" slice = farthest along +SL
    slc_centers = c_mm[Nx // 2, Ny // 2, :]  # (Nz, 3)
    top_i = int(np.argmax(slc_centers @ inplane_zhat))
    logical_origin = np.mean(slc_centers, axis=0)

    # for dummy head
    HEAD_RADIUS = 78.0  # [mm]
    EYE_RADIUS = 10.0  # [mm]
    HEAD_CENTER = torch.tensor([0.0, 0.0, 10.0])  # [mm]
    EYEL_CENTER = torch.tensor([-30.0, 53.0, 40.0])  # [mm]
    EYER_CENTER = torch.tensor([30.0, 53.0, 40.0])  # [mm]
    # nose: triangle tip pointing anterior (+Y); base near face
    NOSE_TIP = np.array([0.0, 72.0, 18.0])  # [mm]
    NOSE_BASE_L = np.array([-12.0, 58.0, 28.0])  # [mm]
    NOSE_BASE_R = np.array([12.0, 58.0, 28.0])  # [mm]
    # mouth: light smile arc below nose
    MOUTH_CENTER = np.array([0.0, 62.0, -5.0])  # [mm]
    MOUTH_WIDTH = 28.0  # [mm]
    MOUTH_DROP = 10.0  # [mm] how much the smile curves down at center

    head_c = HEAD_CENTER.numpy().astype(float)
    head_r = float(HEAD_RADIUS)
    eyel_c = EYEL_CENTER.numpy().astype(float)
    eyer_c = EYER_CENTER.numpy().astype(float)

    # mouth curve in 3D (shared by 3D / 2D)
    t_mouth = np.linspace(-1.0, 1.0, 60)
    mouth_xyz = np.stack(
        [
            MOUTH_CENTER[0] + MOUTH_WIDTH * t_mouth,
            np.full_like(t_mouth, MOUTH_CENTER[1]),
            MOUTH_CENTER[2] - MOUTH_DROP * (1.0 - t_mouth**2),
        ],
        axis=1,
    )

    def _sphere_mesh(center: torch.Tensor, radius: float, n: int = 40):
        u = np.linspace(0.0, 2.0 * np.pi, n)
        v = np.linspace(0.0, np.pi, n)
        uu, vv = np.meshgrid(u, v)
        xs = center[0].item() + radius * np.cos(uu) * np.sin(vv)
        ys = center[1].item() + radius * np.sin(uu) * np.sin(vv)
        zs = center[2].item() + radius * np.cos(vv)
        return xs, ys, zs

    def _slice_normal(xi: np.ndarray, yi: np.ndarray, zi: np.ndarray) -> np.ndarray:
        # use corner triangle to get plane normal
        p0 = np.array([xi[0, 0], yi[0, 0], zi[0, 0]], dtype=float)
        p1 = np.array([xi[-1, 0], yi[-1, 0], zi[-1, 0]], dtype=float)
        p2 = np.array([xi[0, -1], yi[0, -1], zi[0, -1]], dtype=float)
        n = np.cross(p1 - p0, p2 - p0)
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-12:
            return np.array([0.0, 0.0, 1.0])
        return n / n_norm

    def _plane_sphere_circle(
        point: np.ndarray,
        normal: np.ndarray,
        center: np.ndarray,
        radius: float,
        npts: int = 160,
    ):
        """Return (N, 3) circle of plane ∩ sphere, or None if no intersection."""
        n = normal / (np.linalg.norm(normal) + 1e-12)
        dist = float(np.dot(n, center - point))  # signed dist center -> plane
        if abs(dist) >= radius - 1e-6:
            return None
        r_circ = float(np.sqrt(max(radius**2 - dist**2, 0.0)))
        circ_c = center - dist * n
        tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, tmp)
        u /= np.linalg.norm(u) + 1e-12
        v = np.cross(n, u)
        th = np.linspace(0.0, 2.0 * np.pi, npts)
        return circ_c[None, :] + r_circ * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)

    def _fov_outline(xi: np.ndarray, yi: np.ndarray, zi: np.ndarray):
        """Closed FOV boundary from slice grid corners."""
        corners = np.array(
            [
                [xi[0, 0], yi[0, 0], zi[0, 0]],
                [xi[-1, 0], yi[-1, 0], zi[-1, 0]],
                [xi[-1, -1], yi[-1, -1], zi[-1, -1]],
                [xi[0, -1], yi[0, -1], zi[0, -1]],
                [xi[0, 0], yi[0, 0], zi[0, 0]],
            ],
            dtype=float,
        )
        return corners

    def _project_xy(pts: np.ndarray, view: str) -> np.ndarray:
        """Project (..., 3) RAS points to 2D panel coordinates for a given ortho view."""
        px, py, pz = pts[..., 0], pts[..., 1], pts[..., 2]
        if view == "axial":
            # from top: +X right, +Y up
            return np.stack([px, py], axis=-1)
        if view == "sagittal":
            # from left (-X): +Y left, +Z up  → u = -Y, v = Z
            return np.stack([-py, pz], axis=-1)
        if view == "coronal":
            # from back (-Y): +X right, +Z up
            return np.stack([px, pz], axis=-1)
        raise ValueError(f"Unknown view: {view}")

    # plot extent from head + coords
    lim = max(
        HEAD_RADIUS + abs(HEAD_CENTER).max().item(),
        float(coords_mm.abs().max().item()),
        120.0,
    )
    lim = 1.15 * lim

    step = max(1, min(x.shape[0], x.shape[1]) // 40)
    slice_colors = []
    slice_outlines = []
    slice_grids = []
    for i in range(Nslc):
        t = 0.0 if Nslc == 1 else i / (Nslc - 1)
        slice_colors.append((1.0, 0.55 * t, 0.0))
        xi = x[::step, ::step, i].numpy()
        yi = y[::step, ::step, i].numpy()
        zi = z[::step, ::step, i].numpy()
        slice_grids.append((xi, yi, zi))
        slice_outlines.append(_fov_outline(xi, yi, zi))

    def _draw_3d(ax):
        if plot_dummy_head:
            hx, hy, hz = _sphere_mesh(HEAD_CENTER, HEAD_RADIUS, n=36)
            ax.plot_surface(hx, hy, hz, color="#c9a87c", alpha=0.18, shade=True, linewidth=0)
            ax.plot_wireframe(hx, hy, hz, color="#8a6a44", alpha=0.35, linewidth=0.4, rstride=4, cstride=4)
            elx, ely, elz = _sphere_mesh(EYEL_CENTER, EYE_RADIUS, n=20)
            erx, ery, erz = _sphere_mesh(EYER_CENTER, EYE_RADIUS, n=20)
            ax.plot_surface(elx, ely, elz, color="#2c3e50", alpha=0.65, shade=True, linewidth=0)
            ax.plot_surface(erx, ery, erz, color="#e74c3c", alpha=0.65, shade=True, linewidth=0)

            nose = np.vstack([NOSE_TIP, NOSE_BASE_L, NOSE_BASE_R, NOSE_TIP])
            ax.plot_trisurf(
                [NOSE_TIP[0], NOSE_BASE_L[0], NOSE_BASE_R[0]],
                [NOSE_TIP[1], NOSE_BASE_L[1], NOSE_BASE_R[1]],
                [NOSE_TIP[2], NOSE_BASE_L[2], NOSE_BASE_R[2]],
                color="#c0392b",
                alpha=0.75,
                shade=False,
                linewidth=0,
            )
            ax.plot(nose[:, 0], nose[:, 1], nose[:, 2], color="#922b21", linewidth=1.5, alpha=0.9)
            ax.plot(mouth_xyz[:, 0], mouth_xyz[:, 1], mouth_xyz[:, 2], color="#5d4e37", linewidth=2.5, alpha=0.85)

        for i in range(Nslc):
            color = slice_colors[i]
            xi, yi, zi = slice_grids[i]
            outline = slice_outlines[i]
            normal = _slice_normal(xi, yi, zi)
            ax.plot(outline[:, 0], outline[:, 1], outline[:, 2], color=color, linewidth=2.0, alpha=0.95)

            if plot_dummy_head:
                d2 = (xi - head_c[0]) ** 2 + (yi - head_c[1]) ** 2 + (zi - head_c[2]) ** 2
                inside = d2 <= head_r**2
                xo, yo, zo = xi.astype(float).copy(), yi.astype(float).copy(), zi.astype(float).copy()
                xin, yin, zin = xo.copy(), yo.copy(), zo.copy()
                xo[inside] = np.nan
                yo[inside] = np.nan
                zo[inside] = np.nan
                xin[~inside] = np.nan
                yin[~inside] = np.nan
                zin[~inside] = np.nan
                if np.isfinite(xo).any():
                    ax.plot_surface(xo, yo, zo, color=color, alpha=0.55, shade=False, linewidth=0)
                if np.isfinite(xin).any():
                    ax.plot_surface(xin, yin, zin, color=color, alpha=0.75, shade=False, linewidth=0)
                circ = _plane_sphere_circle(
                    point=np.array(
                        [
                            xi[xi.shape[0] // 2, xi.shape[1] // 2],
                            yi[xi.shape[0] // 2, xi.shape[1] // 2],
                            zi[xi.shape[0] // 2, xi.shape[1] // 2],
                        ],
                        dtype=float,
                    ),
                    normal=normal,
                    center=head_c,
                    radius=head_r,
                )
                if circ is not None:
                    ax.plot(circ[:, 0], circ[:, 1], circ[:, 2], color="white", linewidth=5.5, alpha=0.55)
                    ax.plot(circ[:, 0], circ[:, 1], circ[:, 2], color=color, linewidth=2.8, alpha=1.0)
            else:
                ax.plot_surface(xi, yi, zi, color=color, alpha=0.7, shade=False, linewidth=0)

        arrow_len = 1.1 * lim
        origin = np.zeros(3)
        axes_info = [
            ((arrow_len, 0.0, 0.0), "+X (R)", "#c0392b"),
            ((0.0, arrow_len, 0.0), "+Y (A)", "#27ae60"),
            ((0.0, 0.0, arrow_len), "+Z (S)", "#2980b9"),
        ]
        for vec, label, color in axes_info:
            ax.quiver(*origin, *vec, color=color, arrow_length_ratio=0.12, linewidth=2.5)
            ax.text(
                1.15 * vec[0],
                1.25 * vec[1],
                1.08 * vec[2],
                label,
                color=color,
                fontsize=11,
                fontweight="bold",
            )

        if show_logicals:
            log_len = 0.55 * lim
            logical_axes = [
                (inplane_xhat, "Log. +X (RO)", "#c0392b"),
                (inplane_yhat, "Log. +Y (PH)", "#27ae60"),
                (inplane_zhat, "Log. +Z (SL)", "#2980b9"),
            ]
            for hat, label, color in logical_axes:
                vec = log_len * hat
                ax.quiver(
                    *logical_origin, *vec,
                    color=color, arrow_length_ratio=0.15, linewidth=2.8,
                )
                tip = logical_origin + 1.12 * vec
                ax.text(
                    tip[0], tip[1], tip[2],
                    label, color=color, fontsize=10, fontweight="bold",
                )

        ax.view_init(elev=18, azim=148)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("X [mm] (R+)")
        ax.set_ylabel("Y [mm] (A+)")
        ax.set_zlabel("Z [mm] (S+)")
        ax.set_title(
            f"{title}\n"
            f"base_plane={header.base_plane}, Nslc={Nslc}, "
            f"rot={tuple(header.coord.rotations)}, isopos={tuple(header.coord.isopos)}"
        )

    def _draw_2d(ax, view: str):
        view_titles = {
            "axial": "Axial (from top)\n+X → right, +Y → up",
            "sagittal": "Sagittal (from left)\n+Y → left, +Z → up",
            "coronal": "Coronal (from back)\n+X → right, +Z → up",
        }
        axis_labels = {
            "axial": ("X [mm] (R+)", "Y [mm] (A+)"),
            "sagittal": ("−Y [mm] (A+ left)", "Z [mm] (S+)"),
            "coronal": ("X [mm] (R+)", "Z [mm] (S+)"),
        }

        if plot_dummy_head:
            hc2 = _project_xy(head_c[None, :], view)[0]
            ax.add_patch(
                Circle(hc2, head_r, facecolor="#c9a87c", edgecolor="#8a6a44", alpha=0.35, linewidth=1.2, zorder=1)
            )
            for ec, ecol in [(eyel_c, "#2c3e50"), (eyer_c, "#e74c3c")]:
                ax.add_patch(
                    Circle(
                        _project_xy(ec[None, :], view)[0],
                        EYE_RADIUS,
                        facecolor=ecol,
                        edgecolor="none",
                        alpha=0.85,
                        zorder=3,
                    )
                )
            nose2 = _project_xy(np.vstack([NOSE_TIP, NOSE_BASE_L, NOSE_BASE_R]), view)
            ax.add_patch(
                Polygon(nose2, closed=True, facecolor="#c0392b", edgecolor="#922b21", alpha=0.8, linewidth=1.0, zorder=3)
            )
            mouth2 = _project_xy(mouth_xyz, view)
            ax.plot(mouth2[:, 0], mouth2[:, 1], color="#5d4e37", linewidth=2.2, alpha=0.9, zorder=3)

        for i in range(Nslc):
            color = slice_colors[i]
            outline2 = _project_xy(slice_outlines[i], view)
            ax.add_patch(
                Polygon(
                    outline2[:-1],
                    closed=True,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.35,
                    linewidth=1.8,
                    zorder=2,
                )
            )

        # 2D axis cues at origin
        a = 0.35 * lim
        if view == "axial":
            ax.annotate("", xy=(a, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8))
            ax.annotate("", xy=(0, a), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.8))
            ax.text(a * 1.08, 0, "+X (R)", color="#c0392b", fontsize=9, fontweight="bold")
            ax.text(0, a * 1.08, "+Y (A)", color="#27ae60", fontsize=9, fontweight="bold")
        elif view == "sagittal":
            # u=-Y so +Y arrow points left (negative u)
            ax.annotate("", xy=(-a, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.8))
            ax.annotate("", xy=(0, a), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#2980b9", lw=1.8))
            ax.text(-a * 1.2, 0, "+Y (A)", color="#27ae60", fontsize=9, fontweight="bold", ha="right")
            ax.text(0, a * 1.08, "+Z (S)", color="#2980b9", fontsize=9, fontweight="bold")
        else:  # coronal
            ax.annotate("", xy=(a, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8))
            ax.annotate("", xy=(0, a), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#2980b9", lw=1.8))
            ax.text(a * 1.08, 0, "+X (R)", color="#c0392b", fontsize=9, fontweight="bold")
            ax.text(0, a * 1.08, "+Z (S)", color="#2980b9", fontsize=9, fontweight="bold")

        if show_logicals:
            log_len = 0.45 * lim
            o2 = _project_xy(logical_origin[None, :], view)[0]
            logical_axes = [
                (inplane_xhat, "Log. +X (RO)", "#c0392b"),
                (inplane_yhat, "Log. +Y (PH)", "#27ae60"),
                (inplane_zhat, "Log. +Z (SL)", "#2980b9"),
            ]
            for hat, label, color in logical_axes:
                tip3 = logical_origin + log_len * hat
                t2 = _project_xy(tip3[None, :], view)[0]
                d2 = t2 - o2
                if np.linalg.norm(d2) < 1e-3 * lim:
                    continue  # arrow nearly out-of-plane in this view
                ax.annotate(
                    "",
                    xy=t2,
                    xytext=o2,
                    arrowprops=dict(arrowstyle="->", color=color, lw=2.0),
                    zorder=5,
                )
                ax.text(
                    o2[0] + 1.12 * d2[0],
                    o2[1] + 1.12 * d2[1],
                    label,
                    color=color,
                    fontsize=8,
                    fontweight="bold",
                    zorder=5,
                )

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel(axis_labels[view][0])
        ax.set_ylabel(axis_labels[view][1])
        ax.set_title(view_titles[view])

    if not ortho:
        fig = plt.figure(figsize=(10, 9))
        ax = fig.add_subplot(111, projection="3d")
        _draw_3d(ax)
    else:
        fig = plt.figure(figsize=(14, 12))
        ax3d = fig.add_subplot(221, projection="3d")
        ax_ax = fig.add_subplot(222)
        ax_sag = fig.add_subplot(223)
        ax_cor = fig.add_subplot(224)
        _draw_3d(ax3d)
        _draw_2d(ax_ax, "axial")
        _draw_2d(ax_sag, "sagittal")
        _draw_2d(ax_cor, "coronal")
        fig.suptitle(
            f"{title}  |  base_plane={header.base_plane}, Nslc={Nslc}, "
            f"rot={tuple(header.coord.rotations)}, isopos={tuple(header.coord.isopos)}",
            fontsize=11,
        )

    plt.tight_layout()
    if show:
        plt.show()
    return fig
