"""
Functions for creating coordinate system of scan, as well as viewing reconstructions with desired orientations.
"""

from typing import Tuple, Optional

import numpy as np
import torch
from loguru import logger
from mr_util.utils import gen_grd, rotation_matrix_3d

from .psdconfig import PSDHeader, ScanDir, ScanPlane


def get_imaging_coordinates(header: PSDHeader, im_size: Tuple[int, int], fov_shifts: Optional[Tuple[float, float]] = None) -> torch.Tensor:
    """
    Get the imaging coordinates from the header for 2D acquisition. Assumes fov the same in in-plane dimensions.

    Parameters
    ----------
    header : PSDHeader
        The header containing the coordinate information.
    im_size : Tuple[int, int]
        In-plane size of the image in pixels (width, height).
    fov_shifts : Optional[Tuple[int, int]], optional
        FOV shifts in mm, by default None
    Returns
    -------
    torch.Tensor
        Return as a (Nro, Npe, Nslc, 3) array in the true coordinate system,
        Scaled in meters [m].
    """

    # scale [mm] --> [m]
    slcpos = [x / 1000 for x in header.coord.slcpos]
    ofs = [i / 1000 for i in header.coord.isopos]
    is_oblique = (header.base_plane == ScanPlane.OBLIQUE.value)
    fov_x = header.coord.fov[0] / 1000
    fov_y = header.coord.fov[1] / 1000
    Nslc = int(header.Nslc)

    # base in-plane coordinates
    coords = gen_grd(im_size, fovs=(fov_x, fov_y))

    # normal vectors
    # norm_slc = torch.tensor(header.coord.slcnormal, device=coords.device, dtype=coords.dtype)
    norm_fovs_lr = torch.tensor([1.0, 0.0, 0.0], device=coords.device, dtype=coords.dtype)
    norm_fovs_ud = torch.tensor([0.0, 1.0, 0.0], device=coords.device, dtype=coords.dtype)
    norm_slc = torch.tensor([0.0, 0.0, 1.0], device=coords.device, dtype=coords.dtype)

    # dummy slice dimension
    coords = coords[:, :, None, :].repeat(1, 1, Nslc, 1)
    coords = torch.concatenate([coords, coords[..., 0:1] * 0], dim=-1)

    # logical rotation to coordinate system for the base plane
    rot_logical = logical_rotation_matrix(header).to(coords.device).to(coords.dtype)
    coords = coords @ rot_logical
    norm_slc = norm_slc @ rot_logical
    norm_fovs_lr = norm_fovs_lr @ rot_logical
    norm_fovs_ud = norm_fovs_ud @ rot_logical

    # oblique rotation
    obl_rots = torch.tensor(header.coord.rotations, device=coords.device, dtype=coords.dtype)
    if obl_rots.abs().sum() > 0:
        # deg --> rad
        rot_obl = rotation_matrix_3d(obl_rots * np.pi / 180.0, header.coord.rot_order).T.to(coords.device).to(coords.dtype)
        coords = coords @ rot_obl
        norm_slc = norm_slc @ rot_obl
        norm_fovs_lr = norm_fovs_lr @ rot_obl
        norm_fovs_ud = norm_fovs_ud @ rot_obl

    # add slice positions
    for i in range(Nslc):
        coords[..., i, :] += slcpos[i] * norm_slc
    
    # add fov shifts
    if fov_shifts is not None and (abs(fov_shifts[0]) > 1e-3 or abs(fov_shifts[1]) > 1e-3):
        fshifts = orient_image_shifts(fov_shifts, header)
        coords -= norm_fovs_lr * fshifts[0] / 1000
        coords -= norm_fovs_ud * fshifts[1] / 1000

    # offsets
    for d in range(3):
        coords[..., d] += ofs[d]

    return coords


def logical_to_physical_tensor(x: torch.Tensor, header: PSDHeader) -> torch.Tensor:
    """
    Convert a logical 3D tensor to true coordinate system.

    Logical has: [Read, Phase, Slice] as the axes in the "3" dimension.
    Physical has [x, y, z] in "RAS" coordinates.

    Parameters:
    ----------
    x : torch.Tensor
        The gradient/coords/trj tensor to be converted, shape (..., 3)
    header : PSDHeader
        The header containing the rotation information.

    Returns:
    ----------
    torch.Tensor
        The gradient tensor in true coordinate system, shape (..., 3)
    """
    if x.shape[-1] == 2:
        x = torch.cat([x, torch.zeros_like(x[..., 0:1])], dim=-1) # pad

    # apply logical rotation
    x_ras = x @ logical_rotation_matrix(header).to(x.device).to(x.dtype)

    # apply oblique rotation
    obl_rots = torch.tensor(header.coord.rotations, device=x.device, dtype=x.dtype)
    if obl_rots.abs().sum() > 0:
        x_ras = x_ras @ rotation_matrix_3d(obl_rots * np.pi / 180.0, rot_order=header.coord.rot_order).T
    
    return x_ras

def physical_to_logical_tensor(x_ras: torch.Tensor, header: PSDHeader) -> torch.Tensor:
    """
    Convert a physical 3D tensor to logical coordinate system.

    Physical has [x, y, z] in "RAS" coordinates.
    Logical has: [Read, Phase, Slice] as the axes in the "3" dimension.

    Adjoint operator of `logical_to_physical_tensor()`.

    Parameters:
    ----------
    x_ras : torch.Tensor
        The gradient tensor in true coordinate system, shape (..., 3)
    header : PSDHeader
        The header containing the rotation information.

    Returns:
    ----------
    torch.Tensor
        The gradient tensor in logical coordinate system, shape (..., 3)
    """
    if x_ras.shape[-1] == 2:
        x_ras = torch.cat([x_ras, torch.zeros_like(x_ras[..., 0:1])], dim=-1) # pad
    
    # undo rotation
    obl_rots = torch.tensor(header.coord.rotations, device=x_ras.device, dtype=x_ras.dtype)
    if obl_rots.abs().sum() > 0:
        x_ras = x_ras @ rotation_matrix_3d(obl_rots * np.pi / 180.0, rot_order=header.coord.rot_order)

    # undo logical rotation
    x = x_ras @ logical_rotation_matrix(header).to(x_ras.device).to(x_ras.dtype).T

    return x


def flip_image_logical(x: torch.Tensor, header: PSDHeader) -> torch.Tensor:
    """
    Flip image according to the logical scan orientation

    Parameters
    ----------
    x : torch.Tensor
        The image tensor to be rotated, shape (..., X, Y, Z)
    header : PSDHeader
        The header containing the rotation information.

    Returns
    -------
    torch.Tensor
        The image with proper flips.
    """

    x_log = header.coord.freq_dir
    y_log = header.coord.phase_dir
    z_log = header.coord.slice_dir
    log_dirs = [z_log, y_log, x_log]
    flip_dims = []
    for d in range(3):
        if "-" in log_dirs[d]:
            flip_dims.append(-(d+1))

    if len(flip_dims) > 0:
        x = x.flip(dims=tuple(flip_dims)).clone()

    return x


def orient_image_inplane(x: torch.Tensor, header: PSDHeader) -> torch.Tensor:
    """
    Orient an image with the logical scan orientation
    For viewing ax, sag, cor in their respective prescriptions correctly.

    Parameters
    ----------
    x : torch.Tensor
        The image tensor to be rotated, shape (..., Read, Phase, Slice)
    header : PSDHeader
        The header containing the rotation information.

    Returns
    -------
    torch.Tensor
        The image with proper scan orientation viewed in-plane.
    """

    assert x.ndim >= 3, "Expect at least 3D image for permuting dimensions..."

    # flip
    x = flip_image_logical(x, header)

    # permute in-plane dimensions
    ax_permute = (header.base_plane == ScanPlane.AXIAL.value) and (
        header.coord.freq_dir in [ScanDir.P.value, ScanDir.A.value]
    )
    sag_permute = (header.base_plane == ScanPlane.SAGITTAL.value) and (
        header.coord.freq_dir in [ScanDir.I.value, ScanDir.S.value]
    )
    cor_permute = (header.base_plane == ScanPlane.CORONAL.value) and (
        header.coord.freq_dir in [ScanDir.I.value, ScanDir.S.value]
    )
    if ax_permute or sag_permute or cor_permute:
        x = x.moveaxis(-3, -2)

    return x


def orient_image_shifts(shifts: Tuple[float, float], header: PSDHeader) -> Tuple[float, float]:
    """
    Transform shifts in actual in-plane dimensions, to shifts in logical in-plane dimensions.

    Parameters
    ----------
    shifts : Tuple[float, float]
        Shifts in actual in-plane dimensions in mm.
    header : PSDHeader
        The header containing the rotation information.

    Returns
    -------
    Tuple[float, float]
        Shifts in logical in-plane dimensions in mm.
    """

    shift_x = float(shifts[0]) or 0.0
    shift_y = float(shifts[1]) or 0.0

    base_plane = header.base_plane
    if base_plane == "":
        base_plane = header.plane

    if not np.isclose(header.coord.inplane_rot, 0):
        rot_rad = np.deg2rad(header.coord.inplane_rot)
        shift_x_new = np.cos(rot_rad) * shift_x + np.sin(rot_rad) * shift_y
        shift_y_new = - np.sin(rot_rad) * shift_x + np.cos(rot_rad) * shift_y
        shifts = (float(shift_x_new), float(shift_y_new))
    
    if base_plane == ScanPlane.AXIAL.value:
        return shifts
    elif base_plane == ScanPlane.SAGITTAL.value:
        # NOTE: -90 degree rot about slice axis
        return (-shifts[1], shifts[0])
    elif base_plane == ScanPlane.CORONAL.value:
        # NOTE: 90 degree rot about slice axis
        return (shifts[1], -shifts[0])
    else:
        raise ValueError(f"Attempted FOV shift with an unknown base plane: {base_plane}")
    

def orient_image_logical(x: torch.Tensor, header: PSDHeader) -> torch.Tensor:
    """
    Orient an image with the logical scan orientation

    Parameters
    ----------
    x : torch.Tensor
        The image tensor to be rotated, shape (..., X, Y, Z)
    header : PSDHeader
        The header containing the rotation information.

    Returns
    -------
    torch.Tensor
        The image with proper scan orientation.
    """
    raise NotImplementedError("Need to validate this functions...")

    # flip
    x = flip_image_logical(x, header)

    # permute
    x_log = header.coord.freq_dir  # +x, -x, +y, -y, +z, -z
    y_log = header.coord.phase_dir  # ...
    z_log = header.coord.slice_dir  # ...
    log_dirs = [x_log, y_log, z_log]
    n_batch_dims = x.ndim - 3
    loc_permute_dims = []
    for d in range(3):
        if "x" in log_dirs[d]:
            loc_permute_dims.append(n_batch_dims)
        elif "y" in log_dirs[d]:
            loc_permute_dims.append(n_batch_dims + 1)
        elif "z" in log_dirs[d]:
            loc_permute_dims.append(n_batch_dims + 2)
    permute_dims = [d for d in range(n_batch_dims)] + np.argsort(
        np.array(loc_permute_dims)
    ).tolist()
    x = x.permute(permute_dims)

    return x


def logical_rotation_matrix(header: PSDHeader) -> torch.Tensor:
    """
    Get a 3x3 rotation matrix that rotates the logical gradient axes into RAS coordinates.

    Applies to (..., 3) coordinates, where the last dimension is [x, y, z], to transform
    logical grid to true coordinate system.
    """

    def rotation_row(s: str):
        sgn = 1 if "+" in s else -1
        if "x" in s:
            return [sgn, 0, 0]
        elif "y" in s:
            return [0, sgn, 0]
        elif "z" in s:
            return [0, 0, sgn]

    x_log = header.coord.freq_dir  # +x, -x, +y, -y, +z, -z
    y_log = header.coord.phase_dir  # ...
    z_log = header.coord.slice_dir  # ...

    rotation_matrix = []
    rotation_matrix.append(rotation_row(x_log))
    rotation_matrix.append(rotation_row(y_log))
    rotation_matrix.append(rotation_row(z_log))

    return torch.tensor(rotation_matrix)
