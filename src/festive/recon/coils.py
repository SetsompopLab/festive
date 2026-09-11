from typing import Literal, Optional
import torch
from einops import einsum
from loguru import logger

from ..utils import get_totorch

def whiten_data(noise_mat: torch.Tensor,
                *args):
    """
    Whiten data using calibration noisy data

    Args:
    -----
    noise_mat : torch.Tensor
        matrix with just noise, shape (C, ...)
    *args : list[torch.Tensor]
        additional tensors to whiten, shape (C, ...)

    Returns:
    --------
    psi_half_inv : torch.Tensor
        whitening matrix, shape (C, C)
    args : list[torch.Tensor]
        whitened tensors, shape (C, ...)
    """
    C = noise_mat.shape[0]
    noise_mat = noise_mat.reshape((C, -1))
    noise_mat -= noise_mat.mean(dim=-1, keepdim=True)
    cov_mat = (noise_mat @ noise_mat.H)
    cov_mat /= noise_mat.abs().max()
    vals, vecs = torch.linalg.eigh(cov_mat)
    psi_half_inv = (vecs * (vals ** (-0.5))) @ vecs.H
    
    whitened = []
    for arg in args:
        arg_whitened = einsum(arg, psi_half_inv, 'C ..., Co C -> Co ...')
        whitened.append(arg_whitened)

    if len(whitened) == 0:
        return psi_half_inv

    else:
        return [psi_half_inv] + whitened


def acs_from_ksp(ksp_cart: torch.Tensor, Nacs: int, ndim: Literal[2, 3]) -> torch.Tensor:
    """
    Given kspace data in cartesian coordinates, extract the ACS region.

    Parameters
    ---------
    ksp_cart: array
        Kspace data in cartesian coordinates, with shape (..., Nc, *im_size)
    Nacs: int
        Size of ACS region
    ndim: int
        Number of spatial dimensions of kspace data. Must be 2 or 3.

    Returns
    --------
    acs: array
        ACS region of kspace data with *im_size cropped to Nacs on each dim.
    """

    if ndim == 2:
        X, Y = ksp_cart.shape[-2:]

        acs = ksp_cart[
            ..., :, X // 2 - Nacs // 2 : X // 2 + (Nacs+1) // 2, Y // 2 - Nacs // 2 : Y // 2 + (Nacs+1) // 2
        ]

    elif ndim == 3:
        X, Y, Z = ksp_cart.shape[-3:]

        acs = ksp_cart[
            ...,
            :,
            X // 2 - Nacs // 2 : X // 2 + (Nacs+1) // 2,
            Y // 2 - Nacs // 2 : Y // 2 + (Nacs+1) // 2,
            Z // 2 - Nacs // 2 : Z // 2 + (Nacs+1) // 2,
        ]

    else:
        raise ValueError("Invalid ndim. Must be 2 or 3.")

    return acs


def compress_coils(basis_data: torch.Tensor, svd_thresh: float, *tensors, verbose: Optional[bool] = True):
    """
    Reduce coil dimension using SVD compression on basis_data.

    Parameters
    ---------
    basis_data: torch.tensor <complex>
        kspace data with shape (Nc, ...) which should be used for forming SVD basis
    svd_thresh: float
        Cutoff for SVD compression.
            If float, represents the energy threshold to retain.
            If int, represents the number of singular values to retain.
    *tensors: list
        Additional tensors which should be compressed using formed coil basis.
        All tensors must be in shape (Nc, ...)

    Returns
    --------
    coil_basis: torch.tensor <complex>
        Basis in shape (Nc, Nc_reduced)
    *tensors_reduced: List[torch.tensor]
        If tensors supplied, additionally returns unpacked list of tensors with coil compression applied
    """

    totorch = get_totorch(basis_data.device)
    Nc = basis_data.shape[0]

    basis_flat = basis_data.reshape(Nc, -1)
    u, s, _ = torch.linalg.svd(basis_flat, full_matrices=False)
    cmsm_percent = torch.cumsum(s, dim=0) / torch.sum(s)

    # set kernel SVD rank
    try:
        if isinstance(svd_thresh, float):
            if svd_thresh == 1.0:
                Nc_reduced = len(s)
            else:
                Nc_reduced = torch.argwhere(cmsm_percent >= svd_thresh)[0, 0].item()
        elif isinstance(svd_thresh, int):
            Nc_reduced = min(svd_thresh, len(s))

        # ensure L is at least 1
        Nc_reduced = max(1, Nc_reduced)

        logger.info(
            f"Reduced Coil Size via SVD from {Nc} to {Nc_reduced}, retaining {cmsm_percent[Nc_reduced-1]*100:0.3f}% energy.",
            disable=not verbose,
        )
    except:
        logger.warning(
            f"Coil compression threshold too close to 1. using all coils in svd basis.",
            disable=not verbose,
        )
        Nc_reduced = Nc

    coil_basis = totorch(u[:, :Nc_reduced])  # * (s[None, :Nc_reduced] ** 0.5))

    # pre-conjugate coil basis
    if torch.is_complex(basis_data):
        coil_basis.imag *= -1

    svd_tensors = []

    for tensor in tensors:

        svd_tensors.append(einsum(tensor, coil_basis.to(tensor.device), "Nc ..., Nc Nc_red -> Nc_red ..."))

    if len(svd_tensors) > 0:
        return coil_basis, *svd_tensors
    else:
        return coil_basis
