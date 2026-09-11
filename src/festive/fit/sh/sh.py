"""
Various transforms that are useful for moving between types of information.
All implemented in torch.
"""

from time import perf_counter
from typing import Literal, Optional, Sequence

import numpy as np
import torch
from einops import einsum, rearrange
from jaxtyping import Float
from loguru import logger
from tqdm import tqdm

from mr_util.utils import spatial_filter

from ...decomps import spatiotemporal_decomposition
from ...utils import batch_iterator, get_totorch
from .consts import (
    MAX_ORDER,
    MAX_SH_COEFFICIENT_INDEX,
    SH_2D_COEFFICIENT_INDICES,
    SH_BASES_FUNCTIONS,
)

def form_spherical_bases(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    order: int = 3,
    coeff_inds: Optional[Sequence] = None,
) -> torch.Tensor:
    """
    Given arrays of coordinates x,y,z: generate all spherical bases for coordinates

    Parameters
    ----------
    x, y, z : arrays
        x, y, and z coordinates of arbitrary shape (in units of meters)
    order : int, optional
        Maximum order of spherical harmonics to generate, by default 3
        Can go up to 5th order (36 coefficients)
    coeff_inds : list, optional
        If provided, overrides order and instead returns only the bases
        corresponding to the indices in coeff_inds

    Returns
    -------
    bases : array
        Bases of shape (*input_shape, N) where N is the number of spherical harmonics
    """

    if coeff_inds is not None:
        assert all(
            [ci <= MAX_SH_COEFFICIENT_INDEX for ci in coeff_inds]
        ), "Invalid coefficient indices"
    else:
        assert order <= MAX_ORDER, "Only up to 5th order are supported"
        N = (order + 1) ** 2
        coeff_inds = np.arange(N)

    if isinstance(x, (float, int)):
        x = torch.tensor([x], dtype=torch.float32)
        y = torch.tensor([y], dtype=torch.float32)
        z = torch.tensor([z], dtype=torch.float32)

    assert x.shape == y.shape == z.shape, "Input arrays must have same shape"

    # precompute squared coordinates for a bit of speedup
    x2, y2, z2 = x ** 2, y ** 2, z ** 2

    # make bases functions
    bases = torch.zeros((*x.shape, len(coeff_inds)), dtype=x.dtype, device=x.device)
    for i, ci in enumerate(coeff_inds):
        bases[..., i] = SH_BASES_FUNCTIONS[ci](x, y, z, x2, y2, z2)

    return bases


def expand_sh_coeffs(
    coeffs: torch.Tensor,
    coords: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    weights: Optional[torch.Tensor] = None,
    verbose: bool = True,
):
    """
    Wrapper for generating spatial maps from spherical harmonic coefficients.

    Parameters
    ----------
    coeff : ndarray
        Coefficients. Expect (..., Ncoeff)
    mask : ndarray
        mask generated from Coil MPS. Expect im_shape
    coords : ndarray
        Image-domain coordinates of each voxel in m. Expect (*im_shape, d)
    device : torch.device, optional
        Device to run the calculations on, by default is the device of x.
    batch_size : int, optional
        Batch size for processing the maps, by default 64
    Weights: ndarray
        Weights for weighted least squares fitting. Expect *im_shape weights.
    order : int, optional
        Spherical harmonic order to use for fitting, by default 3.

    Returns
    -------
    x_sh : torch.Tensor
        Phase maps in spherical harmonics of shape (N, *im_shape)

    Outputs will be on the same device as the input device of x.
    """

    if device is None:
        device = coeffs.device
    output_dev = "cpu"

    to_dev = get_totorch(device)
    to_output = get_totorch(output_dev)

    # Validate inputs
    Ncoeff = coeffs.shape[-1]
    ndim = coords.ndim - 1
    batch_dims = coeffs.shape[:-1]
    im_size = coords.shape[:-1]
    is_batched = len(batch_dims) > 0
    if is_batched:
        coeffs = coeffs.reshape(-1, Ncoeff)
    else:
        coeffs = coeffs.unsqueeze(0)
    N = coeffs.shape[0]

    if mask is not None:
        assert mask.shape == im_size, "Mask must have same shape as image dimensions"
        mask = to_dev(mask)

    order = int(np.sqrt(Ncoeff) - 1)
    DSHT = DiscreteSphericalHarmonicTransform(
        to_dev(coords),
        ndim=ndim,
        default_mask=mask,
        lambda_reg=1e-15,
        subsample_factor=1,
        sh_order=order,
        weights=weights,
    )

    x_sh = torch.zeros((N, *im_size), device=output_dev)

    iterator, Niterator = batch_iterator(N, batch_size, return_len=True)
    for iL, iR in tqdm(
        iterator, total=Niterator, desc="SH fit calculations", leave=verbose, disable=not verbose
    ):
        # apply model
        x_sh[iL:iR] = to_output(DSHT.adjoint(to_dev(coeffs[iL:iR])))

    if is_batched:
        x_sh = x_sh.reshape((*batch_dims, *im_size))
    else:
        x_sh = x_sh[0]

    return x_sh


def _spatial_spherical_harmonic_fit(
    x: torch.Tensor,
    coords: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    weights: Optional[torch.Tensor] = None,
    order: int = 3,
    sh_inds: Optional[Sequence[int]] = None,
    verbose: bool = True,
):
    """
    Internal function for fitting spherical harmonic coefficients to phase maps.

    Parameters
    ----------
    x : ndarray
        Estimated (wrapped) maps. Expect (..., *im_shape)
    mask : ndarray
        mask generated from Coil MPS. Expect im_shape
    coords : ndarray
        Image-domain coordinates of each voxel in m. Expect (*im_shape, d)
    device : torch.device, optional
        Device to run the calculations on, by default is the device of x.
    batch_size : int, optional
        Batch size for processing the maps, by default 64
    Weights: ndarray
        Weights for weighted least squares fitting. Expect *im_shape weights.
    order : int, optional
        Spherical harmonic order to use for fitting, by default 3.
    sh_inds: int, optional
        Fits specific indices of spherical harmonics, if desired at all

    Returns
    -------
    coeffs_sh : torch.Tensor
        Spherical harmonic coefficients of shape (N, *im_shape, Nbases)
    x_sh : torch.Tensor
        Phase maps in spherical harmonics of shape (N, *im_shape)

    Outputs will be on the same device as the input device of x.
    """

    if device is None:
        device = x.device
    output_dev = x.device

    to_cpu = get_totorch("cpu")
    to_dev = get_totorch(device)
    to_output = get_totorch(output_dev)
    t_start = perf_counter()

    if verbose:
        logger.info(f"Running spherical harmonic fits for {x.shape[0]} inputs...")

    # Validate inputs
    ndim = coords.ndim - 1
    batch_dims = x.shape[:-ndim]
    im_size = x.shape[-ndim:]
    is_batched = len(batch_dims) > 0
    if is_batched:
        x = x.reshape(-1, *im_size)
    else:
        x = x.unsqueeze(0)

    N = x.shape[0]
    x = to_cpu(x)

    if mask is not None:
        assert mask.shape == im_size, "Mask must have same shape as image dimensions"
        mask = to_dev(mask)

    DSHT = DiscreteSphericalHarmonicTransform(
        to_dev(coords),
        ndim=ndim,
        default_mask=mask,
        lambda_reg=1e-12,
        subsample_factor=1,
        sh_order=order,
        sh_inds=sh_inds,
        weights=weights,
    )

    coeffs_sh = torch.zeros((N, DSHT.Nbases), device=output_dev)
    x_sh = torch.zeros((N, *im_size), device=output_dev)

    iterator, Niterator = batch_iterator(N, batch_size, return_len=True)
    for iL, iR in tqdm(
        iterator, total=Niterator, desc="SH fit calculations", leave=verbose, disable=not verbose
    ):

        # apply model
        coeffs_estimate = DSHT(to_dev(x[iL:iR]))
        sh_est = DSHT.adjoint(coeffs_estimate)

        coeffs_sh[iL:iR] = to_output(coeffs_estimate)
        x_sh[iL:iR] = to_output(sh_est)

    if is_batched:
        coeffs_sh = coeffs_sh.reshape((*batch_dims, DSHT.Nbases))
        x_sh = x_sh.reshape((*batch_dims, *im_size))
    else:
        coeffs_sh = coeffs_sh[0]
        x_sh = x_sh[0]

    if verbose:
        logger.info(f"Full SH Fitting took {perf_counter() - t_start} s.")

    return coeffs_sh, x_sh


def spatial_spherical_harmonic_fit(
    x: torch.Tensor,
    coords: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    weights: Optional[torch.Tensor] = None,
    order: int = 3,
    sh_inds: Optional[Sequence[int]] = None,
    rank: Optional[int] = None,
    lr_temporal_undersampling: int = 25,
    verbose: bool = True,
):
    """
    Wrapper for direct spherical harmonic fitting of phase maps.

    Parameters
    ----------
    x : ndarray
        Estimated (wrapped) maps. Expect (Nt, ..., *im_shape)
    mask : ndarray
        mask generated from Coil MPS. Expect im_shape
    coords : ndarray
        Image-domain coordinates of each voxel in m. Expect (*im_shape, d)
    device : torch.device, optional
        Device to run the calculations on, by default is the device of x.
    batch_size : int, optional
        Batch size for processing the maps, by default 64
    Weights: ndarray
        Weights for weighted least squares fitting. Expect *im_shape weights.
    rank: int, optional
        If provided, use a low-rank approximation to the spherical harmonic basis
    order : int, optional
        Spherical harmonic order to use for fitting, by default 3.
    sh_inds: int, optional
        Indices of SH coeffs to fit, if desired at all

    Returns
    -------
    coeffs_sh : torch.Tensor
        Spherical harmonic coefficients of shape (N, *im_shape, Nbases)
    x_sh : torch.Tensor
        Phase maps in spherical harmonics of shape (N, *im_shape)

    Outputs will be on the same device as the input device of x.
    """

    if rank is None:
        return _spatial_spherical_harmonic_fit(
            x=x,
            coords=coords,
            mask=mask,
            device=device,
            batch_size=batch_size,
            weights=weights,
            order=order,
            sh_inds=sh_inds,
            verbose=verbose,
        )

    # Low-rankify phase
    tb, sb = spatiotemporal_decomposition(
        x, 
        svd_thresh=rank,
        im_size=coords.shape[:-1],
        temporal_undersampling=lr_temporal_undersampling,
        verbose=verbose,
        svd_device=device,
        compute_device=device,
        shared_spatials=False,
        matrix_name="Phase for SH fit"
    )

    # Fit sh coeffs to spatial bases
    coeffs_sh_bases, x_sh_bases = _spatial_spherical_harmonic_fit(
        sb,
        coords=coords,
        mask=mask,
        batch_size=batch_size,
        weights=weights,
        order=order,
        sh_inds=sh_inds,
        verbose=verbose,
    )

    # Expand
    coeffs_sh = einsum(coeffs_sh_bases, tb, 'L B S, T B L -> T B S')
    x_sh = einsum(x_sh_bases, tb, 'L B ..., T B L -> T B ...')

    return coeffs_sh, x_sh


def spatial_spherical_harmonic_fit_highfreq_lowrank(
    x: torch.Tensor,
    coords: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    weights: Optional[torch.Tensor] = None,
    order: int = 3,
    lr_temporal_undersampling: int = 25,
    verbose: bool = True,
    rank: Optional[int] = None,
    rank_compress: Optional[int] = None,
    rank_compress_inds: Optional[Sequence[int]] = None,
    compressed_median_filt_size: Optional[int] = 120,
):
    """
    Wrapper for direct spherical harmonic fitting of phase maps.

    Parameters
    ----------
    x : ndarray
        Estimated (wrapped) maps. Expect (Nt, B, *im_shape)
        for this call.
    coords : ndarray
        Image-domain coordinates of each voxel in m. Expect (*im_shape, d)
    mask : ndarray
        mask generated from Coil MPS. Expect im_shape
    device : torch.device, optional
        Device to run the calculations on, by default is the device of x.
    batch_size : int, optional
        Batch size for processing the maps, by default 64
    weights: ndarray
        Weights for weighted least squares fitting. Expect *im_shape weights.
    order : int, optional
        Spherical harmonic order to use for fitting, by default 3.
    lr_temporal_undersampling: optional
        Subsample temporal dimension of x when computing low-rank basis, for speed.
        Subsample with ::M by factor of M
    rank: int, optional
        If provided, use a low-rank approximation to the spherical harmonic basis
    rank_compress: int, optional
        Additionally compress `rank_compress_inds` to this rank for further compression
    rank_compress_inds: int, optional
        Inds to do further rank compression to, if desired at all
    compressed_median_filt_size: int, 120 by default
        median filter along time for the coefficients before expanding back to phasemaps.
    
    Returns
    -------
    coeffs_sh : torch.Tensor
        Spherical harmonic coefficients of shape (Nt, Npe, Nbases)
    x_sh : torch.Tensor
        Phase maps in spherical harmonics of shape (Nt, Npe, *im_shape)

    Outputs will be on the same device as the input device of x.
    """
    
    if rank_compress is None:
        # trivial case without any rank compression
        return spatial_spherical_harmonic_fit(
            x=x, 
            coords=coords,
            mask=mask,
            device=device,
            batch_size=batch_size,
            weights=weights,
            order=order,
            rank=rank,
            lr_temporal_undersampling=lr_temporal_undersampling,
            verbose=verbose,
        )
    
    # first, fit the compressed inds 
    total_inds = torch.arange((order+1)**2).long().cpu()
    if rank_compress_inds is None:
        logger.warning("No rank_compress_inds provided, will fit all SH coeffs at this compressed rank.")
        rank_compress_inds = total_inds
    else:
        rank_compress_inds = torch.tensor(rank_compress_inds).long().cpu()
    rank_compress_inds = total_inds[torch.isin(total_inds, rank_compress_inds)]
    if len(rank_compress_inds) == 0:
        raise ValueError(f"No compressed inds found in total inds for order={order}")
    rank_uncomp_inds = total_inds[~torch.isin(total_inds, rank_compress_inds)]

    if verbose:
        logger.info(f"First compressing all coeffs to rank {rank_compress}...")
    
    coeff_sh_lr, x_sh_lr = spatial_spherical_harmonic_fit(
        x, 
        coords=coords,
        mask=mask,
        batch_size=batch_size,
        weights=weights,
        order=order,
        rank=rank_compress,
        lr_temporal_undersampling=lr_temporal_undersampling,
        verbose=verbose,
    )

    # median filter on the compressed coefficients, if desired
    if compressed_median_filt_size is not None and compressed_median_filt_size > 1:
        if verbose:
            logger.info(f"Median filtering compressed SH coeffs {rank_compress_inds} with width={compressed_median_filt_size}...")
        coeff_sh_lr[:, :, rank_compress_inds] = spatial_filter(
            coeff_sh_lr[:, :, rank_compress_inds].to(device),
            (coeff_sh_lr.shape[0],),
            median_filter_size=(compressed_median_filt_size,),
            filt_dims = (0,),
        ).cpu()
        x_sh_lr = expand_sh_coeffs(
            coeffs=coeff_sh_lr,
            coords=coords,
            mask=mask,
            device=device,
            batch_size=batch_size,
            weights=weights,
            verbose=False,
        )

    if len(rank_uncomp_inds) > 0:
        if verbose:
            logger.info(f"Fitting remaining SH coeffs {rank_uncomp_inds} to higher rank {rank}...")
        coeff_sh_lr_uncomp, _ = spatial_spherical_harmonic_fit(
            x - x_sh_lr, # fit on residual
            coords=coords,
            mask=mask,
            batch_size=batch_size,
            weights=weights,
            order=order,
            sh_inds=rank_uncomp_inds,
            rank=rank,
            lr_temporal_undersampling=lr_temporal_undersampling,
            verbose=verbose,
        )
        # combine coeffs
        coeff_sh_lr = coeff_sh_lr + coeff_sh_lr_uncomp

        # reform phase
        x_sh_lr = expand_sh_coeffs(
            coeffs=coeff_sh_lr,
            coords=coords,
            mask=mask,
            device=device,
            batch_size=batch_size,
            weights=weights,
            verbose=False,
        )

    return coeff_sh_lr, x_sh_lr


class DiscreteSphericalHarmonicTransform(torch.nn.Module):
    """
    Fast conversion between phase maps and spherical harmonic coefficients,
    with batching support and precomputation.
    """

    def __init__(
        self,
        coordinates: Float[torch.Tensor, "... d"],
        ndim: Literal[2, 3],
        default_mask: Optional[Float[torch.Tensor, "..."]] = None,
        device: torch.device = None,
        lambda_reg: float = 1e-15,
        subsample_factor: int = 1,
        sh_order: int = 3,
        sh_inds: Optional[Sequence[int]] = None,
        weights: Optional[Float[torch.Tensor, "..."]] = None,
    ):
        """
        Estimate spherical harmonic coefficients from an unwrapped phase map, and vice versa.

        2 options supported:
        - x is a 2D phase map: Assume z=0 and estimate only the nonzero coefficients in x,y plane.
        - x is a 3D phase map: Estimate all coefficients in 3D space.

        Parameters
        ----------
        coordinates : torch.Tensor
            Coordinates, in meters, of shape (*img_shape, 2) for 2D, or (*img_shape, 3) for 2D (rotated plane) or 3D.
            If (*img_shape, 3), will append z=0 on third axis.
        ndim : int
            Span of the input map. 2 for 2D map (with arbitrary rotation in 3D space), 3 for 3D (volumetric estimate).
        default_mask : torch.Tensor, optional
            Mask of shape (*img_shape), of pixels to use in estimation fitting
        lambda_reg : float, optional
            Regularization parameter for computing ATA inverse, by default 1e-15
        subsample_factor : int, optional
            Subsample factor for measurements and bases for faster fitting, by default 1
        sh_order : int, optional
            Spherical harmonic order, by default 3
        sh_inds : int, optional
            Indices of SH coeffs to fit, if desired at all
            NOTE: will only include coefficients up to sh_order**2 - 1
            But forward / adjoint assumes will return all coeffs up to order.
        weights : torch.Tensor, optional
            Weights for weighted least squares fitting. Expect *im_shape weights.
        """
        super(DiscreteSphericalHarmonicTransform, self).__init__()

        self.coordinates = coordinates
        self.ndim = ndim
        self.lambda_reg = lambda_reg
        self.subsample_factor = subsample_factor
        self.sh_order = sh_order
        self.im_shape = coordinates.shape[:-1]
        self.device = device if device is not None else coordinates.device

        assert ndim in [2, 3], "Coordinates must be 2D or 3D"

        # get coordinates and form spherical bases matrix
        valid_bases_rows = torch.ones(MAX_SH_COEFFICIENT_INDEX + 1).bool().to(self.device)

        # only fit to the desired indices
        provided_custom_sh_inds = (sh_inds is not None)
        if provided_custom_sh_inds:
            valid_bases_rows = valid_bases_rows * 0
            valid_bases_rows[sh_inds.long().to(self.device)] = 1
            valid_bases_rows = valid_bases_rows.bool()

        if ndim == 2:
            if coordinates.shape[-1] == 2:
                X, Y = coordinates[..., 0], coordinates[..., 1]
                Z = torch.zeros_like(X)
            elif coordinates.shape[-1] == 3:
                X, Y, Z = coordinates[..., 0], coordinates[..., 1], coordinates[..., 2]
            else:
                raise ValueError("Coordinates must be 2D or 3D in last dimension if input is 2D")

            # only fit to bases without the z component, or else will be degenerate
            if not provided_custom_sh_inds:
                for b in range(MAX_SH_COEFFICIENT_INDEX + 1):
                    if b not in SH_2D_COEFFICIENT_INDICES:
                        valid_bases_rows[b] = False
        else:
            X, Y, Z = coordinates[..., 0], coordinates[..., 1], coordinates[..., 2]

        # precompute spherical bases matrix
        self.full_bases = form_spherical_bases(X, Y, Z, order=sh_order).to(self.device)
        self.Nbases = self.full_bases.shape[-1]
        self.estimated_bases = valid_bases_rows[:self.Nbases]

        # isolate bases we try to fit to given coordinate structure
        A = self.full_bases[..., self.estimated_bases]

        # Weight both sides of the least-squares problem, not just the design.
        sqrt_weights = None
        if weights is not None:
            if isinstance(weights, np.ndarray):
                weights = torch.from_numpy(weights)
            weights = weights.to(device=self.device, dtype=A.dtype)
            if weights.shape != self.im_shape or not torch.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("SH weights must be finite, nonnegative and match the image shape")
            sqrt_weights = torch.sqrt(weights)
            A = A * sqrt_weights[..., None]

        self.Nfit = A.shape[-1]  # number of bases to fit (<= Nbases)
        A = A.reshape((-1, self.Nfit))  # shape (Npts, Nbases)

        # apply masking if desired
        self.mask = default_mask
        if self.mask is not None:
            if isinstance(self.mask, np.ndarray):
                self.mask = torch.from_numpy(self.mask)
            self.mask = self.mask.reshape(-1).to(self.device).bool()
            A = A[self.mask, :]

        # subsample for quicker fitting if needed
        A = A[:: self.subsample_factor, :].to(self.device)

        # precomputes for forward pass
        ATA = A.T @ A
        ATA_inv = torch.inverse(ATA + self.lambda_reg * torch.eye(ATA.shape[0], device=self.device, dtype=ATA.dtype))

        # final precomputed operators
        self.ATA_inv = ATA_inv
        self.Apinv = ATA_inv @ A.T
        if sqrt_weights is not None:
            sqrt_weights = sqrt_weights.reshape(-1)
            if self.mask is not None:
                sqrt_weights = sqrt_weights[self.mask]
            self.Apinv = self.Apinv * sqrt_weights[::self.subsample_factor][None]
        self.A = self.full_bases.to(self.device)

    def forward(self, x: torch.Tensor):
        """
        Compute w = A^pinv phi

        Parameters
        ----------
        x : torch.Tensor
            Phase map (phi) of shape (..., im_shape)

        Returns
        -------
        coeffs_estimate : torch.Tensor
            Estimated spherical harmonic coefficients (w) of shape (..., Nbases)
        """

        n_im_dims = len(self.im_shape)
        batch_shape = x.shape[:-n_im_dims]

        assert (
            x.shape[-n_im_dims:] == self.im_shape
        ), f"Phase map must have same shape as coordinates, but got {x.shape[-n_im_dims:]}, {self.im_shape}"

        # flatten image dimensions
        b = x.reshape((*batch_shape, -1))

        # filter nan measurements and subsample
        if self.mask is not None:
            b = b[..., self.mask]
        b = b[..., :: self.subsample_factor].to(device=self.device, dtype=self.Apinv.dtype)

        # compute LS estimate
        coeffs_estimate = torch.zeros((*batch_shape, self.Nbases), dtype=self.Apinv.dtype).to(
            self.device
        )

        xhat = einsum(self.Apinv, b, "Nfit Npts, ... Npts -> ... Nfit")

        coeffs_estimate[..., self.estimated_bases] = xhat

        return coeffs_estimate

    def adjoint(self, coeffs: torch.Tensor):
        """
        Compute phi = A w

        Parameters
        ----------
        coeffs : torch.Tensor
            Spherical harmonic coefficients (w) of shape (..., Nbases)

        Returns
        -------
        x : torch.Tensor
            Phase map (phi) consistent with SH coefficients, of shape (..., im_shape)
        """
        assert coeffs.shape[-1] == self.Nbases, "Coefficients must have same number as bases"

        # linearize batching
        batch_shape = tuple(coeffs.shape[:-1])
        coeffs = coeffs.reshape(-1, self.Nbases)

        x = einsum(self.A, coeffs, "... N, B N -> B ...")
        x = x.reshape((*batch_shape, *self.im_shape))

        return x

    def normal(self, x: torch.Tensor):
        """
        Spherical harmonic compression, i.e., phi_hat = A A^pinv phi

        Parameters
        ----------
        x : torch.Tensor
            Phase map (phi) of shape (..., im_shape)

        Returns
        -------
        x_sh : torch.Tensor
            Compressed phase map (phi_hat) of shape (..., im_shape)
        """
        coeffs_estimate = self.forward(x)
        x_sh = self.adjoint(coeffs_estimate)

        return x_sh
