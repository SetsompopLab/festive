import torch
import numpy as np

from typing import Optional, Tuple
from einops import einsum
from tqdm import tqdm

from .quantize import quantize_data
from .linops import naive_matvec
from .algs import svd_operator


def cleanup_alpha_phis(
        phis: torch.Tensor,
        alphas: torch.Tensor,
        rescale_phis_alphas: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pipeline to clean up alpha and phi functions for reconstruction.
    
    Given [B, *spatial] phis and [B, *temporal] alphas:
    1. Remove zero energy components
    2. Remove DC components (spatially constant terms)
    3. Rescale to have unit energy and remove midpoints
    4. Return mean phis and alphas to be applied to mps and data directly.

    Parameters
    ----------
    phis : torch.Tensor
        [B, *spatial] float
    alphas : torch.Tensor
        [B, *temporal] float

    Returns
    -------
    phis : torch.Tensor
        [B, *spatial] float
    alphas : torch.Tensor
        [B, *temporal] float
    phis_mean : torch.Tensor
        [*spatial] complex phase to apply to sensitivty maps; mean phase
    alphas_mean : torch.Tensor
        [*temporal] complex phase to apply to kspace; mean phase
    """

    # Omit zeros
    phis, alphas = remove_zero_phis_alphas(phis, alphas)

    # Omit DC components
    alphas_mean, phis, alphas = extract_dc_phis_alphas(phis, alphas, dc_tol=1e-8)

    # rescale and remove midpoints
    if rescale_phis_alphas:
        phis, alphas, phis_mean, alphas_mean_mp = remove_alpha_phis_midpoints(phis, alphas)
        alphas_mean = alphas_mean * alphas_mean_mp
    else:

        phis_mean = None

    return phis, alphas, phis_mean, alphas_mean


def remove_zero_phis_alphas(
        phis: torch.Tensor,
        alphas: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Remove zero phis and alphas.
    """
    # Omit zeros
    B = phis.shape[0]
    assert B == alphas.shape[0], "Phis and Alphas have different lengths."
    enrgy = alphas.reshape((B, -1)).norm(dim=-1) * phis.reshape((B, -1)).norm(dim=-1)
    inds = torch.argwhere(enrgy > 0)[:, 0]
    phis = phis[inds]
    alphas = alphas[inds]
    return phis, alphas


def remove_alpha_phis_midpoints(
        phis: torch.Tensor,
        alphas: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Remove midpoints from alpha and phi functions.

    Parameters
    ----------
    phis : torch.Tensor
        [B, *spatial] float
    alphas : torch.Tensor
        [B, *temporal] float

    Returns
    -------
    phis : torch.Tensor
        [B, *spatial] float
    alphas : torch.Tensor
        [B, *temporal] float
    phis_mean : torch.Tensor
        [*spatial] complex phase to apply to sensitivty maps; mean phase
    alphas_mean : torch.Tensor
        [*temporal] complex phase to apply to kspace; mean phase
    """

    # rescale and remove midpoints
    phis, phis_mp, alphas, alphas_mp = rescale_phis_alphas(phis, alphas)
    pslc = [slice(None,)] + [None,] * (len(phis.shape) - 1)
    phis_mean = torch.exp(-2j * torch.pi * einsum(phis + phis_mp[tuple(pslc)], alphas_mp, "B ..., B -> ..."))
    alphas_mean = torch.exp(2j * torch.pi * einsum(alphas, phis_mp, "B ..., B -> ..."))

    return phis, alphas, phis_mean, alphas_mean


def extract_dc_phis_alphas(phis: torch.Tensor,
                           alphas: torch.Tensor,
                           dc_tol=1e-10) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract any phis/alphas which are not spatially varying and remove them.

    Parameters:
    -----------
    phis : torch.Tensor
        Phase basis with shape (B, *im_size)
    alphas : torch.Tensor
        Phase coefficients with shape (B, *trj_size)

    Returns
    --------
    dc_phi : torch.Tensor
        DC phase applied to ksp of shape (*trj_size)
    phis : torch.Tensor
        Phase basis with shape (Bl, *im_size)
    alphas : torch.Tensor
        Phase coefficients with shape (Bl, *trj_size)
    Returns DC phase of shape (*trj_size), as well as Bl < B bases
    """
    B = phis.shape[0]
    phis_flt = phis.reshape((B, -1))
    # inds where phis are constant
    DC_inds = torch.where(phis_flt.max(dim=1).values - phis_flt.min(dim=1).values < dc_tol)[0]
    if len(DC_inds) == 0:
        return torch.ones(alphas.shape[1:], device=alphas.device, dtype=torch.complex64), phis, alphas

    dc_phis = phis_flt[DC_inds, 0]
    dc_alphas = alphas[DC_inds]
    dc_phase = torch.exp(2j * torch.pi * einsum(dc_phis, dc_alphas, 'L, L ... -> ...'))

    keep_inds = torch.tensor([i for i in range(B) if i not in DC_inds], device=phis.device)
    phis = phis[keep_inds]
    alphas = alphas[keep_inds]

    return dc_phase, phis, alphas


def rescale_phis_alphas(phis: torch.Tensor,
                        alphas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Phase model is 
    phase(r, t) = 2pi sum_k phi_k(r) * alpha_k(t)
    
    We will use the following rescaling:
    phase(r,t) = 2pi sum_k (phi_nrm_k(r) + phi_mp_k) * (alpha_nrm(t) + alpha_mp_k)
    
    where phi_nrm are normalized to be between [-1/2, 1/2], meaning that alpha_nrm 
    tel you how many phase wraps accumulate
    
    Args:
    -----
    phis : torch.Tensor
        Phase basis with shape (B, *im_size)
    alphas : torch.Tensor
        Phase coefficients with shape (B, *trj_size)
        
    Returns:
    --------
    phis_nrm : torch.Tensor
        Normalized phase basis with shape (B, *im_size)
    phis_mp : torch.Tensor
        Phase basis midpoints with shape (B,)
    alphas_nrm : torch.Tensor
        Normalized phase coefficients with shape (B, *trj_size)
    alphas_mp : torch.Tensor
        Phase coefficients midpoints with shape (B,)
    """
    # Consts
    im_size = phis.shape[1:]
    trj_size = alphas.shape[1:]
    B = phis.shape[0]
    R = np.prod(im_size)
    T = np.prod(trj_size)
    assert B == alphas.shape[0]
    
    # Flatten everything
    phis_flt = phis.reshape((B, R))
    alphas_flt = alphas.reshape((B, T))
    
    # Center alphas and phis
    phis_mp = (phis_flt.min(dim=1).values + phis_flt.max(dim=1).values)/2
    alphas_mp = (alphas_flt.min(dim=1).values + alphas_flt.max(dim=1).values)/2
    phis_flt_cent = phis_flt - phis_mp[:, None]
    alphas_flt_cent = alphas_flt - alphas_mp[:, None]
    
    # Rescale phis to be between [-1/2, 1/2]
    scales = phis_flt_cent.abs().max(dim=1).values * 2
    phis_flt_cent /= scales[:, None]
    phis_mp /= scales
    alphas_flt_cent *= scales[:, None]
    alphas_mp *= scales
    
    # Reshape and return
    phis_nrm = phis_flt_cent.reshape((B, *im_size))
    alphas_nrm = alphas_flt_cent.reshape((B, *trj_size))
    return phis_nrm, phis_mp, alphas_nrm, alphas_mp
    

def isotropic_cluster_alphas(alphas: torch.Tensor,
                             phis: torch.Tensor,
                             L: int) -> torch.Tensor:
    """
    Clusters alphas in an isotropic way, removing midpoints first
    
    Args:
    -----
    alphas : torch.Tensor
        Phase coefficients with shape (B, *trj_size)
    phis : torch.Tensor
        Phase basis with shape (B, *im_size)
    L : int
        Number of clusters
        
    Returns:
    --------
    alpha_cents : torch.Tensor
        Cluster centers with shape (L, B)
    inds : torch.Tensor
        Cluster indices with shape (*trj_size) in [0, L)
    """
    # Consts
    B = alphas.shape[0]
    
    # Flatten everything
    trj_size = alphas.shape[1:]
    phis_flt = phis.reshape((B, -1))
    alphas_flt = alphas.reshape((B, -1))
    
    # Center alphas and phis
    phis_mp = (phis_flt.min(dim=1).values + phis_flt.max(dim=1).values)/2
    alphas_mp = (alphas_flt.min(dim=1).values + alphas_flt.max(dim=1).values)/2
    phis_flt_cent = phis_flt - phis_mp[:, None]
    alphas_flt_cent = alphas_flt - alphas_mp[:, None]
    
    # Rescale phis to be between [-1/2, 1/2]
    scales = phis_flt_cent.abs().max(dim=1).values * 2
    phis_flt_cent /= scales[:, None]
    phis_mp /= scales
    alphas_flt_cent *= scales[:, None]
    alphas_mp *= scales
    
    # Cluster centered alphas
    alpha_cents, inds = quantize_data(alphas_flt_cent.T, L, method='cluster')
    
    # Rescale back
    alpha_cents /= scales
    alpha_cents += alphas_mp / scales
    
    # Reshape
    alpha_cents = alpha_cents.reshape((L, B))
    inds = inds.reshape(*trj_size)
    
    return alpha_cents, inds


def alpha_segementation(phis: torch.Tensor,
                        alphas: torch.Tensor,
                        L: int,
                        mask: Optional[torch.Tensor] = None,
                        L_batch_size: Optional[int] = 1,
                        interp_type: Optional[str] = 'zero',
                        manual_spatial_funcs: Optional[torch.Tensor] = None,
                        verbose: Optional[bool] = True) -> torch.Tensor:
    """
    Performs the following decomposition:
    
    e^{-j 2pi phis(r) * alphas(t)} = sum_{l=0}^{L-1} b_l(r) * h_l(t)
    
    where
    b_l(r) = e^{-j 2pi phis(r) * alphas_l}
    h_l(t) are the interpolation funcitons
    
    alphas_l are chosen according to k-means clustering 

    Parameters:
    -----------
    phis : torch.Tensor
        Phase basis with shape (B, *im_size)
    alphas : torch.Tensor
        Phase coefficients with shape (B, *trj_size)
    L : int
        Number of decomposition components
    interp_type : str
        'zero' - zero order interpolator
        'linear' - linear interpolator 
        'lstsq' - least squares interpolator
    L_batch_size : int
        Batch size for applying high order transform
    use_type3 : bool
        If True, use type3 nufft for forward pass

    Returns:
    --------
    spatial_funcs : torch.Tensor
        Spatial basis functions with shape (L, *im_size)
    temporal_funcs : torch.Tensor
        Temporal basis functions with shape (L, *trj_size)
    """
    # Consts
    torch_dev = phis.device
    im_size = phis.shape[1:]
    trj_size = alphas.shape[1:]
    B = phis.shape[0]
    assert B == alphas.shape[0]
    
    # Get alpha clusters
    if B == 1:
        alpha_cents, inds = quantize_data(alphas.moveaxis(0, -1), L, method='uniform')
    else:
        alpha_cents, inds = isotropic_cluster_alphas(alphas, phis, L)

    # Compute spatial basis functions
    spatial_funcs = torch.zeros(L, *im_size, device=torch_dev, dtype=torch.complex64)
    for i in range(L):
        spatial_funcs[i, ...] = torch.exp(-2j * torch.pi * (phis.moveaxis(0, -1) @ alpha_cents[i]))
    
    # TODO Debug
    if manual_spatial_funcs is not None:
        spatial_funcs = manual_spatial_funcs

    # Compute temporal basis functions
    temporal_funcs = torch.zeros(L, *trj_size, device=torch_dev, dtype=torch.complex64)
    if 'zero' in interp_type:
        for i in range(L):
            temporal_funcs[i, ...] = ((inds == i) * 1.0)
    elif 'linear' in interp_type:
        raise NotImplementedError
    elif 'lstsq' in interp_type:
        mvop = naive_matvec(phis, alphas, mask=mask)

        # First compute AHA, which is all the pairwise 
        # dot products of the spatial features
        AHA = torch.zeros((L, L), device=torch_dev, dtype=torch.complex64)
        for i in range(L):
            for j in range(L):
                AHA[i, j] = (spatial_funcs[i].conj() * spatial_funcs[j]).mean()
                
        # Next compute AHy, which is essentially int_r W(r, t) * b_l(r).conj() dr
        AHy = torch.zeros((L, *trj_size), device=torch_dev, dtype=torch.complex64)
        for l1 in tqdm(range(0, L, L_batch_size), 'Least Squares Forward Pass', disable=not verbose):
            l2 = min(l1 + L_batch_size, L)
            AHy[l1:l2, ...] = mvop.forward(spatial_funcs[l1:l2].conj()) / np.prod(im_size)

        # Solve for h_l(t) using least squares
        AHA_inv = torch.linalg.pinv(AHA)
        temporal_funcs = einsum(AHA_inv, AHy, 'Lo Li, Li ... -> Lo ...')

    return spatial_funcs, temporal_funcs


def alpha_phi_svd(phis: torch.Tensor,
                  alphas: torch.Tensor,
                  L: int,
                  mask: Optional[torch.Tensor] = None,
                  L_batch_size: Optional[int] = 1,
                  num_iter: Optional[int] = 15,
                  verbose: Optional[bool] = True) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Performs the following decomposition:
    
    e^{-j 2pi phis(r) * alphas(t)} = sum_{l=0}^{L-1} b_l(r) * h_l(t)
    
    where
    b_l(r) are SVD computed spatial basis functions
    h_l(t) are SVD computed temporal basis functions

    Parameters:
    -----------
    phis : torch.Tensor
        Phase basis with shape (B, *im_size)
    alphas : torch.Tensor
        Phase coefficients with shape (B, *trj_size)
    L : int
        Number of decomposition components
    mask : torch.Tensor
        Image mask with shape im_size
    L_batch_size : int
        Batch size for applying high order transform
    num_iter : int
        Number of iterations for LOBPCG part of SVD computation
    use_type3 : bool
        If True, use type3 nufft for forward pass
    verbose : bool
        If True, print progress

    Returns:
    --------
    spatial_funcs : torch.Tensor
        Spatial basis functions with shape (L, *im_size)
    temporal_funcs : torch.Tensor
        Temporal basis functions with shape (L, *trj_size)
    """    
    # Consts
    torch_dev = phis.device
    im_size = phis.shape[1:]
    B = phis.shape[0]
    assert B == alphas.shape[0]
    
    # naive matrix-vector product
    mvop = naive_matvec(phis, alphas, mask=mask)
        
    # Default mask
    if mask is None:
        mask = torch.ones(im_size, device=torch_dev, dtype=torch.complex64)
    
    # Batched implimentations of forward and normal operators
    def forward(x):
        # x has shape (L, *im_size)
        ys = []
        for l1 in range(0, x.shape[0], L_batch_size):
            l2 = min(l1 + L_batch_size, x.shape[0])
            ys.append(mvop.forward(x[l1:l2] * mask))
        return torch.cat(ys, dim=0)
    def normal(x):
        # x has shape (L, *trj_size)
        ys = []
        for l1 in range(0, x.shape[0], L_batch_size):
            l2 = min(l1 + L_batch_size, x.shape[0])
            ys.append(mvop.normal(x[l1:l2] * mask) * mask)
        return torch.cat(ys, dim=0)
    
    # SVD 
    inp_example = torch.randn(im_size, device=torch_dev, dtype=torch.complex64)
    U, S, Vh = svd_operator(forward, normal, inp_example, rank=L, num_iter=num_iter, lobpcg=True, verbose=verbose)
    
    # Reshape U and Vh to be spatial and temporal basis functions
    temporal_funcs = (U * (S ** 0.5)).moveaxis(-1, 0)
    spatial_funcs = (Vh.moveaxis(0, -1) * (S ** 0.5)).moveaxis(-1, 0)
    
    return spatial_funcs, temporal_funcs
 