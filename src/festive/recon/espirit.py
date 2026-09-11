import time
import torch

from typing import Optional, Tuple
from einops import rearrange, einsum

from mr_util.utils import ifft

from .algs import power_method_matrix, lobpcg_operator
from .block import array_to_blocks
from ..utils import batch_iterator, tqdm_batch_iterator

def _espirit_batch_sizes(
    kernel_batch_size: Optional[int],
    ndim: int,
    cpu_last_part: bool,
    Nc: int,
):
    """
    Heuristic batch sizes for ESPRIT when using in 2D or 3D
    """
    bs_kern = 1
    bs_aha = 1
    bs_fft = 1
    
    if ndim == 2:
        if kernel_batch_size is not None:
            bs_kern = kernel_batch_size
        # don't batch AHA and FFT, should fit on 1 GPU
        bs_aha = Nc
        bs_fft = Nc
    elif ndim == 3:
        bs_kern = 1
        if cpu_last_part:
            bs_aha = 16
            bs_fft = 10
        else:
            bs_aha = 1
            bs_fft = 5
    
    batch_aha = (bs_aha < Nc)
    batch_fft = (bs_fft < Nc)

    return bs_kern, bs_aha, bs_fft, batch_aha, batch_fft

def csm_from_espirit(ksp_cal: torch.Tensor,
                     im_size: tuple,
                     thresh: Optional[float] = 0.02,
                     kernel_width: Optional[int] = 6,
                     crp: Optional[float] = None,
                     sets_of_maps: Optional[int] = 1,
                     max_iter: Optional[int] = 300,
                     lobpcg_iter: Optional[int] = None,
                     cpu_last_part: Optional[bool] = False,
                     kernel_batch_size: Optional[int] = None,
                     verbose: Optional[bool] = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Copy of sigpy implementation of ESPIRiT calibration, but in torch:
    Martin Uecker, ... ESPIRIT - An Eigenvalue Approach to Autocalibrating Parallel MRI

    Parameters:
    -----------
    ksp_cal : torch.Tensor
        Calibration k-space data with shape (Nc, *cal_size)
    im_size : tuple
        output image size
    thresh : float
        threshold for SVD nullspace
    kernel_width : int
        width of calibration kernel
    crp : float
        output mask based on copping eignevalues
    sets_of_maps : int
        number of sets of maps to compute
    max_iter : int
        number of iterations to run power method
    lobpcg_iter : int
        number of iterations to run lobpcg
        if given, uses lobpcg instead of svd for first part
    cpu_last_part : bool
        if True, moves AHA and after computations to CPU (for 3D problems)
    kernel_batch_size : int
        batch size for computing AHA over ESPIRIT kernels (can be >1 if 2D problems)
    verbose : bool
        toggles progress bar

    Returns:
    --------
    mps : torch.Tensor
        coil sensitivity maps with shape (Nc, *im_size)
    eigen_vals : torch.Tensor
        eigenvalues with shape (*im_size)
    """

    # Consts
    img_ndim = len(im_size)
    Nc = ksp_cal.shape[0]
    device = ksp_cal.device

    # batching things
    bs_kern, bs_aha, bs_fft, batch_aha, batch_fft = _espirit_batch_sizes(
        kernel_batch_size, img_ndim, cpu_last_part, Nc
    )
    if im_size[0] > 500 and im_size[1] > 500 and Nc > 32:
        # large image size can't batch.
        bs_kern = 1
        bs_aha = 1
        bs_fft = 1
        batch_aha = True
        batch_fft = True

    # Get calibration matrix.: [Nc] + num_blks + [kernel_width] * img_ndim
    mat = array_to_blocks(
        ksp_cal, [kernel_width] * img_ndim, [1] * img_ndim
    ).reshape(Nc, -1, kernel_width**img_ndim)
    mat = mat.permute(1, 0, 2).reshape(-1, Nc * kernel_width**img_ndim)

    # Perform SVD on calibration matrix
    if verbose:
        print('[ESIRIT]: Computing SVD on calibration matrix: ', end='')
        start = time.perf_counter()

    if lobpcg_iter is not None:
        AHA = mat.H @ mat
        A_op = lambda x : AHA @ x
        num_eigen = min(AHA.shape[1], 5000)
        X = torch.randn((AHA.shape[0], num_eigen), dtype=AHA.dtype, device=AHA.device)
        evals, evecs = lobpcg_operator(A_op, X, maxiter=lobpcg_iter)
        S = evals.abs() ** 0.5
        VH = evecs.H
    else:
        _, S, VH = torch.linalg.svd(mat, full_matrices=False)
    VH = VH[S > thresh * S.max(), :]

    if verbose:
        end = time.perf_counter()
        print(f'{end - start:.3f}s')

    # Move to CPU if last part is on CPU, for large 3D problems
    if cpu_last_part:
        old_dev = device
        device = torch.device('cpu')
    else:
        old_dev = device
    
    # ------- Compute covariance matrix -------   
    num_kernels = len(VH)
    kernels = VH.reshape([num_kernels, Nc] + [kernel_width] * img_ndim)
    AHA = torch.zeros(im_size + (Nc, Nc), dtype=ksp_cal.dtype, device=device)
    kernels = kernels.to(device)

    tqdm_k_kwargs = {"desc": "[ESPIRIT]: covariance matrix", "disable": not verbose}
    for ki, ke in tqdm_batch_iterator(num_kernels, batch_size=bs_kern, **tqdm_k_kwargs):
        kb = ke - ki
        # iFFT kernel
        if batch_fft:
            aH = torch.zeros((kb, *im_size, Nc, 1), dtype=kernels.dtype, device=old_dev)
            for ci, cl in batch_iterator(Nc, bs_fft):
                ah_ = ifft(kernels[ki:ke, ci:cl].to(old_dev), im_size)
                aH[..., ci:cl, :] = rearrange(ah_, 'nk nc ... -> nk ... nc 1')
            aH = aH.to(device)
        else:
            aH = ifft(kernels[ki:ke], im_size).moveaxis(1, -1)[..., None]

        # Add to AHA
        if batch_aha:
            for c1, c2 in batch_iterator(Nc, bs_aha):
                AHA[..., c1:c2, :] += ((aH[..., c1:c2, :] @ aH.mH)).sum(dim=0)
        else:
            AHA += ((aH @ aH.mH)).sum(dim=0)

    AHA *= (torch.prod(torch.tensor(im_size)).item() / kernel_width**img_ndim)

    # Get eigenvalues and eigenvectors
    mps_all = []
    evals_all = []
    for i in range(sets_of_maps):
        
        # power iterations
        mps, eigen_vals = power_method_matrix(AHA, num_iter=max_iter, verbose=verbose)
        
        # Update AHA
        if sets_of_maps > 1:
            AHA -= einsum(mps * eigen_vals, mps.conj(), 'Cl ..., Cr ... -> ... Cl Cr')
        mps_all.append(mps)
        evals_all.append(eigen_vals)
        
    if sets_of_maps == 1:
        mps = mps_all[0]
        eigen_vals = evals_all[0]
    else:
        mps = torch.stack(mps_all, dim=1) # C S *im_size
        eigen_vals = torch.stack(evals_all, dim=0) # S *im_size
    
    # Phase relative to first map and crop
    mps *= torch.conj(mps[0] / (torch.abs(mps[0]) + 1e-12))
    if crp:
        mps *= eigen_vals > crp

    return mps, eigen_vals

