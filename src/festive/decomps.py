from time import perf_counter
from typing import Optional, Union

import numpy as np
import torch
from loguru import logger

from .recon.algs import svd_matrix_method_tall
from .utils import cleanup_device, batch_iterator

def spatiotemporal_decomposition(
    A: torch.Tensor,
    svd_thresh: Union[int, float],
    im_size: tuple,
    mask: Optional[torch.Tensor] = None,
    temporal_undersampling: int = 1,
    verbose=False,
    use_lobpcg=True,
    shared_spatials: bool = True,
    svd_device: Optional[torch.device] = None,
    compute_device: Optional[torch.device] = None,
    matrix_name="A",
):
    """
    Given spatio-temporal matrix, decompose it into spatial and temporal bases using SVD with some sub-sampling tricks for speedup.

    Parameters
    ----------
    A: torch.Tensor
        (Nt, ..., *im_size) spatial-temporal matrix to decompose, with possible batch dims.
        It is important Nt is the first dimension in case of temporal undersampling.
    svd_thresh: Union[int, float]
        If float, percentage of energy to retain in SVD. If int, rank of SVD.
    im_size: tuple
        size of the image (to indicate which dims to perform on)
    mask: Optional[torch.Tensor]
        mask of shape `im_size` which will indicate which voxels to perform on. For speedup.
    temporal_undersampling: Optional[int]
        For speedup. Factor to undersample temporal bases by. If 1, no undersampling is performed.
    use_lobpcg: bool
        Whether to use lobpcg for SVD.
    svd_device: Optional[torch.device]
        Device to perform SVD on.
    shared_spatials: bool
        Whether to share spatial bases across batch dimensions. If false, then spatial_bases also have a batch dimension
        to decouple the decomposition across the (...) dims.

    Returns
    -------
    temporal_bases: torch.Tensor
        (Nt, ..., L) temporal bases
    spatial_bases: torch.Tensor
        (L, *im_size) spatial bases if shared_spatials is True, otherwise (L, ..., *im_size)
    """
    if verbose:
        logger.info(f"Computing spatio-temporal decomp...")

    t_start = perf_counter()
    input_device = A.device
    Nt = A.shape[0]
    d = len(im_size)
    M = temporal_undersampling
    N_full = np.prod(im_size)

    assert M > 0, "Undersampling factor must be greater than 0."
    assert Nt // M > 2, "Not enough timepoints to undersample, behavior may be unreliable"

    batch_dims = A.shape[1:-d]
    B = np.prod(batch_dims) if len(batch_dims) > 0 else 1

    A = A.reshape((Nt, B, *im_size))  # Nt B *im_size
    A = A.reshape((Nt, B, N_full))

    if mask is not None:
        assert mask.shape == im_size, "Mask must be the same shape as the image."
        mask = mask.bool().to(input_device)
        mask = mask.reshape(N_full)
        mask_inds = torch.where(mask)[0]
        A = A[:, :, mask_inds]
        N = len(mask_inds)
        if verbose:
            logger.info(f"Masked ({N/N_full*100:0.3f}%) voxels for spatial-temporal decomposition")
    else:
        N = N_full

    # Preserve the masked matrix at every original timepoint. The
    # undersampled copy below is used only to estimate the spatial subspace.
    A_full = A # (Nt, B, N)
    Nt_svd = Nt
    t_svd = None
    if M > 1:
        t_svd = torch.tensor(np.sort(np.unique(np.linspace(0, Nt - 1, Nt // M, endpoint=True)))).long().to(input_device)
        Nt_svd = len(t_svd)
        A = A[t_svd]

    if shared_spatials:
        A = A.reshape(Nt_svd * B, N)[None,] # dummy batch dimension
    else:
        A = A.permute(1, 0, 2) # will compute different spatial bases for each batch dimension

    # optionally allow SVD on CPU if matrix is too large.
    if svd_device is not None:
        A = A.to(svd_device)

    # svd
    if use_lobpcg and isinstance(svd_thresh, int):
        L = svd_thresh
        Ms, Ns = A.shape[1:]
        if Ms < Ns:
            A = A.mT
        U, S, Vh = svd_matrix_method_tall(A, rank=L, verbose=False)
        if Ms < Ns:
            U, Vh = Vh.mT, U.mT
        detail_str = " with lobpcg method"
    else:
        U, S, Vh = torch.linalg.svd(A, full_matrices=False)

        S_cum = torch.cumsum(S, dim=1) / torch.sum(S, dim=1, keepdim=True)

        if isinstance(svd_thresh, float):
            if svd_thresh == 1.0:
                L = S.shape[1]
            else:
                L = torch.argwhere(S_cum >= svd_thresh)[0].max().item()
        elif isinstance(svd_thresh, int):
            L = min(svd_thresh, S.shape[1])

        detail_str = f", retaining {S_cum[:, L-1].mean().item()*100:0.3f}% energy"

    # ensure L is at least 1
    L = max(1, L)
    U = U[:, :, :L] # (B, T, L)
    S = S[:, :L] # (B, L)
    Vh = Vh[:, :L, :] # (B, L, N)
    spatial_bases = (S**0.5)[:, :, None] * Vh # (B, L, N)

    # re-form temporal bases if we down-sampled
    if M > 1:
        if shared_spatials:
            A_full = A_full.reshape(Nt * B, N)[None,]
        else:
            A_full = A_full.permute(1, 0, 2)

        if compute_device is None:
            temporal_bases = A_full @ Vh.mH.to(input_device)
            temporal_bases = temporal_bases / S.sqrt().unsqueeze(1).to(input_device)
        else:
            Vh_compute = Vh.to(compute_device)
            scale_compute = S.sqrt().unsqueeze(1).to(compute_device)
            tshp = (A_full.shape[0], A_full.shape[1], L)

            bytes_per_elem = A_full.element_size()
            caution_factor = 2
            if compute_device.type == "cuda":
                free_bytes = torch.cuda.mem_get_info(compute_device)[0] // caution_factor
            else:
                free_bytes = 1024**3 * 10 # 10GB

            # compute batch size from free memory
            N1, N2, N3 = A_full.shape
            total_bytes = bytes_per_elem * (N1 * N2 * N3 + N3 * L + N1 * N2 * L)
            if total_bytes < free_bytes:
                temporal_bases = (A_full.to(compute_device) @ Vh_compute.mH) / scale_compute
            else:
                bs = max(1, min(N2, free_bytes // (total_bytes // N2)))
                temporal_bases = torch.zeros(tshp, dtype=A_full.dtype, device=compute_device)
                for tL, tR in batch_iterator(A_full.shape[1], bs):
                    temporal_bases[:, tL:tR] = (A_full[:, tL:tR].to(compute_device) @ Vh_compute.mH) / scale_compute

            cleanup_device(compute_device)
    else:
        temporal_bases = (S**0.5)[:, None, :] * U # (B, T, L)

    spatial_bases = spatial_bases.to(input_device)
    temporal_bases = temporal_bases.to(input_device)

    if shared_spatials:
        # remove dummy batch
        spatial_bases = spatial_bases.squeeze(0)
        if mask is None:
            spatial_bases = spatial_bases.reshape(L, *im_size)
        else:
            spatial_bases_out = torch.zeros((L, N_full)).to(spatial_bases.device).to(spatial_bases.dtype)
            spatial_bases_out[:, mask_inds] = spatial_bases
            spatial_bases = spatial_bases_out.reshape(L, *im_size)
        temporal_bases = temporal_bases.squeeze(0)
        temporal_bases = temporal_bases.reshape(Nt, B, L).reshape(Nt, *batch_dims, L)
    else:
        spatial_bases = spatial_bases.permute(1, 0, 2)
        if mask is None:
            spatial_bases = spatial_bases.reshape(L, *batch_dims, *im_size)
        else:
            spatial_bases_out = torch.zeros((L, B, N_full)).to(spatial_bases.device).to(spatial_bases.dtype)
            spatial_bases_out[:, :, mask_inds] = spatial_bases
            spatial_bases = spatial_bases_out.reshape(L, *batch_dims, *im_size)
        temporal_bases = temporal_bases.permute(1, 0, 2).reshape(Nt, *batch_dims, L)

    if M > 1:
        undersampled_str = f"spatial subspace undersampled by {M} "
    else:
        undersampled_str = ""

    ts_svd = perf_counter() - t_start

    if verbose:
        logger.info(
            f"Compressed {matrix_name} {undersampled_str}via SVD with rank L = {L}{detail_str} (took {ts_svd:0.3f}s)."
        )

    return temporal_bases, spatial_bases
