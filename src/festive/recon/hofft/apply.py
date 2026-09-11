import re
import torch
import numpy as np

from typing import Optional
from einops import einsum

from mr_util.utils import gen_grd, spatial_resize

from ..linops import naive_matvec
from .apod_init import K_alphas_apod_init, alpha_seg_apod_init, eigen_apod_init
from .als import als_iterations
from .model import hofft_params

__all__ = [
    'als_hofft',
]

def als_hofft(phis: torch.Tensor,
              alphas: torch.Tensor,
              im_size: tuple,
              hparams: hofft_params,
              mask: Optional[torch.Tensor] = None,
              num_als_iter: Optional[int] = 100) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Multi-apodization HOFFT model, allowing for arbitrary non-linear phase
    
    Args
    ----
    phis : torch.Tensor
        Spatial phase maps with shape (B, *solve_size)
        where solve_size is likely smaller than the image size, but has the same number of dimensions.
    alphas : torch.Tensor
        Temporal phase coefficients with shape (B, *trj_size)
    im_size : tuple
        Size of the image to be reconstructed.
    hparams : hofft_params
        HOFFT parameters.
    mask : Optional[torch.Tensor]
        Spatial mask to restrict voxels used in matvec.
    num_als_iter : Optional[int]
        Number of ALS iterations.
        
    Returns
    -------
    weights : torch.Tensor
        NUFFT kernel weights with shape (L, *kern_size, *trj_size)
    apods : torch.Tensor
        Apodization functions with shape (L, *im_size)
    """

    # resize phis
    im_size_raw = im_size
    if hparams.rs_max_phis_N is not None:
        phis_size = tuple([min(im_size[d], hparams.rs_max_phis_N) for d in range(len(im_size))])
        print(f"Resizing phis from {im_size} to {phis_size}")
        phis = spatial_resize(phis, phis_size, method="poly", order=hparams.rs_order, preserve_dc_position=True)
        mask = spatial_resize(mask, phis_size, method="poly", order=1, preserve_dc_position=True).bool()
        phis = phis * mask[None,]
        im_size = phis_size

    # Consts
    trj_size = alphas.shape[1:]
    solve_size = phis.shape[1:]
    torch_dev = phis.device
    d = len(im_size)
    kern_size = hparams.kern_size
    os = hparams.os
    L = hparams.L
    apods_init = hparams.apods_init
    verbose = hparams.verbose
    check_convergence = hparams.check_convergence # adds like 15% extra penalty on apod init time

    # Make kernel bases
    rs = gen_grd(solve_size).to(torch_dev)
    kern = gen_grd(kern_size, kern_size).to(torch_dev).reshape((-1, d)) 
    if isinstance(os, float):
        kern = kern / os
    else:
        os_tensor = torch.tensor(os, device=torch_dev)
        kern = kern / os_tensor[None,]
    phz = einsum(kern, rs, 'K D, ... D -> K ...')
    kern_bases = torch.exp(-2j * np.pi * phz)
    
    # Matvec object
    mvobj = naive_matvec(phis, alphas, mask=mask)

    # Initialize apodization functions
    init_init_method = 'seg'
    if isinstance(apods_init, torch.Tensor):
        apods = apods_init
    elif isinstance(apods_init, tuple):
        # give input of some apods but still run a bit more initialization
        init_init_method, apods_init = apods_init
        
    if isinstance(apods_init, str):
        if 'eig' in apods_init:
            apods = eigen_apod_init(phis, alphas, hparams, mask=mask)
        elif 'seg' in apods_init:
            apods = alpha_seg_apod_init(phis, alphas, hparams, mask=mask)
        elif re.fullmatch(r"\d+_alphas_\d+", apods_init):
            K = int(apods_init.split('_')[0])
            num_iter = int(apods_init.split('_')[-1])
            apods = K_alphas_apod_init(phis, alphas, hparams, 
                                       method='minmax', # TODO: kmeans better?
                                       apod_init_method=init_init_method,
                                       check_convergence=check_convergence,
                                       verbose=verbose,
                                       mask=mask,
                                       num_als_iter=num_iter, K=K)
        elif re.fullmatch(r"\d+_alphas+", apods_init):
            K = int(apods_init.split('_')[0])
            apods = K_alphas_apod_init(phis, alphas, hparams, 
                                       method='minmax',
                                       apod_init_method=init_init_method,
                                       check_convergence=check_convergence,
                                       verbose=verbose,
                                       mask=mask,
                                       num_als_iter=100, K=K)
        else:
            raise ValueError(f'Invalid apods_init {apods_init}. Supported methods are seg, eigen, and k_alphas.')
    elif not torch.is_tensor(apods_init):
        raise ValueError("apods_init must be a torch.Tensor or a string")

    # ALS to solve for weights and apods
    weights, apods = als_iterations(mvobj, kern_bases, apods, mask=mask, max_iter=num_als_iter, check_convergence=check_convergence, verbose=verbose)

    # Interpolate spatial funcs back to original size, if down-sampled
    if im_size != im_size_raw:
        apods = spatial_resize(apods, im_size_raw, method="poly", order=hparams.rs_order, preserve_dc_position=True)
    
    # Reshape weights
    weights = weights.reshape((L, *kern_size, *trj_size))
    
    return weights, apods
