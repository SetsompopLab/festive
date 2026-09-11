import torch
import torch.nn as nn
import numpy as np

from typing import Optional
from math import ceil

from mr_util.utils import gen_grd, resize, fft, ifft

# TODO: eventually replace sigpy nufft with triton nufft
import sigpy as sp
import cupy as cp
from sigpy.fourier import _get_oversamp_shape, _scale_coord


def np_to_torch(*args):
    """
    Converts numpy arrays to torch tensors,
    preserving device and dtype (uses CUPY)

    Parameters:
    -----------
    args : tuple
        numpy arrays to convert
    
    Returns:
    --------
    ret_args : tuple
        torch tensors
    """
    ret_args = []
    for arg in args:
        if isinstance(arg, np.ndarray):
            ret_args.append(torch.as_tensor(arg))
        elif isinstance(arg, cp.ndarray):
            ret_args.append(torch.as_tensor(arg, device=torch.device(int(arg.device))))
        elif isinstance(arg, torch.Tensor):
            ret_args.append(arg)
        else:
            ret_args.append(None)

    if len(ret_args) == 1:
        ret_args = ret_args[0]

    return ret_args


def torch_to_np(*args):
    """
    Converts torch tensors to numpy arrays,
    preserving device and dtype (uses CUPY)

    Parameters:
    -----------
    args : tuple
        torch tensors to convert
    
    Returns:
    --------
    ret_args : tuple
        numpy arrays
    """
    ret_args = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.is_cuda:
                with cp.cuda.Device(arg.get_device()):
                    ret_args.append(cp.asarray(arg))
            else:
                ret_args.append(arg.numpy())
        elif isinstance(arg, np.ndarray) or isinstance(arg, cp.ndarray):
            ret_args.append(arg)
        else:
            ret_args.append(None)
    
    if len(ret_args) == 1:
        ret_args = ret_args[0]

    return ret_args

class NUFFT(nn.Module):
    """
    Forward NUFFT is defined as:
    e^{-j2\pi k \cdot r}

    where k_i \in [-N_/2, N_i/2] and im_size[i] = N_i
    and r_i \in [-1/2, 1/2].
    """

    def __init__(self,
                 im_size: tuple):
        """
        Parameters:
        -----------
        im_size : tuple
            image dimensions
        """
        super(NUFFT, self).__init__()
        self.im_size = im_size

    def rescale_trajectory(self,
                           trj: torch.Tensor) -> torch.Tensor:
        """
        Different NUFFT options may have different desired 
        trajectory scalings/dimensions, handeled here.

        Parameters:
        -----------
        trj : torch.Tensor <float>
            input trajectory shape (..., d) where d = 2 or 3 for 2D/3D
        
        Returns:
        --------
        trj_rs : torch.Tensor <float>
            the rescaled trajectory with shape (..., d)
        """

        return trj

    def forward_FT_only(self,
                        img: torch.Tensor) -> torch.Tensor:
        """
        Only does the FT part of the nufft. This includes
        - apodization
        - zero padding
        - fft
        
        Parameters:
        -----------
        img : torch.Tensor <complex>
            input image with shape (N, *img_batch, *im_size)
        
        Returns:
        --------
        ksp_os : torch.Tensor <complex>
            k-space grid with shape (N, *img_batch, *im_size_os)
        """
        raise NotImplementedError
    
    def adjoint_iFT_only(self,
                         ksp_os: torch.Tensor) -> torch.Tensor:
        """
        Only does the iFT part of the nufft. This includes
        - iFFT
        - Cropping
        - Apodization
        
        Parameters:
        -----------
        ksp_os : torch.Tensor <complex>
            k-space grid with shape (N, *img_batch, *im_size_os)
        
        Returns:
        --------
        img : torch.Tensor <complex>
            output image with shape (N, *img_batch, *im_size)
        """
        raise NotImplementedError
    
    def adjoint_grid_only(self,
                          ksp: torch.Tensor,
                          trj: torch.Tensor) -> torch.Tensor:
        """
        Only does the gridding part of the nufft. This includes
        - gridding
        - scaling
        
        Parameters:
        -----------
        ksp : torch.Tensor <complex>
            input k-space with shape (N, *ksp_batch, *trj_batch)
        trj : torch.Tensor <float>
            input trajectory with shape (N, *trj_batch, len(im_size))
        
        Returns:
        --------
        ksp_os : torch.Tensor <complex>
            output k-space with shape (N, *ksp_batch, *im_size_os)
        """
        raise NotImplementedError
    
    def forward_interp_only(self,
                            ksp_os: torch.Tensor,
                            trj: torch.Tensor) -> torch.Tensor:
        """
        Only does the interpolation part of the nufft. This includes
        - interpolation
        - scaling
        
        Parameters:
        -----------
        ksp_os : torch.Tensor <complex>
            k-space grid with shape (N, *img_batch, *im_size_os)
        trj : torch.Tensor <float>
            input trajectory with shape (N, *trj_batch, len(im_size))
        
        Returns:
        --------
        ksp : torch.Tensor <complex>
            k-space with shape (N, *img_batch, *trj_batch)
        """        
        raise NotImplementedError

    def forward(self,
                img: torch.Tensor,
                trj: torch.Tensor) -> torch.Tensor:
        """
        Non-unfiform fourier transform

        Parameters:
        -----------
        img : torch.Tensor <complex>
            input image with shape (N, *img_batch, *im_size)
        trj : torch.Tensor <float>
            input trajectory with shape (N, *trj_batch, len(im_size))

        Returns:
        --------
        ksp : torch.Tensor <complex>
            output k-space with shape (N, *img_batch, *trj_batch)

        Note:
        -----
        N is the batch dim, must pass in 1 if no batching!
        """
        return self.forward_interp_only(self.forward_FT_only(img), trj)
    
    def adjoint(self,
                ksp: torch.Tensor,
                trj: torch.Tensor) -> torch.Tensor:
        """
        Adjoint non-uniform fourier transform

        Parameters:
        -----------
        ksp : torch.Tensor <complex>
            input k-space with shape (N, *ksp_batch, *trj_batch)
        trj : torch.Tensor <float>
            input trajectory with shape (N, *trj_batch, len(im_size))
        
        Returns:
        --------
        img : torch.Tensor <complex>
            output image with shape (N, *ksp_batch, *im_size)
        
        Note:
        -----
        N is the batch dim, must pass in 1 if no batching!
        """
        return self.adjoint_iFT_only(self.adjoint_grid_only(ksp, trj))


class sigpy_nufft(NUFFT):
    
    def __init__(self,
                 im_size: tuple,
                 oversamp: Optional[float] = 1.25,
                 width: Optional[int] = 6,
                 beta: Optional[float] = None,
                 apodize: Optional[bool] = True):
        super().__init__(im_size)
        self.oversamp = oversamp
        self.width = width
        self.apodize = apodize
        if beta is None:
            if (((width / oversamp) * (oversamp - 0.5))**2 - 0.8) < 0:
                if width != 1:
                    print('WARNING: beta is set to 1.0')
                self.beta = 1  
            else:
                self.beta = np.pi * (((width / oversamp) * (oversamp - 0.5))**2 - 0.8)**0.5
        else:
            self.beta = beta
    
    def optimal_beta(self,
                     nbetas: Optional[int] = 100,
                     num_sigs: Optional[int] = 1000,
                     torch_dev: Optional[torch.device] = torch.device('cpu')) -> float:
        """
        Returns the optimal beta for this NUFFT with 
        
        Returns:
        --------
        beta : float
            optimal beta for the NUFFT
        """
        # Discretize over kdevs, rs
        N = max(self.im_size)
        kdevs = torch.linspace(-0.5, 0.5, N, device=torch_dev) / self.oversamp
        betas = torch.linspace(0.5, 20, nbetas, device=torch_dev)
        
        # Make a few random 1d signals
        rnd_sigs = torch.randn((num_sigs, N), dtype=torch.complex64, device=torch_dev)
        
        # Ground truth values
        rs = gen_grd((N,)).to(torch_dev)[:, 0]
        gt = torch.exp(-2j * np.pi * (kdevs[:, None] @ rs[None, :]))
        vals_gt = torch.zeros((num_sigs, N), dtype=torch.complex64, device=torch_dev)
        for i in range(num_sigs):
            vals_gt[i] = gt @ rnd_sigs[i]
        
        # See which beta is closest to the ground truth
        errs = []
        for beta in betas:
            
            # Compare beta-nufft to ground truth
            nft = sigpy_nufft((self.im_size[0],), self.oversamp, self.width, beta=beta)
            vals = nft.forward(rnd_sigs[None,], kdevs[None, :, None])[0]
            scale = (vals.conj() * vals_gt).sum() / (vals.conj() * vals).sum()
            vals = vals * scale
            err = (vals - vals_gt).norm()
            errs.append(err)
        
        # Return best Beta
        errs = torch.stack(errs, dim=0)
        imin = errs.argmin(dim=0)
        # import matplotlib.pyplot as plt
        # plt.plot(betas.cpu(), errs.cpu())
        # plt.axvline(self.beta, color='r', linestyle='--', label='self.beta')
        # plt.legend()
        # plt.show()
        # quit()
        return betas[imin].item()
    
    def _apodization_func_rect(self,
                                 x: torch.Tensor):
        """
        1D apodization for the NUFFT with rectangular kernel function

        Args:
        -----
        x : torch.Tensor <float>
            Arb shape signal between [-1/2, 1/2]
            
        Returns:
        --------
        apod : torch.Tensor <float>
            apodization evaluated at input x
        """
        return 1/torch.sinc(self.width * x / self.oversamp)
    
    def _apodization_func_kb(self, 
                             x: torch.Tensor,
                             beta: float,
                             width: float) -> torch.Tensor:
        """
        1D apodization for the NUFFT
        
        Parameters:
        -----------
        x : torch.Tensor <float>
            Arb shape signal between [-1/2, 1/2]
            
        Returns:
        --------
        apod : torch.Tensor <float>
            apodization evaluated at input x
        """
        eps = 1e-12
        arg = (beta**2 - (np.pi * width * x) ** 2)
        apod_pos = arg.clamp(min=0).sqrt()
        apod_pos /= torch.sinh(apod_pos) + eps
        apod_neg = (-arg.clamp(max=0)).sqrt()
        apod_neg /= torch.sin(apod_neg) + eps
        return apod_pos + apod_neg
    
    def _scale_trj(self, trj, shape):
        ndim = trj.shape[-1]
        output = trj.clone()
        oversamp = self.oversamp
        for i in range(-ndim, 0):
            scale = ceil(oversamp * shape[i]) / shape[i]
            shift = ceil(oversamp * shape[i]) // 2
            output[..., i] *= scale
            output[..., i] += shift

        return output
    
    def apodize_img(self,
                    img: torch.Tensor) -> torch.Tensor:
        """
        Applies apodization to the input image
        
        Parameters:
        -----------
        img : torch.Tensor <complex>
            input image with shape (..., *im_size)

        Returns:
        --------
        img_apod : torch.Tensor <complex>
            apodized image with shape (..., *im_size)
        """
        ndim = len(self.im_size)
        for i in range(-ndim, 0):
            crds = torch.arange(img.shape[i], device=img.device) - img.shape[i] // 2
            tup = (slice(None),) + (None,) * (-i-1)
            img *= self._apodization_func_kb(crds / ceil(self.oversamp * img.shape[i]),
                                             beta=self.beta,
                                             width=self.width)[tup]
        return img
    
    def forward_FT_only(self, 
                        img: torch.Tensor) -> torch.Tensor:
        """
        Only does the FT part of the nufft. This includes
        - apodization 
        - zero padding 
        - fft 

        Parameters:
        -----------
        img : torch.Tensor <complex>
            input image with shape (N, *img_batch, *im_size)
        
        Returns:
        --------
        ksp_os : torch.Tensor <complex>
            k-space grid with shape (N, *img_batch, *im_size_os)
        """
        # Consts
        oversamp = self.oversamp
        ndim = len(self.im_size)
        os_shape = list(img.shape)[:-ndim] + [ceil(oversamp * i) for i in img.shape[-ndim:]]

        # Apodize
        img_apod = img.clone()
        if self.apodize:
            img_apod = self.apodize_img(img_apod)

        # Zero-pad
        img_apod /= np.prod(img_apod.shape[-ndim:])**0.5
        img_zp = resize(img_apod, os_shape)

        # FFT
        ksp_os = fft(img_zp, dim=tuple(range(-ndim, 0)), norm=None)

        return ksp_os

    def forward_interp_only(self,
                            ksp_os: torch.Tensor,
                            trj: torch.Tensor) -> torch.Tensor:
        """
        Only does the interpolation part of the nufft. Input is output of forward_FT_only.

        Parameters:
        -----------
        ksp_os : torch.Tensor <complex>
            k-space grid with shape (N, *img_batch, *im_size_os)

        Returns:
        --------
        ksp : torch.Tensor <complex>
            k-space with shape (N, *img_batch, *trj_size)
        """

        # Consts
        width = self.width
        beta = self.beta
        ndim = len(self.im_size)
        img_shape = (*ksp_os.shape[:-ndim], *self.im_size)
        N = trj.shape[0]
        
        # Scale trajectory and move to cupy
        trj_cp = torch_to_np(self._scale_trj(trj, img_shape))
        ksp_os_cp = torch_to_np(ksp_os)

        # Interpolate
        dev = sp.get_device(ksp_os_cp)
        with dev:
            ksp_ret = dev.xp.zeros((N, *img_shape[1:-ndim], *trj_cp.shape[1:-1]), dtype=np.complex64)
            for i in range(N):
                ksp_ret[i] = sp.interp.interpolate(
                        ksp_os_cp[i], trj_cp[i], kernel='kaiser_bessel', width=width, param=beta)
            ksp_ret /= width ** ndim
        return np_to_torch(ksp_ret)

    def adjoint_grid_only(self,
                          ksp: torch.Tensor, 
                          trj: torch.Tensor):
        # Convert to cupy first
        ksp_cp, trj_cp = torch_to_np(ksp, trj)
        
        # Consts
        width = self.width
        oversamp = self.oversamp
        beta = self.beta
        ndim = trj_cp.shape[-1]
        N = trj.shape[0]
        im_size = self.im_size
        oshape = (N, *ksp.shape[1:-(trj.ndim-2)], *im_size)
        os_shape = _get_oversamp_shape(oshape, ndim, oversamp)

        # Gridding
        dev = sp.get_device(trj_cp)
        with dev:
            trj_cp = _scale_coord(trj_cp, oshape, oversamp)
            output = dev.xp.zeros(os_shape, dtype=np.complex64)
            for i in range(N):
                output[i] = sp.interp.gridding(ksp_cp[i], trj_cp[i], os_shape[1:], 
                                                 kernel='kaiser_bessel', width=width, param=beta)
            output /= width**ndim
    
        return np_to_torch(output)

    def adjoint_iFT_only(self,
                         ksp_os: torch.Tensor) -> torch.Tensor:
        # Consts
        oversamp = self.oversamp
        ndim = len(self.im_size)
        im_size = self.im_size
        oshape = (*ksp_os.shape[:-ndim], *im_size)

        os_shape = list(oshape)[:-ndim] + [ceil(oversamp * i) for i in oshape[-ndim:]]
        
        # iFFT
        img_os = ifft(ksp_os, dim=tuple(range(-ndim, 0)), norm=None)
        
        # Crop
        output = resize(img_os, oshape)
        output *= np.prod(os_shape[-ndim:]) / np.prod(oshape[-ndim:])**0.5
        
        # Apodize
        if self.apodize:
            output = self.apodize_img(output)
        return output


# TODO: Replace sigpy nufft with torch nufft implementation that is faster and fully implemented in torch.
default_nufft: NUFFT = sigpy_nufft