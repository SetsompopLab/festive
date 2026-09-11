import re
from typing import Literal, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange
from loguru import logger

from mr_util.unwrap import torch_unwrap_spatial
from mr_util.utils import fft, gen_grd, ifft, nd_windowed_filter, resize

from ..fit.sh.sh import DiscreteSphericalHarmonicTransform
from ..utils import get_totorch, grid_kernel, tonp
from .festive_transform import FestiveTransform
from .model_utils import NRMSELoss, SSIMLoss
from .src import create_festive_kernel


class FestiveRegularizer(nn.Module):
    """
    Generic format for regularizer
    """

    def __init__(self, epoch_start: Optional[int] = None, device: Optional[torch.device] = None):
        super().__init__()
        self.device = device
        self.to_dev = get_totorch(self.device)
        self.epoch_start = epoch_start

    def _run_regularizer(self, epoch):
        if self.epoch_start is not None and epoch < self.epoch_start:
            return False
        return True

    def forward(
        self, epoch: int, kernels: torch.Tensor, kernel_coords: torch.Tensor, times: torch.Tensor
    ):
        """
        Parameters
        ----------
        epoch : int
            Current epoch. If epoch < epoch_start, do not compute loss
        kernels : torch.tensor
            GRAPPA kernels in shape (Batch, NcSrc, Nsrc, NcTar)
        kernel_coords : torch.tensor
            Kspace coordinates of the kernel in shape (Batch, Nsrc, d) or (1, Nsrc, d) if all kernel coordinates the same.
            For spatial regularizers
        times : torch.tensor
            Timepoints within trajectory at which kernel points are estimated, in shape (Batch,)
            For temporal regularizers

        Returns
        -------
        loss : torch.tensor
            size 1 tensor of regularization loss
        """
        raise NotImplementedError("Implement me!")


class TikonovRegularizer(FestiveRegularizer):
    def __init__(
        self,
        lamda: float = 0.0,
        epoch_start: Optional[int] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Add Tikonov regularization lambda 1/N ||K||_2^2 to the loss

        Parameters
        ----------
        lambda : float
            Regularization weight
        device : torch.device, optional
        """

        super().__init__(epoch_start, device)

        self.lamda = lamda

    def forward(self, epoch, kernels, kernel_coords, times):

        if (not self._run_regularizer(epoch)) or self.lamda == 0:
            return 0

        return self.lamda * torch.sum(kernels.real**2 + kernels.imag**2) / kernels.shape[0]


class LaplacianRegularizer(FestiveRegularizer):
    def __init__(
        self,
        src_mps: torch.Tensor,
        tar_mps: torch.Tensor,
        lamda: float = 0.0,
        lamda_mag: float = 0.0,
        mode: Literal["pm", "reim"] = "pm",
        coil_fft_shape: Optional[tuple] = None,
        coil_fft_window: Optional[str] = "boxcar",
        laplacian_type: Optional[str] = "fourier",
        epoch_start: Optional[int] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Add regularization lambda ||C kern2phase(G)||_2^2
        to enforce smoothness of the eddy current estimates in the image domain
        But kern2phase implemented with maps combined in fourier domain instead:

            F(e^{j phi}) = sum_i sum_j F{Ctar'(i)} * F{Csrc(i)} * G(-kvec, i, j)

            Loss = ||F-1{F(e^{j phi}) * laplacian_weighting}||_2^2

        This is much more computationally and memory efficient, especially if using compact
        maps (coil_fft_shape < im_shape of maps).

        Parameters
        ----------
        src_mps : torch.tensor
            Source point coil sensitivity maps. Shape (NcSrc, *img_shape)
        tar_mps : torch.tensor
            Target point coil sensitivity maps. Shape (NcTar, *img_shape)
        lambda : float
            Regularization weight
        coil_fft_shape : torch.tensor, optional
            Compressed shape to use for fft coils. If None, uses im_shape.
            Note: This must be smaller than the im_shape.
        coil_fft_window : str, optional
            Windowing function to use when reducing the coil sensitivity maps to the coil_fft_shape.
            Default is boxcar as this exactly replicates kern2phase(G) when coil_fft_shape = im_shape,
            but should be changed to hann, tukey, or hamming for smaller coil_fft_shape to prevent ringing
            in laplacian estimate.
        laplacian_type : str, optional
            Method to compute the laplacian on the converted phasemaps. Options are:
            - 'fourier': Compute the laplacian in the fourier domain. This is the most efficient method.
            - 'spatialN': Compute the laplacian in the spatial domain with an N x N convolution kernel. This is generally
                           slower but can be faster if using N=3 for very large image sizes.
        epoch_start : int, optional
            Epoch to start applying the regularizer
        device : torch.device, optional
        """

        # FIXME: debug line by line
        # TODO: Modify maps stuff for multi-slice update
        logger.error("TODO: Implement LaplacianRegularizer with multi-slice update")
        raise NotImplementedError

        super().__init__(epoch_start, device)

        # saving stuff
        self.im_shape = src_mps.shape[1:]
        self.coil_fft_shape = self.im_shape if coil_fft_shape is None else coil_fft_shape
        self.coil_fft_window = coil_fft_window
        self.src_mps = src_mps
        self.tar_mps = tar_mps
        self.lamda = lamda
        self.lamda_mag = lamda_mag

        # fourier maps stuff
        self.SHS = einsum(tar_mps.conj(), tar_mps, "NcTar ..., NcTar ... -> ...")
        self.SHS_inv = 1 / self.SHS
        self.SHS_inv[torch.isnan(self.SHS_inv)] = 0

        # outer product of maps into singular channel dimension
        C = einsum(src_mps, tar_mps.conj(), "NcSrc ..., NcTar ... -> NcSrc NcTar ...")
        C = rearrange(C, "NcSrc NcTar ... -> (NcSrc NcTar) ...")
        C *= self.SHS_inv[None,]
        self.fourier_coils = self._windowed_fft(C)

        # mask outside of coil sensitivity
        self.mask = self.get_mask()

        # laplacian setup
        self.laplacian_type = laplacian_type
        self.laplacian_func = None
        self.mode = mode
        assert self.mode in ["pm", "reim"], "Mode must be 'pm' or 'reim'"

        if self.laplacian_type == "fourier":

            # fourier weightings for fourier laplacian
            wt = -1 * (
                torch.linalg.norm(
                    gen_grd(self.im_shape, fovs=(2 * torch.pi,) * len(self.im_shape)), dim=-1
                )
                ** 2
            )
            lap_kern = self.to_dev(torch.fft.ifftshift(wt))

            # laplacian: FH w F (x)
            self.laplacian_func = lambda x: ifft(
                fft(x, self.im_shape, center=False) * lap_kern, self.im_shape, center=False
            ).real

        elif "spatial" in self.laplacian_type:
            # spatial convolution. can sometimes be faster, if using 3x3 or 5x5
            try:
                N = int(re.search(r"\d+", self.laplacian_type).group())
            except:
                N = 3

            # get kernel as apodized center crop on spatial weighting with zero-mean
            wt = -1 * (
                torch.linalg.norm(
                    gen_grd(self.im_shape, fovs=(2 * torch.pi,) * len(self.im_shape)), dim=-1
                )
                ** 2
            )
            wt_img = ifft(wt, self.im_shape).real
            ks = [N] * len(self.im_shape)
            kern = self.to_dev(resize(wt_img, ks))
            kern = self.to_dev(nd_windowed_filter(kern.shape, window="hann")) * kern
            # kern = kern - kern.mean()
            kern = kern / torch.linalg.norm(kern) * 10

            pads = [(dm - 1) // 2 for dm in kern.shape]

            # nd conv
            if len(self.im_shape) == 1:
                convfunc = F.conv1d
            elif len(self.im_shape) == 2:
                convfunc = F.conv2d
            elif len(self.im_shape) == 3:
                convfunc = F.conv3d
            else:
                raise ValueError(
                    f"Only 1, 2, or 3 dimensions supported for spatial laplacian, got {len(self.im_shape)}"
                )

            # laplacian: C x
            self.laplacian_func = lambda x: convfunc(x[:, None], kern[None, None], padding=pads)[
                :, 0
            ]

        else:
            raise ValueError(
                f"Unknown laplacian type {self.laplacian_type}. Either 'fourier' or 'spatialN' for size <N> convolution kernel."
            )

        logger.info(
            f"Initialized Laplacian Fourier Regularizer with {self.fourier_coils.shape} shaped fourier coils"
        )

    def forward(self, epoch, kernels, kernel_coords, times):

        if (not self._run_regularizer(epoch)) or (self.lamda + self.lamda_mag) == 0:
            return 0

        # assert kernel_coords all same. FIXME: arbitary NUFFT src vecs not supported bc of speed.
        assert torch.all(kernel_coords == kernel_coords[0]), "All kernel coords must be the same"
        kernel_coords = kernel_coords[0]

        # reshape kernels
        kernels = rearrange(kernels, "B NcSrc Nsrc NcTar -> B (NcSrc NcTar) Nsrc")
        kernels = grid_kernel(kernels, kernel_coords)

        pad = tuple([(k - 1) // 2 for k in kernels.shape[2:]])

        # compute F(e^{j phi})
        fft_phasors = nn.functional.conv2d(self.fourier_coils[None,], kernels, padding=pad)[0]

        # get phase
        phasors = ifft(fft_phasors, self.im_shape) / self.im_shape[0]

        if self.mode == "reim":
            """
            Real and Imaginary
            """
            lap_re = self.laplacian_func(phasors.real) * self.mask[None,]
            lap_im = self.laplacian_func(phasors.imag) * self.mask[None,]
            loss = self.lamda * torch.sum(lap_re**2 + lap_im**2) / kernels.shape[0]

        else:
            """
            Magnitude and phase loss
            """
            loss = 0

            # laplacian on phasemaps
            if self.lamda > 0:
                phasemaps = torch.angle(phasors)
                lap = self.laplacian_func(phasemaps)
                lap *= self.mask[None,]
                loss += torch.sum(lap**2) / kernels.shape[0] * self.lamda

            # L2 loss on magnitude
            if self.lamda_mag > 0:
                loss += torch.sum((torch.abs(phasors)) ** 2) / kernels.shape[0] * self.lamda_mag

        return loss

    def _windowed_fft(self, mps):
        """
        Compute windowed coil-fft of coil sensitivity maps
        """
        window_vec = self.to_dev(nd_windowed_filter(self.coil_fft_shape, self.coil_fft_window))
        mps_fft = fft(mps, self.im_shape)
        mps_fft = resize(mps_fft, mps_fft.shape[:-2] + self.coil_fft_shape)
        mps_fft = mps_fft * window_vec
        return mps_fft

    def get_mask(self):
        """
        For laplacian, makes most sense to mask to a support a few pixels inside the
        coil sensitivity support, because of the finite (2-3pix) width of the kernel.
        """
        SHS = einsum(self.tar_mps.conj(), self.tar_mps, "NcTar ..., NcTar ... -> ...")
        mask = torch.isfinite(1 / SHS).to(torch.float32)
        mask = nn.functional.avg_pool2d(mask[None, None, ...], 3, stride=1, padding=1).squeeze()
        mask = (mask >= 0.9).to(torch.float32)
        return mask


class SphericalHarmonicRegularizer(FestiveRegularizer):
    def __init__(
        self,
        src_mps: torch.Tensor,
        tar_mps: torch.Tensor,
        coordinates: torch.Tensor,
        lamda_projection: float = 0.0,
        lamda_coefficients: float = 0.0,
        ndim: int = 2,
        inversion_regularization=1e-15,
        subsample_factor=1,
        sh_order=3,
        loss_type="MSE",
        device: Optional[torch.device] = None,
        epoch_start: Optional[int] = None,
    ):
        """
        Set up a spherical harmonic regularizer for field-estimation kernels.

        For a given grappa kernel, compute loss as

            loss = ||<phi - A Apinv unwrap(<phi)||^2 + lambda * ||Apinv unwrap(<phi)||^2

        - phi is the image-domain grappa kernel phasor: phi = S^H F^H G S / (S^H S)
        - < is angle operation
        - A is the discrete spherical harmonic transform
        - unwrap is the phase unwrapping operation

        loss_type can be "RMSE" or "SSIM"
        """

        # FIXME: debug line by line
        # TODO: Modify maps stuff for multi-slice update
        logger.error("TODO: Implement SphericalHarmonicRegularizer with multi-slice update")
        raise NotImplementedError

        super().__init__(epoch_start, device)

        self.lamda_projection = lamda_projection
        self.lamda_coefficients = lamda_coefficients
        self.lamda_sum = lamda_projection + lamda_coefficients

        self.src_mps = src_mps
        self.tar_mps = tar_mps
        self.nimdim = src_mps.ndim - 1
        self.loss_type = loss_type

        assert self.loss_type in ["MSE", "NRMSE", "SSIM"], "loss_type must be 'RMSE' or 'SSIM'"

        self.SHS = einsum(tar_mps.conj(), tar_mps, "NcTar ..., NcTar ... -> ...")

        # create mask
        kernel_mask = self.to_dev(
            torch.rand((16, self.src_mps.shape[0], 9, self.tar_mps.shape[0])) + 0.5
        )
        kernel_coords = self.to_dev(create_festive_kernel((3, 3), 1)).reshape(-1, 2)[None,]
        phasors_mask = tonp(
            FestiveTransform(
                self.src_mps, self.tar_mps, 
                kernel_coords=kernel_coords,
                device=self.device, safe_divide=False
            ).forward(kernel_mask)
        )
        mask = ~np.isnan(phasors_mask)
        self.mask = mask.all(axis=0)

        # set up discrete spherical harmonic transform
        self.DSHT = DiscreteSphericalHarmonicTransform(
            coordinates,
            ndim,
            default_mask=self.mask,
            device=device,
            lambda_reg=inversion_regularization,
            subsample_factor=subsample_factor,
            sh_order=sh_order,
        )

        # set up grappa kernel 2 phasors transform
        self.FT = FestiveTransform(self.src_mps, self.tar_mps, kernel_coords=kernel_coords, device=self.device)

        if self.loss_type == "SSIM":
            self.loss_func = SSIMLoss(window_size=11, sigma=1.5)
        elif self.loss_type == "NRMSE":
            self.loss_func = NRMSELoss()
        else:
            self.loss_func = torch.nn.MSELoss()

    def forward(self, epoch, kernels, kernel_coords, times):
        """
        Compute loss
        """

        if (not self._run_regularizer(epoch)) or self.lamda_sum == 0:
            return 0

        # get image domain representation of kernels
        self.FT.update_kernel_coords(kernel_coords)
        phasemaps = self.FT.forward(kernels).angle()

        # unwrap
        batch_mask = np.repeat(self.mask[None, ...], kernels.shape[0], axis=0)
        phasemap_unwrapped = torch_unwrap_spatial(
            phasemaps, ndim=self.nimdim, valid_mask=batch_mask
        )
        batch_mask = self.to_dev(batch_mask.astype(int))

        # get spherical harmonic coefficients
        coeffs = self.DSHT.forward(phasemap_unwrapped)

        # get SH phasemap projection
        phasemaps_sh = self.DSHT.adjoint(coeffs)

        # don't compute loss outside phantom region
        phasemaps_sh *= batch_mask
        phasemaps *= batch_mask

        # put both phasemaps into wrapped range
        phasemaps_sh = ((phasemaps_sh + torch.pi) % (2 * torch.pi)) - torch.pi

        # compute loss as MSE between phasemaps and SH projection
        img_loss = self.loss_func(phasemaps[:, None, ...], phasemaps_sh[:, None, ...])

        # add L2 penalty on coeffs. TODO: weight penalty on different terms differently?
        coeff_loss = torch.sqrt(torch.sum(coeffs**2))

        return img_loss * self.lamda_projection + coeff_loss * self.lamda_coefficients
