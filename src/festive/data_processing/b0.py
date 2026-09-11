"""
Extracting B0 maps from multi-echo data
"""

from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
from einops import einsum
from jaxtyping import Complex, Float
from loguru import logger
from tqdm import tqdm

from mr_util.utils import spatial_filter

from ..utils import batch_iterator, get_totorch, tonp


def fill_nan_with_inpaint(
    slice_2d: torch.Tensor, inpaint_method: int = cv2.INPAINT_NS, radius: int = 3
) -> torch.Tensor:
    """
    Fill NaN values in a 2D slice using OpenCV's inpainting.
    Meant for filling in low-signal areas.

    Parameters
    ----------
    slice_2d : np.ndarray
        The 2D slice to inpaint
    inpaint_method : int
        The inpainting method to use. Options are cv2.INPAINT_NS or cv2.INPAINT_TELEA
    radius : int
        The inpainting radius

    Returns
    -------
    inpainted : np.ndarray
        The inpainted 2D slice

    TODO: replace cv2 with torch / scipy / numpy?
    """

    dev, dtype = None, None
    if isinstance(slice_2d, torch.Tensor):
        # Convert to numpy if input is a torch tensor
        dev = slice_2d.device
        dtype = slice_2d.dtype
        slice_2d = tonp(slice_2d)

    # Replace NaNs with 0 for inpainting
    preserve_mask = ~np.isnan(slice_2d)
    slice_filled = np.nan_to_num(slice_2d, nan=0)

    # Create mask where NaNs were
    mask = np.isnan(slice_2d).astype(np.uint8) * 255

    # Convert to 8-bit image if necessary
    if slice_filled.dtype != np.uint8:
        slice_filled_uint8 = cv2.normalize(
            slice_filled.copy(), None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
    else:
        slice_filled_uint8 = slice_filled.copy()

    # Inpaint
    inpainted = cv2.inpaint(slice_filled_uint8, mask, radius, inpaint_method)

    # Convert back to original scale if normalized
    if slice_filled.dtype != np.uint8:
        inpainted = (
            inpainted.astype(slice_filled.dtype) / 255.0 * (slice_filled.max() - slice_filled.min())
            + slice_filled.min()
        )

    # make sure to fill back original values
    inpainted[preserve_mask] = slice_filled[preserve_mask]

    if dev is not None:
        # Convert back to torch tensor if input was a tensor
        inpainted = torch.from_numpy(inpainted).to(device=dev, dtype=dtype)

    return inpainted


def ref_extract_b0_dictionary(
    gt_imgs: torch.Tensor,
    times: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    max_freq: Optional[int] = 500,
    freq_step: Optional[float] = 0.5,
    max_offres: Optional[int] = 0,
    offres_step: Optional[float] = 1.0,
    batch_size: Optional[int] = 1000,
) -> Union[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Estimate B0 (and bulk B1) using dictionary matching.

    Parameters
    ----------
    gt_imgs : torch.Tensor
        Complex-valued reconstructed images. Nt x im_shape
    times : torch.Tensor
        Acquisition times in seconds. Nt is number of times
    mask : torch.Tensor
        Binary mask of support. im_shape
    max_freq : int
        Maximum frequency in Hz to consider. Default 500
    freq_step : int
        Frequency step in Hz. Default 0.5
    max_offres : int
        Max off-resonance in Hz. Default 0
    offres_step : int
        Off-resonance step in Hz. Default 1
    batch_size : int
        Batch size for dictionary matching. Default 1000

    Returns
    -------
    B0 : torch.Tensor
        Estimated B0 map, in Hz
    offres : torch.Tensor
        Estimated bulk off-resonance (B1) map
    diffs : torch.Tensor
        Estimated dictionary fit values
    """

    # setup
    Nt = len(times)
    im_shape = gt_imgs.shape[1:]
    Npix = np.prod(im_shape)
    device = gt_imgs.device
    to_dev = get_totorch(device)
    to_cpu = get_totorch("cpu")

    # times should be relative to start
    times = to_cpu(times - times[0])

    if mask is None:
        # support of image
        mask = gt_imgs[0].abs() > 0.0

    # B0 frequencies for forming dfictionary
    freq_oversamp = np.ceil(1 / freq_step).astype(int)  # ensure we keep 0 in dictionary
    B0_freqs = torch.arange(-max_freq * freq_oversamp, max_freq * freq_oversamp + 1) / freq_oversamp
    N_freq = len(B0_freqs)

    # bulk off-resonances
    if max_offres > 0:
        B0_offres = (
            torch.arange(-max_offres // offres_step, max_offres // offres_step + 1) * offres_step
        )
    else:
        B0_offres = torch.tensor([0])
    N_offres = len(B0_offres)

    # build dictionary
    freqs = B0_freqs[None, :].repeat(N_offres, 1)
    ft = einsum(freqs, times, "Noffres Nfreq, Nt -> Noffres Nfreq Nt")
    b0_phase_evolutions = torch.angle(torch.exp(1j * 2 * torch.pi * ft))
    B0_dict = torch.exp(
        1j * (b0_phase_evolutions + B0_offres[:, None, None])
    )  # N_offres, N_freq, Nt

    # mask and conjugate
    imgs = torch.exp(1j * torch.angle(gt_imgs)).conj() * mask[None,]

    # normalize over TE
    def normalize_matrix(A, dim=-1):
        return A / torch.linalg.norm(A, dim=dim, keepdim=True)

    B0_dict = normalize_matrix(B0_dict, -1)
    imgs = normalize_matrix(imgs, 0)

    # Dictionary fitting
    imgs = to_dev(imgs)

    B0_dict_flat = B0_dict.reshape(-1, Nt).T  # Nt x Ndict
    imgs_flat = imgs.reshape(Nt, -1).T  # Npix_full x Nt

    # initialize flat arrays
    B0 = torch.zeros((Npix,), dtype=torch.float32, device=device)
    offres = torch.zeros((Npix,), dtype=torch.float32, device=device)
    diffs = torch.zeros((Npix,), dtype=torch.float32, device=device)

    # dictionary matching
    for iL, iR in batch_iterator(Npix, batch_size):

        dict_batch = imgs_flat[iL:iR] @ to_dev(B0_dict_flat)  # Npix_ds x Ndict

        dic_fit_maxes, dic_fit_locs = torch.max(dict_batch.abs(), dim=1)

        B0[iL:iR] = B0_freqs[tonp(torch.fmod(dic_fit_locs, N_freq).long())]
        offres[iL:iR] = B0_offres[tonp(torch.floor_divide(dic_fit_locs, N_freq).long())]
        diffs[iL:iR] = dic_fit_maxes

    # recover shape
    B0 = B0.reshape(im_shape)
    offres = offres.reshape(im_shape)
    diffs = diffs.reshape(im_shape)

    # flip sign of B0
    B0 = -B0

    return B0, offres, diffs


def get_b0_map(
    recons: Complex[torch.Tensor, "Nt Nx Ny Nz"],
    TEs: Float[torch.Tensor, "Nt"],  # seconds
    mps: Complex[torch.Tensor, "Nc Nx Ny Nz"],
    fmax: float = 250.0,  # Maximum frequency in Hz for B0 estimation
    device: Optional[torch.device] = None,
    use_b0_mag_msk: bool = True,
    b0_mag_msk_thresh: float = 0.1,
    b0_mag_msk_inpaint: bool = True,
    Nte_b0: Optional[int] = None,  # Number of TEs to use for B0 estimation
    b0_median_filter_size: Optional[Tuple[int, int, int]] = (
        3,
        3,
        1,
    ),  # Size of median filter for B0
    b0_gaussian_sigma: Optional[float] = 0.05,  # Sigma for Gaussian filter applied to B0 map
    verbose: bool = True,
    debug: bool = False,
) -> Tuple[Float[torch.Tensor, "Nx Ny Nz"], Float[torch.Tensor, "Nx Ny Nz"]]:
    """
    Get B0 map from multi-echo information.

    If 2 echoes are provided, uses the 2-echo method. Else, uses dictionary fitting with the first Nte_b0 echoes.

    Parameters
    ----------
    recons : torch.Tensor
        Complex-valued reconstructed images: (Nt, Nx, Ny, Nz)
    TEs : torch.Tensor
        Echo times in seconds. (Nt,)
    mps : torch.Tensor
        Coil sensitivity maps: (Nc, Nx, Ny, Nz)
    device : torch.device, optional
        Device to use for computations. If None, uses the device of `recons`.
    use_b0_mag_msk : bool, optional
        Whether to mask B0 map by recon magnitude. Default is True.
    b0_mag_msk_thresh : float, optional
        Threshold for B0 magnitude mask, which is prop of magnitude max. Default is 0.1.
    b0_mag_msk_inpaint : bool, optional
        If doing magnitude thresholding, whether to inpaint low-signal B0 regions. Default is True.
    Nte_b0 : int, optional
        Overrides number of TEs to use for B0 estimation. If None, uses all available TEs.
    b0_median_filter_size : Tuple[int, int, int], optional
        Size of median filter to apply to B0 map. Default is (3, 3, 1).
    b0_gaussian_sigma : float, optional
        Sigma for Gaussian filter applied to B0 map. Default is 0.05.

    Returns
    -------
    B0 : torch.Tensor
        Estimated B0 map in Hz: (Nx, Ny, Nz)
    B0_unfilt : torch.Tensor
        Unfiltered B0 map in Hz: (Nx, Ny, Nz)
    """

    Nt, Nx, Ny, Nz = recons.shape

    assert Nt == len(TEs), "Number of TEs must match the first dimension of recons"

    if Nte_b0 is None:
        Nte_b0 = len(TEs)
    if device is None:
        device = recons.device

    if Nte_b0 == 2:
        """
        Estimate using 2-echo method.
        """
        if verbose:
            logger.info("Estimating B0 map with 2-echo method...")

        tdiff = 2 * torch.pi * (TEs[1] - TEs[0])
        B0_unfilt = (recons[0] * recons[1].conj()).angle() / tdiff

    else:
        if verbose:
            logger.info(f"Estimating B0 map with first {Nte_b0} TEs...")

        # estimate B0 w/ dictionary fitting and some smoothing
        B0_unfilt = ref_extract_b0_dictionary(
            recons[:Nte_b0], TEs[:Nte_b0], max_freq=fmax, freq_step=0.5, batch_size=1000
        )[0]

    if debug:
        B0_dict = {}
        B0_dict["raw"] = B0_unfilt.clone().cpu()

    # mask B0 to sensitivity support
    msk = einsum(mps, mps.conj(), "Nc ..., Nc ... -> ...").abs() > 0.9
    B0_unfilt = B0_unfilt * msk
    if debug:
        B0_dict["raw_msk"] = B0_unfilt.clone().cpu()

    # additionally mask b0 by magnitude
    if use_b0_mag_msk:
        mag_msk = recons[0].abs() > recons[0].abs().max() * b0_mag_msk_thresh

        # possibly fill in region with
        if b0_mag_msk_inpaint:
            msk_fill = msk & (~mag_msk)
            B0_unfilt[msk_fill] = torch.nan
            if debug:
                B0_dict["inpaint_blank"] = B0_unfilt.clone().cpu()

            # inpaint np.nan with linear interpolation
            B0_filled = B0_unfilt.clone()
            for i in tqdm(range(B0_unfilt.shape[2]), desc="Interpolating low-signal B0"):
                B0_filled[:, :, i] = fill_nan_with_inpaint(B0_filled[:, :, i])
            B0_unfilt = B0_filled
            if debug:
                B0_dict["inpaint_filled"] = B0_unfilt.clone().cpu()

        # zero fill
        else:
            B0_unfilt = B0_unfilt * mag_msk

    B0_unfilt = torch.from_numpy(tonp(B0_unfilt)).to(device)

    # Filtering if desired
    if b0_gaussian_sigma is not None and (b0_gaussian_sigma > 0):
        gaussian_sigma_z = max(0.001, Nz / max(Nx, Ny) * b0_gaussian_sigma)
        b0_gaussian_size = (b0_gaussian_sigma, b0_gaussian_sigma, gaussian_sigma_z)
    else:
        b0_gaussian_size = None

    B0 = spatial_filter(
        B0_unfilt,
        B0_unfilt.shape,
        median_filter_size=b0_median_filter_size,
        gaussian_filter_size=b0_gaussian_size,
    )
    if debug:
        B0_dict["filtered"] = B0.clone().cpu()

    if verbose:
        B0mean = B0.abs().mean().item()
        B0max = B0.abs().max().item()
        B0perc95 = np.percentile(tonp(B0.cpu().abs()), 95)
        logger.info(
            f"B0 Statistics: E(|B0|) = {B0mean:0.2f}, max|B0| = {B0max:0.2f}, 95th abs percentile = {B0perc95:0.2f} Hz"
        )
    if debug:
        from pyeyes import ComparativeViewer as cv
        from festive import PYEYES_DIR
        cv(
            B0_dict, list('xyz'), list('xy'),
            config_path = str(PYEYES_DIR / "b0_debug.yaml")
        ).launch()

    return B0, B0_unfilt
