"""
Helpers for processing EPTI Data
"""

from dataclasses import dataclass
from typing import Literal, Optional, Tuple
import gc
from copy import deepcopy

import numpy as np
import torch
from einops import einsum
from jaxtyping import Complex, Float
from loguru import logger
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d, binary_fill_holes
from tqdm import tqdm

from mr_util.utils import fft, gen_grd, ifft, spatial_filter
from torch_grappa import grappa
from torch_grappa.sampling import segment_calibration

from ..fit import DiscreteSphericalHarmonicTransform, spatial_polynomial_fit, spatial_spherical_harmonic_fit
from ..recon.coils import acs_from_ksp
from ..recon.espirit import csm_from_espirit
from ..recon.nufft import default_nufft
from ..utils import batch_iterator, get_totorch, tonp
from .epi import epi_1d_nufft, epi_grad_delay, setup_epi_timings
from .waveforms import derive_gradient_waveforms


@dataclass
class EPTI_GRAPPA_Params:
    # Enable GRAPPA recon, otherwise does zero fill
    enable: bool = True
    # Use only the center lines for calibration
    cal_center_only: bool = True
    # For cal_center_only, max size of calibration region
    Nx_calib: int = 31
    # GRAPPA kernel size
    kernel_size: Tuple[int, int] = (5, 2)
    # Tikhonov regularization parameter for GRAPPA
    lamda_tik: float = 1e-6
    # Window length for temporal denoising on calibration region before GRAPPA
    denoise_window_len: int = 5


def grid_epti_2d(
    ksp_data: Complex[torch.Tensor, "Nt Ny_shot Nc Nz"],
    trj: Float[torch.Tensor, "Nt Ny_shots d"],  # Units cycles/image
    dcf: Float[torch.Tensor, "Nt"],  # For trimming out echoes
    times: Float[torch.Tensor, "Nt"],  # Sampling times in seconds
    im_size: Tuple[int, int],  # Nx, Ny
    fov: Tuple[float, float],  # (x, y) in [m]
    ky_inds: Optional[Float[torch.Tensor, "Ny_shots"]] = None,
    use_delay_comp: bool = True,
    batch_size: Optional[int] = None,
) -> Tuple[Complex[torch.Tensor, "Nt Nc Nx Ny Nz"], Float[torch.Tensor, "Nt"]]:
    """
    Reconstruct gridded kspace for 2D EPTI Trajectory.

    Parameters
    ----------
    ksp_data : torch.Tensor
        EPTI data in shape (Nt, Ny_shot, Nc, Nz), where Ny_shot is just the shots collected (not zero filled)
        i.e., Ny_shot <= Ny.
    trj : torch.Tensor
        Trajectory [cycles/image], shape (Nt, Ny_shots, 2), i.e. scaled [-N/2, N/2]
    dcf : torch.Tensor
        DCF shape (Nt,), for trimming out each echo
    times : torch.Tensor
        Sampled timepoints [sec], shape (Nt,)
    im_size : Tuple[int, int]
        Full matrix size (Nx, Ny)
    fov : Tuple[float, float]
        field of view in (x, y) in [m]
    Ry : int
        Acceleration factor in phase encode dimension
    ky_inds : Optional[torch.Tensor]
        Indices, shape (Ny_shots,), ranging from [0, Ny-1], describing collected index of each phase encode
    use_delay_comp : bool
        Whether to use odd/even echo delay compensation + 0/1st order odd/even phase correction based on reference line.
    batch_size : Optional[int] = None
        Batching computations over slice dimension
    
    Returns
    -------
    Tuple[Complex[torch.Tensor, "Nt Nc Nx Ny Nz"], Float[torch.Tensor, "Nt"]]
        Gridded (zero-filled) kspace in shape (Nt, Nc, Nx, Ny, Nz) and echo times [sec] shape (Nt,)
    """

    # Setup
    Nx, Ny = im_size
    _, Ny_shots, Nc, Nz = ksp_data.shape
    device = ksp_data.device
    to_dev = get_totorch(device)
    
    if batch_size is not None:
        batch_size = min(batch_size, Nz)
    else:
        batch_size = Nz

    assert trj.shape[1] == Ny_shots, "Trajectory must match Ny_shots dimension of ksp_data"

    #  Timings for cutting out echoes
    l_bg, l_end, l_esp, Nte, l_init = setup_epi_timings(tonp(dcf))
    TE_inds = (l_bg + l_end) // 2
    TEs = tonp(times[TE_inds])  # in seconds
    logger.info(
        f"Echo spacing: {np.mean(np.diff(TEs))*1e3:0.2f} +/- {np.std(np.diff(TEs))*1e3:0.3f}ms"
    )  # display in ms

    # compute dt in seconds
    dt = float(int(round(times.diff().mean().item() * 1e6))) * 1e-6

    # convert fov [m] to [cm]
    fov_cm = torch.tensor(fov).to(trj.device) * 100

    # compute gmax at first echo
    gx = derive_gradient_waveforms(trj / fov_cm, "trj", dt * 1e3)[1]
    gmax = (gx[l_bg[0] : l_end[0], 0, 0]).abs().max().item()  # G/cm

    """
    Delay compensation
    """
    theta1 = torch.zeros((Nte, Nc, Nz)).float()
    theta0 = torch.zeros((Nte, Nc, Nz)).float()
    if use_delay_comp:
        # Reference line
        ref_ind = torch.where(ky_inds == (Ny - 1) / 2)[0].item()
        ksp_ref = ksp_data[:, ref_ind : ref_ind + 1]  # Nt 1 Nc Nz
        trj_ref = trj[:, ref_ind, 0:1] / Nx  # Nt 1

        theta1 = theta1.to(device)
        theta0 = theta0.to(device)

        # rough estimate with low oversampling
        delay_per_slc = torch.zeros((Nz,), device=device).float()
        for zi, ze in batch_iterator(Nz, batch_size):
            delay_per_slc[zi:ze] = epi_grad_delay(
                to_dev(ksp_ref[..., zi:ze]),
                to_dev(trj_ref),
                to_dev(dcf),
                Nx,
                fov[0] * 100, # [cm]
                gmax,
                oversamp=100,
                phase_mask_threshold=0.2,
            )[-1]
        delay_per_slc.nan_to_num_(0.0)
        delay_rough = torch.mean(delay_per_slc).item()
        logger.info(f"Computed rough delay: {delay_rough:0.3f} us")

        # Shift trj_ref
        tTraj = (np.arange(trj_ref.shape[0]) + 1) * dt * 1e6  # us
        interp_func = interp1d(
            tTraj, tonp(trj_ref), axis=0, kind="linear", fill_value="extrapolate"
        )
        trj_ref_shifted = interp_func(tTraj - delay_rough)

        # Shift main trj
        interp_func_rec = interp1d(
            tTraj, tonp(trj), axis=0, kind="linear", fill_value="extrapolate"
        )
        trj_recon = to_dev(interp_func_rec(tTraj - delay_rough))

        # fine-tuned gradient delay with higher oversampling
        delay_ft_per_slc = torch.zeros((Nz,), device=device).float()
        for zi, ze in batch_iterator(Nz, batch_size):
            theta1[:, :, zi:ze], theta0[:, :, zi:ze], delay_ft_per_slc[zi:ze] = epi_grad_delay(
                to_dev(ksp_ref[..., zi:ze]),
                to_dev(trj_ref_shifted),
                to_dev(dcf),
                Nx,
                fov[0] * 100, # [cm]
                gmax,
                oversamp=250,
                phase_mask_threshold=0.2,
                robust_mode = False,
            )
        delay_ft_per_slc.nan_to_num_(0.0)
        delay_ft = torch.mean(delay_ft_per_slc).item()
        logger.info(f"Fine-tuned delay: {delay_ft:0.3f} us")
        trj_ref_shifted = trj_ref_shifted * Nx  # back to cycles/image
    else:
        trj_recon = trj

    """
    FS KT Reconstruction
    """
    logger.info("Running recons...")
    Nt = len(l_bg)
    xind = torch.arange(Nx) - Nx // 2

    trj = to_dev(trj_recon)
    dcf = to_dev(dcf)
    theta1 = to_dev(theta1)
    theta0 = to_dev(theta0)
    xind = to_dev(xind)

    ksp_cart = torch.zeros((Nt, Nz, Nc, Nx, Ny), dtype=torch.complex64, device=device)

    def ref_phase_correct(img_cart_data: torch.Tensor, t: int) -> torch.Tensor:
        # Apply reference 0th and 1st order phase correction in Kx for given echo
        theta1_gradient = einsum(theta1[t], xind, "Nc Nz, Nx -> Nx Nc Nz")
        phase_corr = torch.exp(1j * (theta1_gradient + theta0[t][None,]))  # Nx Nc Nz
        return img_cart_data * phase_corr[:, None]  # Nx Ny Nc Nz

    # EPTI Gridding Reconstruction
    nufft = default_nufft((Nx,))

    for t in tqdm(range(Nt), f"EPTI Gridding"):
        t_slc = slice(l_bg[t], l_end[t])

        trj_ = trj[None, t_slc].repeat(Nz, 1, 1, 1)  # Nz Nro Ny 2

        dcf_ = dcf[None, None, t_slc, None]  # Nz Nc Nro Ny

        ksp_ = to_dev(ksp_data[t_slc].permute(3, 2, 0, 1))  # Nz Nc Nro Ny

        # Batch over Ny
        ksp_ = ksp_.permute(0, 1, 3, 2)  # Nz Nc Ny Nro
        dcf_ = dcf_.permute(0, 1, 3, 2)
        trj_ = trj_[:, :, 0, 0:1]

        img_cart_ = nufft.adjoint(ksp_ * dcf_, trj_).permute(3, 2, 1, 0)  # Nx Ny Nc Nz

        img_cart_ = ref_phase_correct(img_cart_, t).permute(3, 2, 1, 0)  # Nz Nc Ny Nx

        # Re-form kspace
        ksp_cart_ = fft(img_cart_, (Nx,)).permute(0, 1, 3, 2)  # Nz Nc Nx Ny

        ksp_cart[t, :, :, :, ky_inds] = ksp_cart_

    return ksp_cart, TEs


def grappa_epti_2d(
    ksp_cart: Complex[torch.Tensor, "Nt Nz Nc Nx Ny"],
    Ry: int,
    ky_inds: Float[torch.Tensor, "Ny_shots"],
    grappa_cfg: EPTI_GRAPPA_Params = EPTI_GRAPPA_Params(),
    batch_size: Optional[int] = None
) -> Complex[torch.Tensor, "Nt Nc Nx Ny Nz"]:
    """
    Convert cartesian kspace to gridded image data with GRAPPA to fill in missing lines.

    Parameters
    ----------
    ksp_cart : torch.Tensor
        EPTI data in shape (Nt, Nz, Nc, Nx, Ny), where Nz is the number of slices, Nc is the number of coils,
        Nx is the number of readout points, and Ny is the number of phase encode points.
    Ry : int
        Acceleration factor in phase encode dimension. If Ry > 1, will run GRAPPA reconstruction.
    ky_inds : torch.Tensor
        Indices, shape (Ny_shots,), ranging from [0, Ny-1], describing collected index of each phase encode.
    grappa_cfg : EPTI_GRAPPA_Params
        Configuration for GRAPPA reconstruction, for if Ry>1. See `EPTI_GRAPPA_Params`.

    Returns
    -------
    Complex[torch.Tensor, "Nt Nc Nx Ny Nz"]
        Coil image reconstructions in shape (Nt, Nc, Nx, Ny, Nz).
    """

    to_dev = get_totorch(ksp_cart.device)
    Nx, Ny = ksp_cart.shape[-2:]

    if grappa_cfg.enable and Ry > 1:
        logger.info(f"Running R={Ry} GRAPPA...")

        # Need to do this to prevent GRAPPA from over-training on high-resolution kspace
        if grappa_cfg.cal_center_only:
            # Remove fully sampled center lines
            _, calib_slc = segment_calibration(ksp_cart[0, 0])
            calib_slc_full = (slice(None), slice(None), *calib_slc)
            ksp_calib_full = ksp_cart[calib_slc_full].clone()

            # Reduced Nx region
            Nx_cent_start = (Nx - grappa_cfg.Nx_calib) // 2
            Nx_slc = slice(Nx_cent_start, Nx_cent_start + grappa_cfg.Nx_calib)
            ksp_calib = ksp_calib_full[:, :, :, Nx_slc, :].clone()

            # denoise calib region to help GRAPPA fit
            ksp_calib = temporal_denoise_moving_average(
                ksp_calib, window_len=grappa_cfg.denoise_window_len
            )

            # Undersampled region
            ksp_sampled = ksp_cart[..., ky_inds[0] :: Ry].clone()
            ksp_cart = torch.zeros_like(ksp_cart)
            ksp_cart[..., ky_inds[0] :: Ry] = ksp_sampled

            # GRAPPA reconstructions
            ksp_cart = grappa(
                to_dev(ksp_cart),
                (1, Ry),
                grappa_cfg.kernel_size,
                calib=ksp_calib,
                lamda_tik=grappa_cfg.lamda_tik,
                batch_size = batch_size,
            )

            # Restore fully sampled region
            ksp_cart[calib_slc_full] = ksp_calib_full
        else:
            # Use full calibration
            ksp_cart = grappa(
                to_dev(ksp_cart), (1, Ry), grappa_cfg.kernel_size, lamda_tik=grappa_cfg.lamda_tik,
                batch_size = batch_size,
            )

    img_cart = ifft(ksp_cart, (Nx, Ny)).permute(0, 2, 3, 4, 1)  # Nt Nc Nx Ny Nz

    return img_cart


def _reconstruct_epti_2d_batch(
    ksp_data: Complex[torch.Tensor, "Nt Ny_shot Nc Nz"],
    trj: Float[torch.Tensor, "Nt Ny_shots d"],
    dcf: Float[torch.Tensor, "Nt"],
    times: Float[torch.Tensor, "Nt"],
    im_size: Tuple[int, int],
    fov: Tuple[float, float],
    Ry: int,
    ky_inds: Optional[Float[torch.Tensor, "Ny_shots"]] = None,
    use_delay_comp: bool = True,
    grappa_cfg: EPTI_GRAPPA_Params = EPTI_GRAPPA_Params(),
    neg: bool = False,
    image_eddy_correct: bool = False,
    cmap_args: dict = dict(),
    eddy_args: dict = dict(fit_method="sh", mag_thresh=0.15),
) -> Tuple[Complex[torch.Tensor, "Nt Nc Nx Ny Nz"], Float[torch.Tensor, "Nt"]]:
    """
    Batch call.
    """

    ksp_cart, TEs = grid_epti_2d(
        ksp_data, trj, dcf, times, im_size, fov, ky_inds, use_delay_comp
    )

    if neg:
        ksp_cart = ksp_cart.flip(3).clone()

    # GRAPPA recon
    img_cart = grappa_epti_2d(ksp_cart, Ry, ky_inds, grappa_cfg=grappa_cfg)

    # Cleanup odd/even phase
    if image_eddy_correct:
        mps = get_coil_sensitivites(img_cart, **cmap_args)

        recons = einsum(img_cart, mps.conj(), "Nt Nc Nx Ny Nz, Nc Nx Ny Nz -> Nt Nx Ny Nz")

        # Residual odd/even phase estimation
        eddy_phase = correct_epti_odd_even_recon_phase(recons, **eddy_args)[0]

        # apply to img_cart now
        sgns = torch.ones((recons.shape[0],), device=recons.device) * 0.5
        sgns[1::2] *= -1
        img_cart = (
            img_cart * torch.exp(-1j * einsum(eddy_phase, sgns, "..., Nt -> Nt ..."))[:, None]
        )

    return img_cart, TEs


def reconstruct_epti_2d(
    ksp_data: Complex[torch.Tensor, "Nt Ny_shot Nc Nz"],
    trj: Float[torch.Tensor, "Nt Ny_shots d"],
    dcf: Float[torch.Tensor, "Nt"],
    times: Float[torch.Tensor, "Nt"],
    im_size: Tuple[int, int],
    fov: Tuple[float, float],
    Ry: int,
    ky_inds: Optional[Float[torch.Tensor, "Ny_shots"]] = None,
    use_delay_comp: bool = True,
    grappa_cfg: EPTI_GRAPPA_Params = EPTI_GRAPPA_Params(),
    neg: bool = False,
    image_eddy_correct: bool = False,
    slice_batch_size: int = 10,
    cmap_args: dict = dict(),
    eddy_args: dict = dict(fit_method="sh", mag_thresh=0.15),
    device: Optional[torch.device] = None,
) -> Tuple[Complex[torch.Tensor, "Nte Nc Nx Ny Nz"], Float[torch.Tensor, "Nt"]]:
    """
    Reconstruct FS KT EPTI data with desired ablations.

    Parameters
    ----------
    ksp_data : torch.Tensor
        EPTI data in shape (Nt, Ny_shot, Nc, Nz), where Ny_shot is just the shots collected (not zero filled)
        i.e., Ny_shot <= Ny.
    trj : torch.Tensor
        Trajectory [cycles/image], shape (Nt, Ny_shots, 2), i.e. scaled [-N/2, N/2]
    dcf : torch.Tensor
        DCF shape (Nt,), for trimming out each echo
    times : torch.Tensor
        Sampled timepoints [sec], shape (Nt,)
    im_size : Tuple[int, int]
        Full matrix size (Nx, Ny)
    fov : Tuple[float, float]
        field of view in (x, y) in [m]
    Ry : int
        Acceleration factor in phase encode dimension
    ky_inds : Optional[torch.Tensor]
        Indices, shape (Ny_shots,), ranging from [0, Ny-1], describing collected index of each phase encode
    use_delay_comp : bool
        Whether to use odd/even echo delay compensation + 0/1st order odd/even phase correction based on reference line.
    grappa_cfg : EPTI_GRAPPA_Params
        Configuration for GRAPPA reconstruction, for if Ry>1.
    neg : bool
        Dictates if collected data is negative polarity. If True, will flip the kspace data along readout dimension.
    image_eddy_correct : bool
        If true, runs additional image-space odd/even phase correction on the reconstructed images.
        Requires coil map estimation. Args for this can be specified in `cmap_args` and `eddy_args`.

    Returns
    -------
    Tuple[Complex[torch.Tensor, "Nte Nc Nx Ny Nz"], Float[torch.Tensor, "Nt"]]
        Gridded (grappa-filled) kspace in shape (Nt, Nc, Nx, Ny, Nz) and echo times [sec] shape (Nt,)
    """
    if device is None:
        device = ksp_data.device

    Nc, Nz = ksp_data.shape[-2:]

    # Normal processing - fast computation
    if Nz <= slice_batch_size:
        return _reconstruct_epti_2d_batch(
            ksp_data.to(device),
            trj,
            dcf,
            times,
            im_size,
            fov,
            Ry,
            ky_inds=ky_inds,
            use_delay_comp=use_delay_comp,
            grappa_cfg=grappa_cfg,
            neg=neg,
            image_eddy_correct=image_eddy_correct,
            cmap_args=cmap_args,
            eddy_args=eddy_args,
        )

    # Batch processing
    ksp_cart, TEs = grid_epti_2d(
        ksp_data.to(device), trj, dcf, times, im_size, fov, ky_inds, use_delay_comp, batch_size=slice_batch_size,
    )
    if neg:
        ksp_cart = ksp_cart.flip(3).clone()
    # GRAPPA recon
    img_cart = grappa_epti_2d(ksp_cart, Ry, ky_inds, grappa_cfg=grappa_cfg, batch_size=slice_batch_size)
    # Cleanup odd/even phase
    if image_eddy_correct:
        # remove verbose kwarg from cmap_args
        cmap_args_copy = deepcopy(cmap_args)
        cmap_args_copy.pop("verbose", None)
        mps = get_coil_sensitivites(img_cart, verbose=True, **cmap_args_copy)

        recons = einsum(img_cart, mps.conj(), "Nt Nc Nx Ny Nz, Nc Nx Ny Nz -> Nt Nx Ny Nz")

        # Residual odd/even phase estimation
        eddy_phase = correct_epti_odd_even_recon_phase(recons, **eddy_args)[0]

        # apply to img_cart now
        sgns = torch.ones((recons.shape[0],), device=recons.device) * 0.5
        sgns[1::2] *= -1
        for zi, ze in batch_iterator(Nz, slice_batch_size):
            img_cart[..., zi:ze] = (
                img_cart[..., zi:ze] * torch.exp(-1j * einsum(eddy_phase[..., zi:ze], sgns, "..., Nt -> Nt ..."))[:, None]
            )
        
    return img_cart, TEs


def temporal_denoise_moving_average(
    x: Complex[torch.Tensor, "Nt ..."],
    window_len: Optional[int] = 5,
    mag: bool = False,
    verbose: bool = False,
) -> Complex[torch.Tensor, "Nt ..."]:
    """
    Simple way to denoise time images using a moving average filter.
    But keeps each echo centered around the time point.
    This is to preserve B0 and T2* evolution exactly.
    """
    if window_len is None or window_len <= 1:
        return x

    assert window_len % 2 == 1, "window_len must be odd"

    x_avg = torch.zeros_like(x)
    N = x.shape[0]
    pbar = tqdm(total=N, desc="Moving average", disable=not verbose)
    for i in range(N):
        # keep echoes centered around i
        if i < window_len // 2:
            i_start = 0
            width = i - i_start
            i_end = min(N, i + width + 1)
        elif i > N - window_len // 2 - 1:
            i_end = N
            width = i_end - 1 - i
            i_start = max(0, i - width)
        else:
            i_start = max(0, i - window_len // 2)
            i_end = min(N, i + window_len // 2 + 1)
        if mag:
            x_avg[i] = x[i_start:i_end].abs().mean(dim=0) * torch.exp(1j * x[i].angle())
        else:
            x_avg[i] = x[i_start:i_end].mean(dim=0)
        pbar.update(1)
    return x_avg


def get_coil_sensitivites(
    img_cart: Complex[torch.Tensor, "Nt Nc Nx Ny Nz"],
    im_size: Optional[Tuple[int, int]] = None,
    N_acs: int = 25,
    esp_crop_thresh: float = 0.95,
    maps_time_indices=[0, 1, 2],  # TEs to use for coil maps
    device: Optional[torch.device] = None,
    sets_of_maps: int = 1,
    fit_3d: bool = False,
    Npad_3d = 0,  # pad in z for 3d fitting
    verbose: bool = False,
    fill_mask_holes_2d: bool = False, # fill in missing holes
    custom_3d_crop_hook: Optional[callable] = None,
    cpu_last_part: bool = False,
    return_eig_3d: bool = False,
    kernel_batch_size_2d: Optional[int] = 6,
) -> Complex[torch.Tensor, "Nc Nx Ny Nz"]:
    """
    Compute coil sensitivities from the reconstructed EPTI data.

    Parameters
    ----------
    img_cart : torch.Tensor
        EPTI reconstructions in shape (Nt, Nc, Nx, Ny, Nz)
    N_acs : int
        Number of auto-calibration lines to use for coil sensitivity estimation.
    esp_crop_thresh : float
        Threshold for cropping the ESPIRiT maps.
    maps_time_indices : list
        List of time indices to use for coil map estimation, e.g., [0, 1, 2] for the first three echoes.
    device : Optional[torch.device]
        Device to move the output coil maps to. If None, uses the device of img_cart
    verbose : bool
        Whether to show progress bar and logging information.

    Returns
    -------
    Complex[torch.Tensor, "Nc Nx Ny Nz"]
        Coil sensitivity maps in shape (Nc, Nx, Ny, Nz).
    """
    
    Nt, Nc, Nx, Ny, Nz = img_cart.shape
    if device is None:
        device = img_cart.device
    if im_size is None:
        im_size = (Nx, Ny)

    img_cart = torch.mean(img_cart[maps_time_indices].abs(), dim=0) * torch.exp(1j * img_cart[maps_time_indices[0]].angle())
    
    if fit_3d:
        logger.info("Estimating 3D sensitivity maps...")
        acs = acs_from_ksp(fft(img_cart, o_im_shape=(Nx, Ny, Nz + Npad_3d*2)), N_acs, ndim=3).to(device)

        torch.cuda.empty_cache()
        gc.collect()

        mps, eig = csm_from_espirit(
            acs, (*im_size, Nz + Npad_3d*2), verbose=True, crp=None, # coil_batch_size=1,
            sets_of_maps=sets_of_maps,
            cpu_last_part=cpu_last_part,
        )
        if Npad_3d > 0:
            eig = eig[..., Npad_3d:-Npad_3d]
            mps = mps[..., Npad_3d:-Npad_3d]

        # reduce if cropping 
        if custom_3d_crop_hook is not None:
            mps, eig = custom_3d_crop_hook(mps, eig)
        elif esp_crop_thresh is not None:
            if sets_of_maps > 1:
                mps = mps * (eig[:, None,] > esp_crop_thresh)
            else:
                mps = mps * (eig[None,] > esp_crop_thresh)

        if return_eig_3d:
            return mps, eig
    else:
        logger.info("Estimating 2D sensitivity maps...")
        img_cart = img_cart.moveaxis(-1, 0).to(device)  # z in first dim
        acs = acs_from_ksp(fft(img_cart, o_im_shape=(Nx, Ny)), N_acs, ndim=2)
        mps = torch.zeros((Nc, *im_size, Nz), dtype=torch.complex64, device=device)
        pbar = tqdm(range(Nz), desc="Coil Sensitivity Estimation", disable=not verbose)
        for z in range(Nz):
            mps_, eig_ = csm_from_espirit(
                acs[z], 
                im_size, 
                verbose=False, 
                crp=None, 
                sets_of_maps=sets_of_maps,
                kernel_batch_size = kernel_batch_size_2d,
            )
            eig_ = (eig_ > esp_crop_thresh)
            if fill_mask_holes_2d:
                eig_ = torch.from_numpy(binary_fill_holes(eig_.cpu())).to(mps_.device)
            mps[..., z] = mps_ * eig_[None,].float()
            pbar.update(1)


    return mps


def get_t2s_map(
    recons: Complex[torch.Tensor, "Nt Nx Ny Nz"],
    TEs: Float[torch.Tensor, "Nt"],  # seconds
    eps: float = 1e-3,
    mag_thresh: float = 0.02,
    max_t2s: Optional[float] = None,  # Maximum T2* value in ms
) -> Float[torch.Tensor, "Nx Ny Nz"]:
    """
    Estimate T2* map from EPTI data using a monoexponential fit.

    Parameters
    ----------
    recons: torch.tensor
        EPTI reconstructions in shape (Nt, Nx, Ny, Nz)
    TEs: torch.tensor
        Echo times in seconds, shape (Nt,)
    eps: float
        Regularization parameter for pseudo-inverse
    mag_thresh: float
        Threshold for magnitude to consider a pixel as signal for fitting
    max_t2s: Optional[float]
        Maximum T2* value in ms. If provided, will clip T2* values to this maximum.

    Returns
    -------
    t2s: torch.tensor
        Estimated T2* map in ms, in shape (Nx, Ny, Nz)
    """

    to_dev = get_totorch(recons.device)
    S = recons.abs()
    T, X, Y, Z = S.shape
    tt = to_dev(TEs * 1000)  # in ms

    mask = S.max(dim=0).values > S.max() * mag_thresh
    S[:, ~mask] = torch.nan

    log_S = torch.log(S).reshape(T, -1)  # Npix x T x 1

    A = torch.vstack([tt, torch.ones_like(tt)]).T

    ATA_inv = torch.linalg.pinv(A.T @ A + eps * torch.eye(2, device=recons.device)) @ A.T

    params = ATA_inv @ log_S  # 2 x Npix

    t2s = -1.0 / params[0, :]

    t2s = t2s.reshape(X, Y, Z)

    t2s[torch.isnan(t2s)] = 0  # Set NaNs to zero

    if max_t2s is not None:
        t2s = torch.clip(t2s, 0, max=max_t2s)

    return t2s


def correct_epti_odd_even_recon_phase(
    recons: Complex[torch.Tensor, "Nt ..."],
    mode: Literal["mean", "first"] = "mean",
    fit_method: Optional[Literal["poly", "sh", "gaussian"]] = "poly",
    mag_thresh: float = 0.1,
    sh_fit_order: int = 3,
    poly_fit_order: int = 4,
):
    """
    Remove the mean phase difference between odd and even echoes in EPTI reconstructions.

    Parameters
    ----------
    recons: torch.tensor
        EPTI recons in shape (Nt, *im_shape)
    mode: str
        selection of odd/even lines for computation, either 'mean' or 'first'
    fit_method: str
        Method for fitting phase difference, either 'poly' or 'sh' or None
    mag_thresh: float
        Threshold for magnitude to consider a pixel as signal for fitting
    sh_fit_order: int
        If fit_method is 'sh', order of spherical harmonics fit
    poly_fit_order: int
        If fit_method is 'poly', order of polynomial fit

    Returns
    -------
    phase_diff: torch.tensor
        Estimated phase difference in shape (*im_shape)
    recons_corr: torch.tensor
        recons with phase correction applied
    """

    Nt = recons.shape[0]

    assert mode in ["mean", "first"], "mode must be either 'mean' or 'first'"

    Nest = 1 if mode == "first" else np.ceil(Nt / 2).astype(int) - 1

    # estimate phase difference
    phase_diff = []
    for i in range(Nest):
        pos_shots = recons[2 * i] * recons[2 * i + 2]
        neg_shots = recons[2 * i + 1] * recons[2 * i + 1]
        phase_diff.append(torch.angle(pos_shots / neg_shots) / 2)
    phase_diff = torch.stack(phase_diff, dim=0)
    phase_diff[torch.isnan(phase_diff)] = 0.0  # Replace NaNs with zeros
    phase_diff = torch.mean(phase_diff, dim=0)

    # smooth estimate with some fitting function
    if fit_method is not None:
        signal_mask = recons[0].abs() > mag_thresh * recons[0].abs().quantile(0.90)
        support_mask = recons[0].abs() > 0.0

        if fit_method == "poly":
            phase_diff = spatial_polynomial_fit(
                phase_diff,
                ndim=len(recons.shape[1:]),
                order=poly_fit_order,
                mask=signal_mask,
                svd_thresh=0.9999,
                return_full=True,
                add_cross_terms=True,
            )
        elif fit_method == "sh":
            im_size = recons.shape[1:]
            coords = gen_grd(im_size).to(phase_diff.device)

            # edge case for single slice data
            ss_edge_case = False
            if len(im_size) == 3 and im_size[2] == 1:
                ss_edge_case = True
                coords = coords[:, :, 0, :2]
                signal_mask = signal_mask[:, :, 0]
                phase_diff = phase_diff[:, :, 0]

            phase_diff = spatial_spherical_harmonic_fit(
                phase_diff,
                coords,
                mask=signal_mask,
                device=phase_diff.device,
                order=sh_fit_order,
                verbose=False,
            )[1]

            if ss_edge_case:
                phase_diff = phase_diff[:, :, None]

        elif fit_method == "gaussian":
            # smooth spatial filtering
            phase_diff = phase_diff * support_mask
            gaussian_filter_size = [n / 50 for n in phase_diff.shape]
            if phase_diff.ndim == 2:
                median_filter_size = [5, 5]
            else:
                fs_z = min(max(1, phase_diff.shape[2] // 5), 5)
                median_filter_size = [5, 5, fs_z]
            phase_diff = spatial_filter(
                phase_diff, 
                phase_diff.shape,
                gaussian_filter_size=gaussian_filter_size,
                median_filter_size=median_filter_size,
            )
            phase_diff = phase_diff * support_mask * signal_mask
        else:
            raise ValueError(f"Unknown fit method {fit_method}, must be 'poly' or 'sh'")

        phase_diff *= support_mask

    # apply phase difference to odd lines to correct
    Npair = np.ceil(Nt / 2).astype(int)
    sgns = torch.tensor([1 / 2, -1 / 2] * (Npair))[:Nt].to(recons.device)

    recons_corr = recons * torch.exp(-1j * einsum(phase_diff, sgns, "..., t -> t ..."))

    return phase_diff, recons_corr


def extract_epti_eddy_currents(
    gt_imgs: torch.Tensor,
    TEs: torch.Tensor,
    B0: torch.Tensor,
    remove_mean: bool = False,
    mag_thresh: float = 0.1,
    pre_filter_phase: bool = True,
    fit_method: Optional[Literal["sh", "poly"]] = "sh",
    poly_fit_order: int = 4,
    sh_fit_order: int = 3,
    batch_size: int = 64,
    time_filter_sigma: Optional[float] = 3.0,
    custom_mask: Optional[torch.Tensor] = None, # e.g. brain mask from fsl
    debug: bool = False,
) -> torch.Tensor:
    """
    Extract temporally remaining residual eddy currents from EPTI data

    Parameters
    ----------
    gt_imgs : torch.tensor
        Ground truth images in shape (Nt, *im_shape)
    TEs : torch.tensor
        Echo times in seconds, in shape (Nt,)
    B0 : torch.tensor
        B0 field map in shape (*im_shape)
    poly_fit_order : int
        order of polynomial fit for phase difference estimation
        None for no polynomial fit

    Returns
    -------
    eddy_phases : torch.tensor
        Estimated eddy current phase residuals in shape (Nt, *im_shape)
    eddy_phases_mean : torch.tensor
        Mean eddy current phase that is removed from eddy phases, shape (*im_shape)
    """

    assert fit_method in ["poly", "sh", None], "fit_method must be either 'poly', 'sh' or None"

    to_dev = get_totorch(gt_imgs.device)

    # annoying single-slice edge case to fix
    ss_edge_case_outer = False
    if len(B0.shape) == 3 and B0.shape[-1] == 1:
        ss_edge_case_outer = True
        gt_imgs = gt_imgs[..., 0]
        B0 = B0[..., 0]

    # use last timepoint for signal mask, since we don't want to fit parts
    signal_mask = gt_imgs[-1].abs() > mag_thresh * np.percentile(tonp(gt_imgs[-1].abs()), 90)
    # where b0 is bad but not captured well
    if custom_mask is not None:
        assert custom_mask.shape == gt_imgs[-1].shape
        signal_mask = torch.bitwise_and(signal_mask, custom_mask.clone() > 0)

    # use first timepoitn for support
    support_mask = gt_imgs[0].abs() > 0.0

    ndim = signal_mask.ndim

    Nt = gt_imgs.shape[0]
    TEs_rel = to_dev(TEs - TEs[0])
    B0 = to_dev(B0)

    # compute eddy currents as the bgnd phase residuals after removing B0 phase
    eddy_phases = torch.angle(
        gt_imgs
        * torch.exp(-1j * torch.angle(gt_imgs[0][None,]))
        * torch.exp(1j * 2 * torch.pi * einsum(B0, TEs_rel, "..., t -> t ..."))
    )

    if debug:
        eddy_intermediates = {}
        eddy_intermediates["Raw"] = eddy_phases.clone()

    # denoise phase
    if pre_filter_phase:
        # filter time dimension
        if time_filter_sigma is not None:
            eddy_phases = to_dev(
                gaussian_filter1d(tonp(eddy_phases), sigma=time_filter_sigma, axis=0)
            )

        eddy_phases = spatial_filter(
            eddy_phases * signal_mask[None,],
            eddy_phases.shape[1:],
            gaussian_filter_size=0.5,
            median_filter_size=(5, 5, 1) if ndim == 3 else (5, 5),
        )

        if debug:
            eddy_intermediates["Prefiltered"] = eddy_phases.clone()

    if fit_method == "poly":
        # polynomial fitting
        eddy_phases = (
            spatial_polynomial_fit(
                eddy_phases,
                ndim,
                poly_fit_order,
                signal_mask,
                svd_thresh=0.99999,
                return_full=True,
                in_place=True,
                verbose=True,
            )
            * support_mask[None,]
        )

        # smooth along time dimension
        if time_filter_sigma is not None:
            eddy_phases = to_dev(
                gaussian_filter1d(tonp(eddy_phases), sigma=time_filter_sigma, axis=0)
            )

        if debug:
            eddy_intermediates["Poly fit"] = eddy_phases.clone()

    elif fit_method == "sh":
        # fitting coords
        im_size = eddy_phases.shape[1:]
        coords = gen_grd(im_size).to(eddy_phases.device)

        # Handle fitting problem for single-slice data
        ss_edge_case = False
        if len(im_size) == 3 and im_size[2] == 1:
            ss_edge_case = True
            coords = coords[:, :, 0, :2]
            support_mask = support_mask[:, :, 0]
            ndim_fit = 2
        else:
            ndim_fit = len(im_size)

        DSHT = DiscreteSphericalHarmonicTransform(
            coords,
            ndim=ndim_fit,
            default_mask=signal_mask,
            subsample_factor=1,
            sh_order=sh_fit_order,
        )

        coeffs_sh = torch.zeros((Nt, DSHT.Nbases))
        for iL, iR in batch_iterator(Nt, batch_size):
            img_batch = to_dev(eddy_phases[iL:iR])
            coeffs_sh[iL:iR] = DSHT(img_batch).cpu()

        # optional time dimension filtering
        if time_filter_sigma is not None:
            coeffs_sh = to_dev(
                gaussian_filter1d(coeffs_sh.cpu().numpy(), sigma=time_filter_sigma, axis=0)
            )

        for iL, iR in batch_iterator(Nt, batch_size):
            eddy_phases[iL:iR] = to_dev(
                DSHT.adjoint(to_dev(coeffs_sh[iL:iR])).cpu() * support_mask[None,].cpu()
            )

        if ss_edge_case:
            eddy_phases = eddy_phases[:, :, None]

        if debug:
            eddy_intermediates["SH fit"] = eddy_phases.clone()

    # remove mean
    if remove_mean:
        eddy_phases_mean = torch.mean(eddy_phases, dim=0, keepdim=True)
        eddy_phases -= eddy_phases_mean

        if debug:
            for key, val in eddy_intermediates.items():
                eddy_intermediates[key] = val - eddy_phases_mean

    if ss_edge_case_outer:
        eddy_phases = eddy_phases[..., None]
        if debug:
            for key, val in eddy_intermediates.items():
                eddy_intermediates[key] = val[..., None]

    if debug:
        return eddy_phases, eddy_intermediates
    else:
        return eddy_phases


def build_kt_ss_epti_2d(
    ksp_cal: torch.Tensor,
    trj_cal: torch.Tensor,
    dcf_cal: torch.Tensor,
    times_cal: torch.Tensor,
    Nx: int,
    Ny: int,
    theta1: Optional[torch.Tensor] = None,
    theta0: Optional[torch.Tensor] = None,
    dry_run: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    From single-shot EPTI, build kt-space data for calibration

    Parameters
    ----------
    ksp_cal : torch.Tensor
        Calibration k-space data, shape (*batch_dims, Nc, Nz, Nt)
    trj_cal : torch.tensor
        Trajectory in k-space, shape (Nt, 2), scaled [-N/2, N/2]
    dcf_cal : torch.tensor
        Density compensation factor, shape (Nt,)
    times_cal : torch.Tensor
        array of sampled timepoints, in shape (Nt,)
    Nx : int
        Number of points sampled in x
    Ny : int
        Number of points sampled in y
    theta1 : torch.Tensor
        1st order phase correction for EPI, (Nt, Nc, Nz), optional. see epi_1d_nufft
    theta0 : torch.Tensor
        0th order phase correction for EPI, (Nt, Nc, Nz), optional. see epi_1d_nufft

    Returns
    -------
    ksp_kt : torch.Tensor
        Cartesian kt-space data, shape (*batch_dims, Nte, Nz, Nc, Nx, Ny)
    temporal_waveforms_kt : Sequence[torch.Tensor]
        Returned times for each echo, shape (Nte,)
    """

    Nc, Nz, Nt = ksp_cal.shape[-3:]
    batch_dims = ksp_cal.shape[:-3]
    ksp_cal = ksp_cal.reshape(-1, Nc, Nz, Nt)
    B = ksp_cal.shape[0]

    l_bg, l_end, l_esp, Nte, l_init = setup_epi_timings(dcf_cal.cpu().numpy())

    # Get Y line info
    echo_inds = (l_bg + l_end) // 2
    y_inds = torch.round(trj_cal[echo_inds, 1]).int()
    y_inds = y_inds - y_inds.min()
    ymin, ymax = y_inds.min().item(), y_inds.max().item()

    ycent = y_inds[torch.argmin((y_inds - ((ymin + ymax) / 2)).abs())]
    echo_edge_locs = torch.where((y_inds == ymin) | (y_inds == ymax))[0]
    echo_begin_locs = echo_edge_locs[:-1]
    echo_end_locs = echo_edge_locs[1:] + 1

    Nte = len(echo_end_locs)

    logger.info(f"Extracted a total of {Nte} echos from SS EPTI.")

    # Bulid sparse KT matrix from existing lines
    ksp_kt = torch.zeros((B, Nc, Nz, Nx, Ny, Nte), dtype=torch.complex64, device=ksp_cal.device)
    time_kt = torch.zeros((Nte,), dtype=times_cal.dtype, device=ksp_cal.device)
    time_kt_full = torch.zeros((Nte, Nx, Ny), dtype=times_cal.dtype, device=ksp_cal.device)

    for i in range(B):
        if not dry_run:
            ksp_ = ksp_cal[i].permute(2, 0, 1)[:, None, :, :]  # Nt 1 Nc Nz

            # Grid kspace
            ksp_cart_ = epi_1d_nufft(
                ksp_,
                trj_cal[:, 0:1] / Nx,
                dcf_cal,
                Nx,
                l_bg=l_bg,
                dcf_scale=True,
                l_end=l_end,
                theta1=theta1,
                theta0=theta0,
                verbose=False,
                debug=False,
            ).permute(
                2, 1, 3, 0
            )  # Nc Nz Nx Nte

        # Fill in KT
        for j in range(Nte):
            for t in range(echo_begin_locs[j].item(), echo_end_locs[j].item()):
                if not dry_run:
                    ksp_kt[i, ..., y_inds[t], j] = ksp_cart_[..., t].clone()

                # print(y_inds[t])
                time_kt_full[j, :, y_inds[t]] = times_cal[(l_bg[t] + l_end[t]) // 2]

                if y_inds[t] == ycent:
                    time_kt[j] = times_cal[(l_bg[t] + l_end[t]) // 2]


    ksp_kt = ksp_kt.permute(0, 5, 2, 1, 3, 4)  # B Nte Nz Nc Nx Ny

    # expand batch dims
    if len(batch_dims) > 0:
        ksp_kt = ksp_kt.reshape(*batch_dims, *ksp_kt.shape[1:])
    else:
        ksp_kt = ksp_kt[0]

    return ksp_kt, time_kt, time_kt_full
