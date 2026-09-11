"""
Helpers for processing EPI Data
"""

from math import ceil
from typing import Literal, Optional, Sequence, Union

import numpy as np
import torch
from jaxtyping import Complex, Float
from loguru import logger
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from tqdm import tqdm

from mr_util.utils import fft, ifft, resize

from ..recon.nufft import default_nufft
from ..recon.linops import linop
from ..utils import batch_iterator, get_totorch, tonp


def extract_echo_timings(dcf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get index timings of phase encodes for an EPI or EPTI Shot

    Parameters
    ----------
    dcf : np.ndarray
        Density compensation function for EPI in shape (Nt,)

    Returns
    -------
    l_bg : np.ndarray
        Beginning of each echo in shape (Nte,)
    l_end : np.ndarray
        End of each echo in shape (Nte,)
    l_esp : np.ndarray
        Echo times in shape (Nte,)
    """

    # find start of echo using the dcf
    s = np.diff(np.sign(dcf))
    s_bg_val = s[np.where(s != 0)[0][0]]

    # inds of start of each echo
    l_bg = np.where(s == s_bg_val)[0]

    # inds of end of each echo
    l_end = np.where(s == -s_bg_val)[0] + 1

    # length of each echo
    l_esp = l_bg - np.roll(l_bg, 1, axis=0)
    l_esp[0] = l_end[0] - l_bg[0]

    return l_bg, l_end, l_esp


def setup_epi_timings(dcf: Union[np.ndarray, Sequence[np.ndarray]]) -> tuple:
    """
    Get timings for all grad and dcf shots

    Parameters
    ----------
    dcf : np.ndarray
        Density compensation functions as a list of (Nt,)arrays
    Returns
    -------
    l_bg : np.ndarray
        Beginning of each echo either as list of (Nte,) arrays or a single (Nte,) array
    l_end : np.ndarray
        End of each echo either as list of (Nte,) arrays or a single (Nte,) array
    l_esp : np.ndarray
        Echo spacing lengths either as list of (Nte,) arrays or a single (Nte,) array
    Nte : int
        Number of echoes per shot as int or list of ints
    l_init : int
        Initial times for each echo as int or list of ints
    """

    if isinstance(dcf, np.ndarray):
        dcf = [dcf]

    l_bg, l_end, l_esp, Nte, l_init = [], [], [], [], []

    for dcf_ in dcf:
        l_bg_, l_end_, l_esp_ = extract_echo_timings(dcf_)
        l_bg.append(l_bg_)
        l_end.append(l_end_)
        l_esp.append(l_esp_)
        Nte.append(len(l_bg_))
        l_init.append(l_bg_[0])

    if len(dcf) == 1:
        l_bg = l_bg[0]
        l_end = l_end[0]
        l_esp = l_esp[0]
        Nte = Nte[0]
        l_init = l_init[0]

    return l_bg, l_end, l_esp, Nte, l_init


def ghost_compute_correlation_method_subfunc(
    x1: Complex[torch.Tensor, "... N"],
    x2: Complex[torch.Tensor, "... N"],
    phase_mask_threshold: float = 0.1,
) -> tuple[Float[torch.Tensor, "..."], Float[torch.Tensor, "..."]]:
    """
    Ghost correction between 2 EPI lines

    Parameters
    ----------
    x1 : torch.Tensor
        Batch of lines 1 in shape (..., N)
        Lines 1 should be the mean of (line_prev, line_post) w.r.t line 2
    x2 : torch.Tensor
        Batch of lines 2 in shape (..., N)
    phase_mask_threshold : float
        Threshold for phase mask

    Returns
    -------
    const_phase_diff : torch.Tensor
        Constant phase difference between x1 and x2 in shape (...)
    x1_shift_opt : torch.Tensor
        Optimal shifts for x1 in shape (...)

    First line x1 can be corrected as:
    `x1_corr = x1_shifted * torch.exp(-1j * const_phase_diff)`
    """

    assert x1.shape == x2.shape, "x1 and x2 must have the same shape"
    is_batched = True
    if len(x1.shape) == 1:
        is_batched = False
        x1 = x1[None, :]
        x2 = x2[None, :]
    batch_dims = x1.shape[:-1]
    N = x1.shape[-1]
    B = np.prod(batch_dims)
    x1 = x1.reshape(B, N)
    x2 = x2.reshape(B, N)

    # Step 1: optimal shift
    cross_corr = ifft(fft(x1, (N,)) * fft(x2, (N,)).conj(), (N,))
    x1_shift_opt = N // 2 - torch.argmax(torch.abs(cross_corr), dim=-1)

    # Step 2: correct shift in line 1
    idx = torch.arange(N, device=x1.device).expand(B, N)
    idx_shift = (idx - x1_shift_opt[:, None]) % N
    x1_shifted = torch.gather(x1, dim=1, index=idx_shift)

    # Step 3: compute phase differnce weighted by mags
    phase_diffs = torch.angle(x1_shifted / x2)

    # Mask region by magnitude
    x1s_abs = torch.abs(x1_shifted)
    phase_mask = x1s_abs > phase_mask_threshold * torch.amax(x1s_abs, dim=-1, keepdim=True)

    # Apply weighted sum
    w = torch.where(phase_mask, x1s_abs, torch.zeros_like(x1s_abs))
    const_phase_diff = torch.sum(w * phase_diffs, dim=-1) / torch.sum(w, dim=-1).clamp(min=1e-6)

    # reshape
    if is_batched:
        const_phase_diff = const_phase_diff.reshape(batch_dims)
        x1_shift_opt = x1_shift_opt.reshape(batch_dims)
    else:
        const_phase_diff = const_phase_diff.squeeze().item()
        x1_shift_opt = x1_shift_opt.squeeze().item()

    return const_phase_diff, x1_shift_opt


def epi_1d_nufft(
    ksp_1d: Complex[torch.Tensor, "Nro_full Nref Nc Nz"],
    trj_1d: Float[torch.Tensor, "Nro 1"],
    dcf: Float[torch.Tensor, "Nro"],
    Nx: int,
    dcf_scale: bool = True,
    l_bg: Optional[Float[np.ndarray, "Nte"]] = None,
    l_end: Optional[Float[np.ndarray, "Nte"]] = None,
    theta1: Optional[Float[torch.Tensor, "Nt Nc Nz"]] = None,
    theta0: Optional[Float[torch.Tensor, "Nt Nc Nz"]] = None,
    verbose: bool = True,
    debug: bool = False,
) -> Complex[torch.Tensor, "Nt Nz Nc Nx"]:
    """
    Approximate 0-1st order gradient delay correction

    Parameters
    ----------
    ksp_1d : torch.tensor
        Reference kspace data in shape (Nro', Nref, Nc, Nz),
        Note: Nro' can be longer than Nro but is assumed to start at the same timpepoint as trj_ref and dcf
    trj_1d : torch.tensor
        Reference trajectory in shape (Nro, 1), scaled [-1/2, 1/2]
    dcf : torch.tensor
        Density compensation function in shape (Nro,)
    Nx : int
        1d image size in units of pixels
    theta1, theta0: Optional torch.tensors
        (Nt, Nc, Nz) phase correction for each echo. these are the phase corrections in 0 and 1st order computed
        from gradient delay ghost correction.
    l_bg, l_end : Optional np.ndarrays
        Beginnings and ends of each echo in shape (Nte,). If None, will be computed from dcf
    dcf_scale: bool
        Scale dcf to prevent gain through NUFFT(NUFFT.H(ksp))

    Returns
    -------
    kcart : torch.tensor
        Cartesian kspace data in shape (Nt, Nz, Nc, Nx)
    """

    Nro_ksp, Nref, Nc, Nz = ksp_1d.shape
    Nro_trj = trj_1d.shape[0]

    assert Nref == 1, "only single reference shot supported"
    if l_bg is not None:
        assert l_end is not None, "l_end must be provided if l_bg is provided"

    # Get temporal information from DCF
    if l_bg is None:
        l_bg, l_end, _, Nt, _ = setup_epi_timings(tonp(dcf))
    else:
        Nt = len(l_bg)

    icart = torch.zeros((Nt, Nz, Nc, Nx), dtype=torch.complex64, device=ksp_1d.device)

    nufft = default_nufft((Nx,))

    # Estimate DCF scales
    if dcf_scale:

        # scale to max val of 1
        dcf = dcf / torch.max(dcf)

        dcf_scale_value = None

        # first check if dcfs are all the same
        slcs = [slice(l_bg_, l_end_) for (l_bg_, l_end_) in zip(l_bg, l_end)]
        dcf_slcs = torch.stack([dcf[slc] for slc in slcs], dim=0)

        # look at absolute kspace position in case of flips
        trj_slcs = torch.stack([trj_1d[slc, 0] for slc in slcs], dim=0).abs()

        dcfs_same = torch.isclose(dcf_slcs - dcf_slcs[0:1], dcf_slcs * 0).all().item()
        trjs_same = torch.isclose(trj_slcs - trj_slcs[0:1], trj_slcs * 0).all().item()

        if dcfs_same and trjs_same:
            # If same for all TEs, then use the same DCF scale for all TEs. Otherwise compute per TE.
            dcf_unscaled = dcf[slcs[0]]
            trj_ = nufft.rescale_trajectory(trj_1d[None, slcs[0]] * Nx)
            dcf_scaled = nufft(nufft.adjoint(dcf_unscaled[None, :], trj_), trj_)[0].abs()
            dcf_scale_value = torch.mean(dcf_scaled)
            if verbose:
                logger.info(
                    f"DCF scale mean: {dcf_scale_value.item():0.2f} (min: {torch.min(dcf_scaled).item():0.2f}, max: {torch.max(dcf_scaled).item():0.2f})"
                )

    # 1D NUFFT each echo to the same size
    for j in tqdm(range(Nt), desc="grad delay echoes", leave=False):

        te_slc = slice(l_bg[j], l_end[j])

        if l_end[j] > min(Nro_ksp, Nro_trj):
            break

        ksp_ = ksp_1d[te_slc, 0, :, :].permute(2, 1, 0)  # Nz Nc Necho

        trj_ = nufft.rescale_trajectory(trj_1d[None, te_slc].repeat(Nz, 1, 1) * Nx)  # Nz Necho 1

        dcf_ = dcf[te_slc]  # Necho

        if dcf_scale:
            if dcf_scale_value is not None:
                dcf_ = dcf_ / dcf_scale_value
            else:
                dcf_scale_ = nufft(nufft.adjoint(dcf_[None, None], trj_), trj_).abs().mean()
                dcf_ = dcf_ / dcf_scale_
                if verbose:
                    logger.info(f"DCF scale for TE {j}: {dcf_scale_.item()}")

        kref_ = nufft.adjoint(ksp_ * dcf_[None, None, :], trj_)  # Nz Nc Nx

        # debug accuracy of 1d nufft
        if debug and (j == 0):
            import matplotlib.pyplot as plt

            plt.close("all")
            ksp_hat = nufft(kref_, trj_)
            sc = ksp_ / ksp_hat

            # look at average over coils
            trj_plot = trj_[:, :, 0].cpu().T
            trj_plot_grid = np.repeat((np.arange(Nx) - Nx // 2)[:, None], Nz, axis=1)
            ksp_plot = ksp_.abs().mean(1).cpu().T
            ksp_hat_plot = ksp_hat.abs().mean(1).cpu().T
            ksp_grid_plot = fft(kref_, (Nx,)).abs().mean(1).cpu().T
            sc_plot = sc.abs().mean(1).cpu().T
            dcf_plot = dcf_.cpu()

            plt.figure(figsize=(15, 7))

            plt.plot(trj_plot[:, 0], ksp_plot[:, 0], "r")
            plt.plot(trj_plot[:, 0], ksp_hat_plot[:, 0], "g")
            plt.plot(trj_plot_grid[:, 0], ksp_grid_plot[:, 0], "b*")
            plt.legend(["orig ksp", "NUFFT(NUFFT.H(ksp))", "FFT(NUFFT.H(ksp)"], loc="upper right")
            plt.plot(trj_plot, ksp_plot, "r")
            plt.plot(trj_plot, ksp_hat_plot, "g")
            plt.plot(trj_plot_grid, ksp_grid_plot, "b*")

            # plot sc on right side axis
            ax2 = plt.gca().twinx()
            ax2.plot(trj_plot[:, 0], sc_plot[:, 0], "k")
            ax2.plot(trj_plot, dcf_plot, "k--", alpha=0.5)
            plt.legend(["red/green ratio", "dcf"], loc="upper left")
            ax2.plot(trj_plot, sc_plot, "k")
            plt.show()

        icart[j] = kref_

    # add phase correction
    if theta0 is not None or theta1 is not None:

        phase_corr = torch.zeros_like(icart)

        if theta0 is not None:
            theta0 = theta0.permute(0, 2, 1)  # Nt Nz Nc
            phase_corr += theta0[..., None]
        if theta1 is not None:
            theta1 = theta1.permute(0, 2, 1)
            xind = torch.arange(Nx) - Nx // 2
            xind = xind.to(theta1.device)
            phase_corr += theta1[..., None] * xind[None, None, None, :]

        icart = icart * torch.exp(1j * phase_corr)

    # back to fourier
    kcart = fft(icart, o_im_shape=(Nx,))

    return kcart


def epi_grad_delay(
    ksp_ref: Complex[torch.Tensor, "Nro Nref Nc Nz"],
    trj_ref: Float[torch.Tensor, "Nro 1"],
    dcf: Float[torch.Tensor, "Nro"],
    Nx: int,
    fov: float,
    Gmax: float,
    l_bg: Optional[Float[np.ndarray, "Nte"]] = None,
    l_end: Optional[Float[np.ndarray, "Nte"]] = None,
    dcf_scale: bool = False,
    oversamp: int = 5,
    edge_handle: Literal["extrapolate", "nearest"] = "extrapolate",
    phase_mask_threshold: float = 0.1,
    median_filter_z_size: int = 3,
    median_filter_coil_size: int = 5,
    max_batch_size: int = 5000,
    robust_mode: bool = False,
) -> tuple[
    Float[torch.Tensor, "Nte Nc Nz"], Float[torch.Tensor, "Nte Nc Nz"], Float[torch.Tensor, "Nz"]
]:
    """
    Approximate 0-1st order gradient delay correction

    Parameters
    ----------
    ksp_ref : torch.tensor
        Reference kspace data in shape (Nro_full, Nref, Nc, Nz)
    trj_ref : torch.tensor
        Reference trajectory in shape (Nro, 1), scaled [-1/2, 1/2]
    dcf : torch.tensor
        Density compensation function in shape (Nro)
    l_bg : np.ndarray
        Beginning of each echo in shape (Nte,)
    l_end : np.ndarray
        End of each echo in shape (Nte,)
    Nx : int
        Image size in x
    Gmax: float
        max gradient amplitude in G/cm
    fov: float
        Field of view in x in cm
    dcf_scale : bool
        Scale dcf to max value
    oversamp : int
        Oversampling factor for NUFFT
    edge_handle : str
        Edge handling for gradient delay correction, either 'extrapolate' or 'nearest'
    phase_mask_threshold : float
        Threshold for phase mask
    median_filter_z_size : int
        max width of median filter for z dimension
    median_filter_coil_size : int
        max width of median filter for coil dimension
    robust_mode : bool
        If True, assume the true odd/even ghost theta0/theta1 are constant in magnitude
        (alternating in sign with echo parity) across the echo train, and robustly collapse
        the per-echo local estimates onto that single value per (coil, slice) via a median.
        This rejects echoes (typically early ones) where fast-decaying eddy-current curvature
        leaks into the local 3-echo ghost estimate, at the cost of not tracking any genuine
        slow drift in the ghost phase across the echo train. Overrides `edge_handle`.

    Returns
    -------
    theta1 : torch.tensor
        Estimated 1st order phase correction in shape (Nt, Nc, Nz), in rad
    theta0 : torch.tensor
        Estimated 0th order phase correction in shape (Nt, Nc, Nz), in rad
    grad_delay : torch.tensor
        Estimated bulk gradient delay per slice in us, in shape (Nz,)
    """

    if dcf_scale:
        raise NotImplementedError("dcf scaling not yet implemented")

    assert edge_handle in ["extrapolate", "nearest"]

    Nc, Nz = ksp_ref.shape[2:4]

    # Compute time info
    if l_bg is None:
        assert l_end is None, "l_end must be provided if l_bg is provided"
        l_bg, l_end, _, Nt, _ = setup_epi_timings(tonp(dcf))
    else:
        Nt = len(l_bg)

    if Nt <= 4 and edge_handle == "extrapolate":
        # edge handle must be nearest
        edge_handle = "nearest"
        logger.warning(f"Nt <= 4, resorting to nearest edge handling")

    # 1D Nufft each echo to cartesianize
    kref = epi_1d_nufft(ksp_ref, trj_ref, dcf, Nx, dcf_scale=False, l_bg=l_bg, l_end=l_end)

    # Oversample for grad delay computation
    kref = ifft(kref, (Nx,))
    kref = fft(kref, o_im_shape=(Nx * oversamp,))

    # Nx_oversamp Nt Nc Nz
    kref = kref.permute(0, 2, 1, 3)  # Nt Nc Nz Nx_oversamp

    # Batched computation of 0/1st order delay compenation, per slice/coil/timepoint
    theta1 = torch.zeros((Nt, Nc, Nz), dtype=torch.float64)
    theta0 = torch.zeros((Nt, Nc, Nz), dtype=torch.float64)
    Tbatch = ceil((Nt * Nc * Nz) / max_batch_size)
    x1 = (kref[:-2].clone() + kref[2:].clone()) / 2
    x2 = kref[1:-1].clone()
    pbar = tqdm(total=Nt - 2, desc="grad delay theta computation")
    for ts, te in batch_iterator(Nt - 2, Tbatch):
        phase_diff, x1_shift_opt = ghost_compute_correlation_method_subfunc(
            x1[ts:te], x2[ts:te], phase_mask_threshold=phase_mask_threshold
        )
        theta1[ts + 1 : te + 1, :, :] = (
            -1 * x1_shift_opt * np.pi / (oversamp * Nx)
        )  # shift line 2 to line 1, in fraction of image
        theta0[ts + 1 : te + 1, :, :] = phase_diff / 2
        pbar.update(te - ts)
    pbar.close()

    if robust_mode:
        # theta0[t]/theta1[t] were each estimated from echo t vs. the average of its two
        # opposite-polarity neighbors, so a constant-magnitude odd/even ghost term alternates
        # sign with echo parity. De-alternate to turn that into a constant (for the genuine
        # ghost) plus whatever non-constant residual leaked in (e.g. fast-decaying eddy
        # curvature, worst in the early echoes). Take the median across echoes of the
        # de-alternated series to robustly recover just the constant part, then re-alternate
        # to rebuild theta0/theta1 for every echo (this also covers the t=0/t=Nt-1 edges
        # directly, so no separate edge handling is needed).
        parity = torch.arange(Nt, device=theta0.device) % 2
        sign_t = torch.where(parity == 0, 1.0, -1.0).to(theta0.dtype)[:, None, None]  # Nt 1 1
        valid = slice(1, Nt - 1)  # only echoes with an actual local estimate (edges are 0)

        theta0_robust = torch.median(theta0[valid] * sign_t[valid], dim=0).values  # Nc Nz
        theta1_robust = torch.median(theta1[valid] * sign_t[valid], dim=0).values  # Nc Nz

        theta0 = theta0_robust[None, :, :] * sign_t
        theta1 = theta1_robust[None, :, :] * sign_t

    # Edge Handling
    elif edge_handle == "extrapolate":

        def theta_extrapolate(thetai):
            to_dev = get_totorch(thetai.device)
            Nt = thetai.shape[0]
            even_inds = slice(2, -1, 2)
            odd_inds = slice(1, -1, 2)
            Neven = len(np.arange(Nt)[even_inds])
            Nodd = len(np.arange(Nt)[odd_inds])

            if Neven < 2:
                # resort to nearest
                thetai[0] = thetai[2]
            else:
                thetai[0] = to_dev(
                    interp1d(
                        np.arange(Neven) + 1,
                        tonp(thetai[even_inds]),
                        kind="linear",
                        fill_value="extrapolate",
                        axis=0,
                    )(0)
                )

            if Nt % 2 == 0:
                end_inds = odd_inds
                Nend = Nodd
            else:
                end_inds = even_inds
                Nend = Neven

            if Nend < 2:
                thetai[-1] = thetai[-3]
            else:
                thetai[-1] = to_dev(
                    interp1d(
                        np.arange(Nend),
                        tonp(thetai[end_inds]),
                        kind="linear",
                        fill_value="extrapolate",
                        axis=0,
                    )(Nend)
                )

            return thetai

        theta0 = theta_extrapolate(theta0)
        theta1 = theta_extrapolate(theta1)
    elif edge_handle == "nearest":
        theta0[0], theta1[0] = theta0[2], theta1[2]
        theta0[-1], theta1[-1] = theta0[-3], theta1[-3]

    # Add a median filter over coil (and possibly z) dimension
    if (median_filter_coil_size > 1) or (median_filter_z_size > 1):
        median_filter_size = (1, min(median_filter_coil_size, Nc), min(median_filter_z_size, Nz))
        to_dev = get_totorch(theta0.device)
        theta0 = to_dev(median_filter(tonp(theta0), size=median_filter_size))
        theta1 = to_dev(median_filter(tonp(theta1), size=median_filter_size))

    # Compute Delay per Slice.
    delay_scale = Nx / (2 * torch.pi * fov * (Gmax * 1e-4) * 42.577)  # us / rad
    grad_delay = -1 * torch.sign(theta1[0, 0, :]) * theta1.abs().mean(0).mean(0) * delay_scale  # us

    return theta1, theta0, grad_delay


def cartesianize_epi(
    ksp: Complex[torch.Tensor, "Nc Nz Nt Npe"],
    trj: Float[torch.Tensor, "Nt Npe d"],
    dcf: Float[torch.Tensor, "Nt Ne"],
    im_shape: tuple,
    theta1: Optional[Float[torch.Tensor, "Nt Nc Nz"]] = None,
    theta0: Optional[Float[torch.Tensor, "Nt Nc Nz"]] = None,
    flip_y: Optional[bool] = True,
) -> Complex[torch.Tensor, "Nc Nx Ny Nz"]:
    """
    Convert EPI kspace to cartesian using 1D NUFFT along each readout, with possible 0 and 1st order phase correction.

    Parameters
    ----------
    ksp : torch.tensor
        EPI kspace data in shape (Nc, Nz, Nt, Npe)
    trj : torch.tensor
        EPI trajectory in shape (Nt, Npe, d), scaled [-N/2, N/2]
    dcf : torch.tensor
        Density compensation function in shape (Nt, Npe)
    im_shape : tuple
        Cartesian image shape (Nx, Ny)
    theta1 : torch.tensor
        1st order phase correction in shape (Nt, Nc, Nz), in rad, if known
    theta0 : torch.tensor
        0th order phase correction in shape (Nt, Nc, Nz), in rad, if known
    flip_y : bool
        True to flip phase encodes across y axis

    Returns
    -------
    im_cart : torch.tensor
        Cartesian image data in shape (Nc, Nx, Ny, Nz)
    """

    Nx, Ny = im_shape
    Nc, Nz, _, Npe = ksp.shape

    ksp_cart = torch.zeros((Nc, Nx, Ny, Nz), dtype=torch.complex64, device=ksp.device)

    for i in range(Npe):

        ksp_ = ksp[..., i].permute(2, 0, 1)[:, None, :, :]  # Nt 1 Nc Nz

        ksp_cart_ = epi_1d_nufft(
            ksp_, trj[:, i, 0:1] / Nx, dcf[:, i], Nx, theta1=theta1, theta0=theta0
        )

        ksp_cart[:, :, i::Npe, :] = ksp_cart_.permute(2, 3, 0, 1)

    # flip PEs
    if flip_y:
        ksp_cart = ksp_cart.flip(2).clone()

    return ksp_cart

class CartesianSenseLinop2d(linop):
    def __init__(
        self,
        mps: torch.Tensor,  # C X Y Z
        B: int,
        mask: torch.Tensor,  # X Y Z
        ksp_size: Optional[Sequence[int]] = None,
    ):
        """
        For EPI correction with SENSE.

        Batched cartesian sense linop where Z dimension is not ffted.

        Parameters
        ----------
        mps : torch.Tensor
            Multi-coil sensitivity maps of shape (C, X, Y, Z)
        B : int
            Batch size
        mask : torch.Tensor
            Cartesian mask of shape (X, Y, Z)
        ksp_size : Optional[Sequence[int]], optional
            Size of the k-space, by default is the same as image size
        """

        assert mps.ndim == 4

        self.Nc = mps.shape[0]
        self.Nz = mps.shape[-1]
        self.im_size = mps.shape[1:-1]

        if ksp_size is not None:
            self.fft_size = ksp_size
        else:
            self.fft_size = self.im_size

        self.mask = mask
        self.mps = mps
        self.B = B
        self.ishape = (B, *self.im_size, self.Nz)
        self.oshape = (B, self.Nc, *self.fft_size, self.Nz)

        super().__init__(self.ishape, self.oshape)

    def forward(self, x, **kwargs):
        """
        Runs the forward model.
        Args:
            x (torch.Tensor): input image of shape self.im_size_in or (B, *self.im_size_in).

        Returns:
            torch.Tensor: The output tensor after applying the forward operation.,
            shape (B, Nc, *fft_size, Nz)
        """

        x = x[:, None] * self.mps[None, :]
        x = x.moveaxis(-1, 0)
        x = fft(x, self.im_size)
        x = x.moveaxis(0, -1)
        x = resize(x, (self.B, self.Nc, *self.fft_size, self.Nz))
        y = x * self.mask[None, None]
        return y

    def adjoint(self, y, **kwargs):
        """
        Runs the conjugate forward model.
        Args:
            ksp (torch.Tensor): input k-space of shape (self.n_coils, *self.im_size) or
                (B, self.n_coils, *self.im_size).

        Returns:
            torch.Tensor: The output tensor after applying the conjugate forward operation.
        """
        y = y * self.mask[None, None]
        y = resize(y, (self.B, self.Nc, *self.im_size, self.Nz))
        y = y.moveaxis(-1, 0)
        x = ifft(y, self.im_size)
        x = x.moveaxis(0, -1)
        x = torch.sum(x * torch.conj(self.mps), dim=1)
        return x

    def normal(self, x, **kwargs):
        """
        Computes the normal operator A^H A more memory-efficiently.
        Args:
            x (torch.Tensor): input image of shape self.im_size_in.

        Returns:
            torch.Tensor: The output tensor after applying the normal operator.
        """
        return self.adjoint(self.forward(x))
