import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d, median_filter
from torchkbnufft import KbInterp, KbInterpAdjoint

from ..utils import get_totorch, tonp


def compute_dcf(
    trj,
    im_size,
    device=None,
    max_iter=30,
    width=4,
    n=6,
    grid_oversamp=1.25,
    verbose=True,
) -> torch.Tensor:
    """
    Compute DCF using TorchKB as backend.

    Parameters
    ----------
    trj : torch.tensor
        Kspace coordinates in shape (*trj_shape, d) in cycles/image
    im_size : tuple
        Image shape, length d
    device : torch.device, optional
        Device to run the computation on, by default None
    max_iter : int, optional
        Maximum number of iterations, by default 30
    width : int, optional
        Width of the Kaiser-Bessel kernel, by default 4
    n : int, optional
        Number of points for interp, by default 6
    grid_oversamp : float, optional
        Grid oversampling factor, by default 1.25
    lamda_l2 : float, optional
        L2 regularization parameter for CG, by default 1e-8
    mode : str, optional
        'pipe_menon' or 'CG', by default 'pipe_menon'
    verbose : bool, optional
        Print progress, by default True

    Returns
    -------
    torch.tensor
        Density compensation function in shape trj_shape
    """

    if device is None:
        device = torch.device("cpu")

    to_dev = get_totorch(device)

    trj = to_dev(trj)

    # decide on grid oversamp
    grid_size = [int(grid_oversamp * i) for i in im_size]

    # Set up interpolators
    n_shift = to_dev([i // 2 for i in im_size])
    KBIA = KbInterpAdjoint(
        im_size, grid_size=grid_size, kbwidth=width, numpoints=n, device=device, n_shift=n_shift
    )
    KBI = KbInterp(
        im_size, grid_size=grid_size, kbwidth=width, numpoints=n, device=device, n_shift=n_shift
    )

    trj_shape = trj.shape[:-1]
    Ntrj = np.prod(trj_shape)
    im_size_arr = torch.tensor(im_size).float().to(device)
    omega = trj.float() / (im_size_arr) * 2 * np.pi
    omega = omega.reshape(Ntrj, -1).T
    omega = omega[None,]  # 1 x d x Ntrj

    G = lambda x: KBIA(x, omega)
    GH = lambda x: KBI(x, omega)

    w = torch.ones((1, 1, Ntrj), dtype=trj.dtype).to(torch.complex64)
    w = to_dev(w)

    pbar = tqdm(total=max_iter, desc="PipeMenonDCFTorch", disable=not verbose)
    for _ in range(max_iter):
        GHGw = GH(G(w))
        w /= torch.abs(GHGw)
        resid = torch.abs(GHGw - 1).max().item()
        pbar.set_postfix(resid="{0:.2E}".format(resid))
        pbar.update()
    pbar.close()

    if verbose and len(im_size) == 2:
        plt.figure()
        Gw = G(w).abs().cpu().squeeze()
        Gw = torch.fft.fftshift(torch.fft.fftshift(Gw, dim=0), dim=1)
        plt.imshow(Gw, cmap="gray", vmin=0, vmax=np.percentile(Gw, 90))
        plt.colorbar()
        plt.title(f"PSF for Pipe-menon DCF, n_iter={max_iter}")

    # rearrange w
    w = w.squeeze().reshape(trj_shape)

    # scale to max 1
    w = w.abs() / w.abs().max()

    return w


def dcf_extrap(dcf: np.ndarray, fit_slc: slice, extrap_slc: slice):
    """
    Given dcf of shape (Nt, Npe):
    - fit a line to the fit_slc
    - extrapolate the line to the extrap_slc
    - return the extrapolated dcf
    """
    x = np.arange(dcf.shape[0])
    xfit = x[fit_slc]
    ofs = np.ones_like(xfit)
    A = np.vstack([xfit, ofs]).T
    b = dcf[fit_slc, :]
    m, c = np.linalg.lstsq(A, b, rcond=None)[0]
    dcf_fit = x[extrap_slc, None] * m[None,] + c[None,]
    dcf_extrapolated = np.concatenate([dcf[: extrap_slc.start], dcf_fit], axis=0)
    return dcf_extrapolated


def compute_dcf_wrapper(trj, im_size, device_idx="cpu", plot=False, extrap=True, verbose = False, max_iter = 50, nmed=None, sigma=None) -> np.ndarray:
    """
    Wrapper to compute DCF with pipe menon
    and then smooth with filters + extrapolate on weird edge behaviour
    seen at end of spirals.
    """
    assert trj.ndim == 3, "expect (Nt, Npe, d) trajectory"
    Nt = trj.shape[0]

    dcf_raw = tonp(
        compute_dcf(
            trj[..., :2], # only do on 2D part of spiral 
            max_iter=max_iter,
            grid_oversamp=1.75,
            width=4,
            im_size=(im_size[0], im_size[1]),
            device=device_idx,
            verbose=verbose,
        )
    )

    # heuristics for filtering that worked on 25k sample spiral
    if nmed is None:
        nmed = int(Nt / 25000 * 100)
    if sigma is None:
        sigma = Nt / 25000 * 50

    # Filter
    dcf = gaussian_filter1d(median_filter(dcf_raw, (nmed, 1)), sigma, axis=0)

    # fix weird edge behavior
    if extrap:
        dcf_final = dcf_extrap(
            dcf, slice(int(Nt * 0.65), int(Nt * 0.85)), slice(int(Nt * 0.8), None)
        )
    else:
        dcf_final = dcf

    # final filter
    dcf_final = gaussian_filter1d(median_filter(dcf_final, (nmed, 1)), sigma, axis=0)

    # scaling
    scale = np.max(dcf_final)
    dcf_final /= scale
    dcf_raw /= scale
    dcf /= scale

    if plot:
        fig, ax = plt.subplots(1, 1)
        ax.plot(dcf_raw[:, 0], "g", alpha=0.4, label="raw")
        ax.plot(dcf[:, 0], "r", alpha=0.6, label="filtered")
        if extrap:
            ax.plot(dcf_final[:, 0], "b", label="extrapolated")
        else:
            ax.plot(dcf_final[:, 0], "b", label="final")
        ax.legend()
        ax.set_title("DCF Design")

    assert isinstance(dcf_final, np.ndarray)

    return dcf_final
