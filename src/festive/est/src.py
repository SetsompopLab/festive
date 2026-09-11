import gc
from time import perf_counter
from typing import Optional, Tuple
from einops import einsum
from math import ceil

import numpy as np
import torch
from jaxtyping import Complex, Float, Bool
from loguru import logger
from tqdm import tqdm

from mr_util.interp import interp1d_complex

from ..recon.nufft import sigpy_nufft
from ..utils import get_totorch


def create_festive_kernel(kernel_widths: tuple, dk: float = 1.0, flatten: bool = False):
    """
    Create an n-dimensional grid of evenly spaced points centered at zero.

    Parameters:
    dk (float): Spacing between points.
    kernel_widths (tuple of ints): Length of each grid axis.

    Returns:
    np.ndarray: An n-dimensional grid of points, in shape (*kernel_widths, d)
    """

    for kw in kernel_widths:
        assert kw % 2 == 1, f"All kernel widths must be odd, but got {kernel_widths}"

    ranges = [((torch.arange(kw) - (kw - 1) / 2) * dk) for kw in kernel_widths]
    grids = torch.meshgrid(*ranges, indexing="ij")
    grid_points = torch.stack(grids, axis=-1)

    if flatten:
        grid_points = grid_points.view(-1, len(kernel_widths))

    return grid_points


def epti_interp_to_src_trj(
    recons: Complex[torch.Tensor, "Nte Nc Nz X Y"],
    recons_tt: Float[torch.Tensor, "Nte"],  # seconds
    trj_src: Float[torch.Tensor, "Nrep Nt Npe Nsrc d"],
    trj_tt: Float[torch.Tensor, "Nt"],  # seconds
    batch_size: int = 128,
    interp_twidth: float = 15e-3,  # ms, for range to interp over per point
    interp_backend: str = "torch",  # torch or scipy
    scipy_backend_until: Optional[float] = None,  # If set, use scipy backend up until this time
    device: torch.device = torch.device("cpu"),
    nufft_width: int = 3,
    verbose: bool = False,
) -> Complex[torch.Tensor, "Nc Nslc Nrp Nt Npe Nsrc"]:
    """
    Given time-series recons, interpolate onto the source trajectory.
    """

    if verbose:
        tstart = perf_counter()
        tnufft = 0
        tinterp = 0
        logger.info(f"Starting epti_interp_to_src_trj call with batch size {batch_size}...")

    # Setup
    to_dev = get_totorch(device)
    Nte, Nc, Nslc, Nx, Ny = recons.shape
    im_size = (Nx, Ny)
    Nrp, Nt, Npe, Nsrc, d = trj_src.shape
    trj_src_fwd = trj_src.clone().moveaxis(1, 0)  # (Nt Nrp Npe Nsrc d)
    Nc = recons.shape[1]

    # Find trj in range
    ksp_ext = im_size[0] // 2
    trj_oob = to_dev(trj_src_fwd).norm(p=torch.inf, dim=-1) > ksp_ext
    nufft = sigpy_nufft(im_size, width=nufft_width)
    if nufft_width < 6:
        nufft.beta = nufft.optimal_beta(torch_dev=device)
    trj_src_fwd[trj_oob, :] = trj_src_fwd[trj_oob, :].clamp(-ksp_ext, ksp_ext)

    # Construct all src points for each echo
    to_cpu = get_totorch("cpu")
    interp_to_dev = to_dev if interp_backend == "torch" else to_cpu
    recons_tt = interp_to_dev(recons_tt)
    trj_tt = interp_to_dev(trj_tt)
    trj_tt_st = trj_tt.min().item()
    ksp_src_interp = torch.zeros((Nc, Nslc, Nrp, Nt, Npe, Nsrc), dtype=torch.complex64)
    Nbatch = int(np.ceil(Nt / batch_size))
    pbar = tqdm(total=Nbatch, desc="Forming src data + Interpolating")

    for i in range(Nbatch):
        ts = i * batch_size
        te = min((i + 1) * batch_size, Nt)

        # slice of TEs_rel which will be interpolated over
        tl = trj_tt[ts] - interp_twidth / 2
        tr = trj_tt[te - 1] + interp_twidth / 2
        tl = torch.searchsorted(recons_tt, tl, right=True).item()
        tr = torch.searchsorted(recons_tt, tr, right=True).item()

        if verbose:
            tst = perf_counter()
        ksp_src_raw = []
        for slc_idx in range(Nslc):
            zslc = slice(slc_idx, slc_idx + 1)
            im_batch = to_dev(recons[tl:tr, :, zslc])[None,]
            trj_batch = to_dev(trj_src_fwd[ts:te])[None,]
            ksp_src_batch = nufft(im_batch, trj_batch)[0]
            ksp_src_batch[:, :, :, trj_oob[ts:te]] = 0.0 + 1j * 0.0  # set out of bounds to zero
            ksp_src_raw.append(
                ksp_src_batch.permute(0, 1, 2, 4, 3, 5, 6)
            )  # Nte Nc Nslc Nrp Nt Npe Nsrc
        ksp_src_raw = torch.cat(ksp_src_raw, dim=2)  # Nte Nc Nslc Nrp Nt Npe Nsrc
        if verbose:
            tnufft += perf_counter() - tst

        # interpolate
        if verbose:
            tst = perf_counter()

        # allow use of scipy interpolation backend for just the beginning, since this is usually where error is worst
        if scipy_backend_until is not None and (trj_tt[te - 1] - trj_tt_st) < scipy_backend_until:
            interp_backend_ = "scipy"
            interp_to_dev_ = to_cpu
        else:
            interp_backend_ = interp_backend
            interp_to_dev_ = interp_to_dev

        ksp_src_interp_batch = interp1d_complex(
            interp_to_dev_(ksp_src_raw),
            interp_to_dev_(recons_tt[tl:tr]),
            interp_to_dev_(trj_tt[ts:te]),
            method="cubic",
            backend=interp_backend_,
            mag_phase=False,
            assume_sorted=True,
        )  # Nt_out Nc Nz Nrp Nt_in Nsrc
        for k in range(ksp_src_interp_batch.shape[0]):
            ksp_src_interp[:, :, :, ts + k] = ksp_src_interp_batch[k, :, :, :, k]
        if verbose:
            tinterp += perf_counter() - tst

        pbar.set_description(f"Src Nufft/Interp of {Nte} echoes (tl={tl}, tr={tr})")
        pbar.update(1)
    pbar.close()

    if verbose:
        ttot = perf_counter() - tstart
        logger.info(
            f"Done epti_interp_to_src_trj. Total time: {ttot:0.2f}s (NUFFT: {tnufft:.2f}s, Interp: {tinterp:.2f}s)."
        )

    torch.cuda.empty_cache()
    gc.collect()

    return ksp_src_interp




def _pack_valid_trajectories(
    trj: Float[torch.Tensor, "Nbatch Npoint Nsrc d"],
    valid_mask: Bool[torch.Tensor, "Nbatch Npoint"],
):
    """
    Pack a different number of valid trajectory points per batch into one padded tensor.

    Returns the packed trajectories and indices needed to scatter the result back into
    the original point dimension. Padded trajectory values duplicate point zero and
    should be discarded using the returned indices.
    """

    valid_counts = valid_mask.sum(dim=1)
    Nvalid_max = valid_counts.max().item()
    if Nvalid_max == 0:
        return None

    batch_inds, point_inds = torch.where(valid_mask)
    packed_inds = valid_mask.cumsum(dim=1)[batch_inds, point_inds] - 1

    gather_inds = torch.zeros(
        (trj.shape[0], Nvalid_max),
        dtype=torch.long,
        device=trj.device,
    )
    gather_inds[batch_inds, packed_inds] = point_inds
    trj_packed = torch.gather(
        trj,
        dim=1,
        index=gather_inds[:, :, None, None].expand(-1, -1, trj.shape[-2], trj.shape[-1]),
    )

    return trj_packed, batch_inds, packed_inds, point_inds


def epti_interp_to_src_trj_interp_img_space_fast(
    recons: Complex[torch.Tensor, "Nte Nc Nz X Y"],
    recons_tt: Float[torch.Tensor, "Nte"],  # seconds
    trj_src: Float[torch.Tensor, "Nrep Nt Npe Nsrc d"],
    trj_tt: Float[torch.Tensor, "Nt"],  # seconds
    valid_mask: Bool[torch.Tensor, "Nrep Nt Npe"] = None,
    batch_size: int = 128,
    interp_twidth: float = 15e-3,  # ms, for range to interp over per point
    interp_backend: str = "torch",  # torch or scipy
    scipy_backend_until: Optional[float] = None,  # If set, use scipy backend up until this time
    device: torch.device = torch.device("cpu"),
    nufft_width: int = 3,
    npad_ofs: int = 0,
    verbose: bool = False,
) -> Complex[torch.Tensor, "Nc Nslc Nrp Nt Npe Nsrc"]:
    """
    Faster version that pre-computes the over-sampled grid in image space before interpolation.

    Requires that st_phase and st_phase_lr are not present so kspace only modulates on the temporal
    resolution of the number of echoes.
    """

    if verbose:
        tstart = perf_counter()
        tnufft = 0
        tinterp = 0
        logger.info(f"Starting epti_interp_to_src_trj_fast() call with batch size {batch_size}...")

    # Setup
    to_dev = get_totorch(device)
    Nte, Nc, Nslc, Nx, Ny = recons.shape
    im_size = (Nx, Ny)
    Nrp, Nt, Npe, Nsrc, d = trj_src.shape
    trj_src_fwd = to_dev(trj_src.clone())  # (Nrp Nt Npe Nsrc d)
    if valid_mask is None:
        valid_mask = torch.ones((Nrp, Nt, Npe), dtype=torch.bool, device=device)
    else:
        valid_mask = valid_mask.to(device=device, dtype=torch.bool)

    # Enforce trj in range, or clamp
    ksp_ext_x = max(im_size[0] // 2 - npad_ofs, 1)
    ksp_ext_y = max(im_size[1] // 2 - npad_ofs, 1)
    trj_src_fwd[..., 0] = trj_src_fwd[..., 0] / ksp_ext_x
    trj_src_fwd[..., 1] = trj_src_fwd[..., 1] / ksp_ext_y
    trj_oob = to_dev(trj_src_fwd).norm(p=torch.inf, dim=-1) > 1.0
    trj_src_fwd[trj_oob, :] = trj_src_fwd[trj_oob, :].clamp(-1.0, 1.0)
    trj_src_fwd[..., 0] = trj_src_fwd[..., 0] * ksp_ext_x
    trj_src_fwd[..., 1] = trj_src_fwd[..., 1] * ksp_ext_y

    # Time-major with Nrep/Npe linearized allows each time batch to retain the
    # leading NUFFT batch dimension while dropping invalid trajectory points.
    trj_src_fwd = trj_src_fwd.moveaxis(1, 0).flatten(1, 2)  # (Nt Nrp*Npe Nsrc d)
    valid_mask_fwd = valid_mask.moveaxis(1, 0).flatten(1, 2)  # (Nt Nrp*Npe)

    nufft = sigpy_nufft(im_size, width=nufft_width)
    if nufft_width < 6:
        nufft.beta = nufft.optimal_beta(torch_dev=device)

    # pre-compute oversampled FFT images
    tfft = perf_counter()
    Nxos, Nyos = int(ceil(nufft.oversamp * Nx)), int(ceil(nufft.oversamp * Ny))
    recons_os_fft = torch.zeros((Nte, Nc, Nslc, Nxos, Nyos), dtype=torch.complex64, device=device)
    pbar = tqdm(total=Nslc, desc="Pre-computing oversampled FFT images", leave=False)
    for z in range(Nslc):
        recons_os_fft[:, :, z, :, :] = nufft.forward_FT_only(to_dev(recons[:, :, z, :, :]))
        pbar.update(1)
    pbar.close()
    tfft = perf_counter() - tfft

    # Construct all src points for each echo
    to_cpu = get_totorch("cpu")
    interp_to_dev = to_dev if interp_backend == "torch" else to_cpu
    recons_tt = interp_to_dev(recons_tt)
    trj_tt = interp_to_dev(trj_tt)
    trj_tt_st = trj_tt.min().item()
    ksp_src_interp = torch.zeros((Nt, Nrp * Npe, Nc, Nslc, Nsrc), dtype=torch.complex64)
    Nbatch = int(np.ceil(Nt / batch_size))
    pbar = tqdm(total=Nbatch, desc="Forming src data + Interpolating")

    for i in range(Nbatch):
        ts = i * batch_size
        te = min((i + 1) * batch_size, Nt)

        # slice of TEs_rel which will be interpolated over
        tl = trj_tt[ts] - interp_twidth / 2
        tr = trj_tt[te - 1] + interp_twidth / 2
        tl = torch.searchsorted(recons_tt, tl, right=True).item()
        tr = torch.searchsorted(recons_tt, tr, right=True).item()

        # allow use of scipy interpolation backend for just the beginning, since this is usually where error is worst
        if scipy_backend_until is not None and (trj_tt[te - 1] - trj_tt_st) < scipy_backend_until:
            interp_backend_ = "scipy"
            interp_to_dev_ = to_cpu
        else:
            interp_backend_ = interp_backend
            interp_to_dev_ = interp_to_dev

        # interp recon batch
        if verbose:
            tst = perf_counter()

        recon_slc_batch = interp1d_complex(
            recons_os_fft[tl:tr, :, :],
            interp_to_dev_(recons_tt[tl:tr]),
            interp_to_dev_(trj_tt[ts:te]),
            method="cubic",
            backend=interp_backend_,
            mag_phase=False,
            assume_sorted=True,
        )  # Ntbatch Nc Nz Nx Ny
        recon_slc_batch = to_dev(recon_slc_batch)

        if verbose:
            tinterp += perf_counter() - tst
            tst = perf_counter()

        packed = _pack_valid_trajectories(
            trj_src_fwd[ts:te],
            valid_mask_fwd[ts:te],
        )
        if packed is None:
            pbar.update(1)
            continue
        trj_src_packed, batch_inds, packed_inds, point_inds = packed
        ksp_src_ = nufft.forward_interp_only(
            recon_slc_batch,
            trj_src_packed,
        )  # Ntb Nc Nz Nvalid_max Nsrc


        # Select valid results before transferring to CPU and scatter into Nrep*Npe.
        ksp_src_valid = ksp_src_.moveaxis(3, 1)[batch_inds, packed_inds].cpu()
        ksp_src_interp[ts + batch_inds.cpu(), point_inds.cpu(),] = ksp_src_valid

        if verbose:
            tnufft += perf_counter() - tst

        pbar.set_description(f"Src Nufft/Interp of {Nte} echoes (tl={tl}, tr={tr})")
        pbar.update(1)

    pbar.close()

    # Restore Nc Nslc Nrp Nt Npe Nsrc.
    ksp_src_interp = ksp_src_interp.reshape(Nt, Nrp, Npe, Nc, Nslc, Nsrc)
    ksp_src_interp = ksp_src_interp.permute(3, 4, 1, 0, 2, 5)

    # zero out areas out of bounds
    ksp_src_interp[:, :, trj_oob.cpu()] = 0.0 + 1j * 0.0

    if verbose:
        ttot = perf_counter() - tstart
        logger.info(
            f"EPTI Src Gen time: {ttot:0.2f}s (FFT: {tfft:.2f}s, KB Interp: {tnufft:.2f}s, Interp: {tinterp:.2f}s)."
        )

    torch.cuda.empty_cache()
    gc.collect()

    return ksp_src_interp


def epti_interp_to_src_trj_interp_img_space(
    recons: Complex[torch.Tensor, "Nte Nc Nz X Y"],
    recons_tt: Float[torch.Tensor, "Nte"],  # seconds
    trj_src: Float[torch.Tensor, "Nrep Nt Npe Nsrc d"],
    trj_tt: Float[torch.Tensor, "Nt"],  # seconds
    valid_mask: Bool[torch.Tensor, "Nrp Nt Npe"] = None,
    st_phase: Optional[Float[torch.Tensor, "Nt Npe Nz X Y"]] = None,
    st_phase_lr: Optional[Tuple[Float[torch.Tensor, "B Nt Npe"], Float[torch.Tensor, "B Nz X Y"]]] = None,
    batch_size: int = 128,
    interp_twidth: float = 15e-3,  # ms, for range to interp over per point
    interp_backend: str = "torch",  # torch or scipy
    scipy_backend_until: Optional[float] = None,  # If set, use scipy backend up until this time
    device: torch.device = torch.device("cpu"),
    nufft_width: int = 3,
    npad_ofs: int = 0,
    verbose: bool = False,
) -> Complex[torch.Tensor, "Nc Nslc Nrp Nt Npe Nsrc"]:
    """
    Given time-series recons, interpolate onto the source trajectory.

    This way we can also include a spatio-temporal phase matrix if we want.

    """

    if (st_phase is None) and (st_phase_lr is None):
        if verbose:
            logger.info("Using fast version of epti_interp_to_src_trj_interp_img_space since no source phase modulation required...")
        return epti_interp_to_src_trj_interp_img_space_fast(
            recons,
            recons_tt,
            trj_src,
            trj_tt,
            valid_mask=valid_mask,
            batch_size=batch_size,
            interp_twidth=interp_twidth,
            interp_backend=interp_backend,
            scipy_backend_until=scipy_backend_until,
            device=device,
            nufft_width=nufft_width,
            npad_ofs=npad_ofs,
            verbose=verbose,
        )

    if verbose:
        tstart = perf_counter()
        tnufft = 0
        tinterp = 0
        tdev = 0
        logger.info(f"Starting epti_interp_to_src_trj call with batch size {batch_size}...")

    # Setup
    to_dev = get_totorch(device)
    Nte, Nc, Nslc, Nx, Ny = recons.shape
    im_size = (Nx, Ny)
    Nrp, Nt, Npe, Nsrc, d = trj_src.shape
    trj_src_fwd = to_dev(trj_src.clone())  # (Nrp Nt Npe Nsrc d)
    if valid_mask is None:
        valid_mask = torch.ones((Nrp, Nt, Npe), dtype=torch.bool, device=device)
    else:
        valid_mask = valid_mask.to(device=device, dtype=torch.bool)

    # Enforce trj in range, or clamp
    ksp_ext_x = max(im_size[0] // 2 - npad_ofs, 1)
    ksp_ext_y = max(im_size[1] // 2 - npad_ofs, 1)
    trj_src_fwd[..., 0] = trj_src_fwd[..., 0] / ksp_ext_x
    trj_src_fwd[..., 1] = trj_src_fwd[..., 1] / ksp_ext_y
    trj_oob = to_dev(trj_src_fwd).norm(p=torch.inf, dim=-1) > 1.0
    trj_src_fwd[trj_oob, :] = trj_src_fwd[trj_oob, :].clamp(-1.0, 1.0)
    trj_src_fwd[..., 0] = trj_src_fwd[..., 0] * ksp_ext_x
    trj_src_fwd[..., 1] = trj_src_fwd[..., 1] * ksp_ext_y

    trj_src_fwd = trj_src_fwd.moveaxis(1, 0)  # (Nt Nrp Npe Nsrc d)
    valid_mask_fwd = valid_mask.moveaxis(1, 0)  # (Nt Nrp Npe)

    nufft = sigpy_nufft(im_size, width=nufft_width)
    if nufft_width < 6:
        nufft.beta = nufft.optimal_beta(torch_dev=device)


    # Construct all src points for each echo
    to_cpu = get_totorch("cpu")
    interp_to_dev = to_dev if interp_backend == "torch" else to_cpu
    recons_tt = interp_to_dev(recons_tt)
    trj_tt = interp_to_dev(trj_tt)
    trj_tt_st = trj_tt.min().item()
    # Time-major output makes sparse assignment contiguous before the final permutation.
    ksp_src_interp = torch.zeros((Nt, Nrp, Npe, Nc, Nslc, Nsrc), dtype=torch.complex64)
    Nbatch = int(np.ceil(Nt / batch_size))
    pbar = tqdm(total=Nbatch, desc="Forming src data + Interpolating", disable=not verbose)

    for i in range(Nbatch):
        ts = i * batch_size
        te = min((i + 1) * batch_size, Nt)

        # slice of TEs_rel which will be interpolated over
        tl = trj_tt[ts] - interp_twidth / 2
        tr = trj_tt[te - 1] + interp_twidth / 2
        tl = torch.searchsorted(recons_tt, tl, right=True).item()
        tr = torch.searchsorted(recons_tt, tr, right=True).item()

        # allow use of scipy interpolation backend for just the beginning, since this is usually where error is worst
        if scipy_backend_until is not None and (trj_tt[te - 1] - trj_tt_st) < scipy_backend_until:
            interp_backend_ = "scipy"
            interp_to_dev_ = to_cpu
        else:
            interp_backend_ = interp_backend
            interp_to_dev_ = interp_to_dev

        # interp recon batch
        if verbose:
            tst = perf_counter()

        recon_slc_batch = interp1d_complex(
            to_dev(recons[tl:tr, :, :]),
            interp_to_dev_(recons_tt[tl:tr]),
            interp_to_dev_(trj_tt[ts:te]),
            method="cubic",
            backend=interp_backend_,
            mag_phase=False,
            assume_sorted=True,
        )  # Ntbatch Nc Nz Nx Ny
        recon_slc_batch = to_dev(recon_slc_batch)

        if verbose:
            tinterp += perf_counter() - tst
            tst = perf_counter()

        # Phase modulation differs with Npe, so pack only Nrep for each phase encode.
        # All slices remain image batch dimensions in one NUFFT call.
        batch_tdev = 0
        for p in range(Npe):
            packed = _pack_valid_trajectories(
                trj_src_fwd[ts:te, :, p],
                valid_mask_fwd[ts:te, :, p],
            )
            if packed is None:
                continue
            trj_src_packed, batch_inds, packed_inds, rep_inds = packed

            if st_phase is not None:
                phase = st_phase[ts:te, p]
            else:
                # Provided a low-rank spatial and temporal phase matrix
                phase = einsum(
                    st_phase_lr[0][:, ts:te, p],
                    st_phase_lr[1],
                    "B T, B Z X Y -> T Z X Y",
                )
            im = recon_slc_batch * torch.exp(-1j * to_dev(phase))[:, None,]
            ksp_src_ = nufft(im, trj_src_packed)  # Ntb Nc Nz Nvalid_max Nsrc

            # Select valid results before transferring to CPU.
            if verbose:
                tsd = perf_counter()
            ksp_src_valid = ksp_src_.moveaxis(3, 1)[batch_inds, packed_inds].cpu()
            ksp_src_interp[
                ts + batch_inds.cpu(),
                rep_inds.cpu(),
                p,
            ] = ksp_src_valid
            if verbose:
                batch_tdev += perf_counter() - tsd

        if verbose:
            tnufft += perf_counter() - tst - batch_tdev
            tdev += batch_tdev

        pbar.set_description(f"Src Nufft/Interp of {Nte} echoes (tl={tl}, tr={tr})")
        pbar.update(1)
   
    pbar.close()

    # Restore Nc Nslc Nrp Nt Npe Nsrc.
    ksp_src_interp = ksp_src_interp.permute(3, 4, 1, 0, 2, 5)

    # zero out areas out of bounds
    ksp_src_interp[:, :, trj_oob.cpu()] = 0.0 + 1j * 0.0

    if verbose:
        ttot = perf_counter() - tstart
        logger.info(
            f"EPTI Src Gen time: {ttot:0.2f}s (NUFFT: {tnufft:.2f}s, Interp: {tinterp:.2f}s, Dev Transfer: {tdev:.2f}s)."
        )

    torch.cuda.empty_cache()
    gc.collect()

    return ksp_src_interp


def epti_interp_to_src_trj_callable(
    recon_callable: callable,
    trj_src: Float[torch.Tensor, "Nrep Nt Npe Nsrc d"],
    trj_tt: Float[torch.Tensor, "Nt"],  # seconds
    nufft_batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    ksp_ext: Optional[float] = None,
    nufft_width: int = 3,
    verbose: bool = False,
) -> Complex[torch.Tensor, "Nc Nslc Nrp Nt Npe Nsrc"]:
    """
    Given a callable that returns time-series recons, run a NUFFT per timepoint
    to generate data on the source trajectory.

    callable should take in vector of times, and return tensor of shape (Nt, Nc, Nz, X, Y)
    """
    logger.warning("`epti_interp_to_src_trj_callable()` not yet debugged... may not work")
    to_dev = get_totorch(device)

    if verbose:
        tstart = perf_counter()
        print("Starting epti_interp_to_src_trj_callable call.")

    Nc, Nslc, X, Y = recon_callable(to_dev(torch.tensor([0.0]))).shape[1:]
    im_size = (X, Y)
    Nrep, Nt, Npe, Nsrc, d = trj_src.shape
    trj_src_fwd = trj_src.clone().moveaxis(1, 0)  # (Nt Nrep Npe Nsrc d)

    # Find trj in range
    if ksp_ext is None:
        ksp_ext = im_size[0] // 2
    trj_oob = trj_src_fwd.norm(p=torch.inf, dim=-1) > ksp_ext
    nufft = sigpy_nufft(im_size, width=nufft_width)
    if nufft_width < 6:
        nufft.beta = nufft.optimal_beta(torch_dev=device)
    trj_src_fwd[trj_oob, :] = trj_src_fwd[trj_oob, :].clamp(-ksp_ext, ksp_ext)

    ksp_src = torch.zeros((Nc, Nslc, Nrep, Nt, Npe, Nsrc), dtype=torch.complex64)

    Nbatch = int(np.ceil(Nt / nufft_batch_size))
    pbar = tqdm(total=Nbatch, desc="Forming src data from callable")
    for i in range(Nbatch):
        ts = i * nufft_batch_size
        te = min((i + 1) * nufft_batch_size, Nt)
        img_gt_batch = to_dev(recon_callable(trj_tt[ts:te]))
        for slc_idx in range(Nslc):
            zslc = slice(slc_idx, slc_idx + 1)
            trj_batch = to_dev(trj_src_fwd[ts:te])
            ksp_batch = nufft(
                to_dev(img_gt_batch[:, :, zslc]), trj_batch
            ).cpu()  # Nt Nc Nz Nrp Npe Nsrc
            ksp_batch = ksp_batch.permute(
                1, 2, 0, 3, 4, 5
            )  # Nt Nc Nz Nrp Npe Nsrc -> Nc Nz Nt Nrp Npe Nsrc
            ksp_batch[:, :, trj_oob[ts:te]] = 0.0 + 1j * 0.0  # set out of bounds to zero
            ksp_src[:, slc_idx : slc_idx + 1, :, ts:te] = ksp_batch.permute(0, 1, 3, 2, 4, 5)

        # update pbar
        torch_mem_str = f"Torch: {torch.cuda.memory_allocated() / 1e9:.2f} GB"
        pbar.set_postfix_str(f"{torch_mem_str}")
        pbar.update(1)

        # Cleanup
        torch.cuda.empty_cache()
    pbar.close()

    if verbose:
        tinterp = perf_counter() - tstart
        print(f"Done epti_interp_to_src_trj_callable. Took {tinterp:.2f} s.")

    return ksp_src
