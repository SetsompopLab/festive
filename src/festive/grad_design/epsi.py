import os
from math import ceil
from typing import Optional
from dataclasses import dataclass

import numpy as np
from loguru import logger

from ..data_processing.epi import setup_epi_timings
from ..data_processing.waveforms import derive_gradient_waveforms, upsample_waveform

from .epti import EPTIConfig, generate_epti
from .io import save_waveform_to_cpp, setup_output
from .utils import GAMMABAR, GradientConfig, min_time_trap_grad, plot_waveforms, ensure_modulo_us

MAX_SCANNER_GMAX_PROBABLY = 25 # G/cm 

@dataclass
class EPSIConfig(GradientConfig):
    samp_dur: float = 25.0 # [ms], duration of readout needing to be characterized, excluding prewinders
    fov_x: float = 22.0 # [cm]
    fov_y: float = 22.0 # [cm]
    Nx: int = 137       # Matrix size in x
    Ny: int = 137       # Matrix size in y
    beta_read: float = 1.0  # Generates trj at to res (Nx * beta_read) to mitigate turnaround artifacts
    gmax_y: Optional[float] = None  # G/cm, if None, use gmax
    smax_y: Optional[float] = None  # G/cm/ms, if None, use smax
    dt_adc: Optional[float] = None  # ms, for saving at ADC sampling rate
    start_echo_trim: int = 0  # for echoes we will throw away from denoising / etc.
    end_echo_trim: int = 0  # for echoes we will throw away from denoising / etc.


def gen_epsi_waveform(args: EPSIConfig):
    """
    Generate trajectory for fully-sampled 2D EPTI

    Can further derate y gradient to prevent phase encode distortions, but this is optional.
    Otherwise will use the same gmax and smax as for x gradient.
    """

    # unpack
    fov_x = args.fov_x
    fov_y = args.fov_y
    fov = np.array([fov_x, fov_y])
    Nx = args.Nx
    Ny = args.Ny
    beta_read = args.beta_read
    gmax_y = args.gmax_y
    smax_y = args.smax_y
    start_echo_trim = args.start_echo_trim
    end_echo_trim = args.end_echo_trim
    output_dir = args.output_dir
    save = args.save
    plot = args.plot
    verbose = args.verbose
    dt = args.dt
    gmax = args.gmax
    smax = args.smax
    samp_dur = args.samp_dur
    dt_adc = args.dt_adc or dt
    Nx_over = max(int((beta_read - 1.0) * (Nx - 1) / 2), 0)

    assert Ny % 2 == 1, "Assuming Ny is odd for EPSI, must have symmetric sampling."
    assert Nx % 2 == 1, "Assuming Nx is odd for EPSI, must have symmetric sampling."

    M = ensure_modulo_us(dt * 1e3, dt_adc * 1e3)

    # Generate EPTI shot with no Ky encoding
    cfg_base = dict(
        use_webagg=False,
        save=False,
        plot=False,
        fov_x=fov_x,
        fov_y=fov_y,
        nx=Nx + Nx_over * 2,
        ny=1,
        dt=dt,
        ramp_sampling=True,
        gmax=gmax,
        smax=smax,
        verbose=verbose,
        N_prepend_zeros=0,
    )

    # Get number of echoes needed to match desired duration
    cfg_init = cfg_base.copy()
    cfg_init["verbose"] = False
    esp = (
        setup_epi_timings(generate_epti(EPTIConfig(N_te=3, **cfg_init)).dcf)[2][1] * dt
    )  # echo spacing in ms
    Nt_req = int(np.ceil(samp_dur / (esp))) + 1 + (start_echo_trim + end_echo_trim)

    # Logger dump
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_log = output_dir / "epti_log.txt"
        if out_log.exists():
            out_log.unlink()
        SINK_ID = logger.add(out_log)
        logger.info("Generating kx EPTI waveform with args:")
        logger.info(f"Nx: {Nx}, Ny: {Ny}")
        logger.info(f"fov: {fov_x} x {fov_y} cm")
        logger.info(f"dt: {dt} ms")
        logger.info(f"dt_adc: {dt_adc} ms")
        logger.info(f"gmax: {gmax} G/cm")
        logger.info(f"smax: {smax} G/cm/ms")
        logger.info(f"gmax_y: {gmax_y} G/cm" if gmax_y is not None else "gmax_y: None")
        logger.info(f"smax_y: {smax_y} G/cm/ms" if smax_y is not None else "smax_y: None")

    # Now run a second time with the correct echo train length
    gout = generate_epti(EPTIConfig(N_te=Nt_req, **cfg_base))
    g = gout.grad[:, 0:1]  # G/cm
    k = gout.trj[:, 0:1]  # cycles/image
    s = gout.slew[:, 0:1]  # G/cm/ms
    dcf = gout.dcf
    t = np.arange(k.shape[0]) * dt

    # Limit dcf based on Nx_over
    dcf[np.abs(k[:, 0]) > (Nx - 1) / 2] = 0

    # Add y gradient waveform
    if Ny > 1:
        if gmax_y is None:
            gmax_y = gmax
        if smax_y is None:
            smax_y = smax

        resy = fov_y / (Ny - 1)
        kmax_y = 1 / (2 * resy)
        gradtrap_y = min_time_trap_grad(
            kmax_y / GAMMABAR, gmax_y, smax_y, dt, trim_end_zero=True
        )
        l_bg, l_end, l_esp, Nte, l_init = setup_epi_timings(dcf)
        len_pw_x = l_bg[0]
        max_postwin = dcf.shape[0] - l_end[-1]
        gx = g[:, 0]
        gy = []
        prepend_zeros = 0
        if len(gradtrap_y) > len_pw_x:
            prepend_zeros = len(gradtrap_y) - len_pw_x
            if verbose:
                logger.info(f"Prepending {prepend_zeros} zeros to gx")
            gx = np.concatenate([np.zeros(prepend_zeros), gx])
            dcf = np.concatenate([np.zeros(prepend_zeros), dcf], axis=0)

        gy.append(gradtrap_y.copy())
        if len(gradtrap_y) + 1 > max_postwin:
            append_zeros = len(gradtrap_y) + 1 - max_postwin
            if verbose:
                logger.info(f"Appending {append_zeros} zeros to gy")
            gx = np.concatenate([gx, np.zeros(append_zeros)])
            dcf = np.concatenate([dcf, np.zeros(append_zeros)], axis=0)
        gy.append(np.zeros(gx.shape[0] - 2 * (len(gradtrap_y)) - 1))
        gy.append(-1 * gradtrap_y.copy())
        gy.append(np.zeros(1))
        gy = np.concatenate(gy)
        g = np.stack([gx, gy], axis=-1)
    else:
        g = np.stack((g, g * 0), axis=-1)

    # ensure even length
    if len(g) % 2 == 1:
        g = np.concatenate((g, np.zeros((1, 2))), axis=0)
        dcf = np.concatenate((dcf, np.zeros((1,))), axis=0)

    # save raw gradient
    if save:
        dur = int(samp_dur)
        out_dir = setup_output(output_dir, args=EPTIConfig(save=True, verbose=False))
        save_waveform_to_cpp(g[:, 0], f"grad_epti_x_{dur}dur", clear=True)
        save_waveform_to_cpp(g[:, 1], f"grad_epti_y_{dur}dur", clear=False)

    scanner_g = g.copy()

    if M > 1:
        # upsample gradient and then re-form things
        g = upsample_waveform(g, M, axis=0)

    # Imaging waveform
    k, g, s = derive_gradient_waveforms(g, "grad", dt=dt_adc)
    k = k * fov
    t = np.arange(k.shape[0]) * dt_adc
    dcf = upsample_waveform(dcf, M, axis=0)

    # save first TE
    l_bg, l_end, l_esp, Nte, l_init = setup_epi_timings(dcf)
    TE_inds = (l_bg + l_end) // 2
    TEs = t[TE_inds] * 1000  # in us

    nsamp_ofs = np.array([int(ceil(TEs[start_echo_trim] / (dt * 1e3)))]).astype(np.int64)
    end_echo = TEs.shape[0] - 1 - end_echo_trim
    nsamp_calib = np.array(
        [int(ceil((TEs[end_echo] - TEs[start_echo_trim]) / (dt * 1e3)))]
    ).astype(np.int64)

    if save:
        # save list of TEs
        save_waveform_to_cpp(nsamp_ofs, "nsamp_ofs", clear=False)
        save_waveform_to_cpp(nsamp_calib, "nsamp_calib", clear=False)

        np.savez(os.path.join(out_dir, "epti_waveforms.npz"), k=k, g=g, s=s, t=t, dcf=dcf)

        # log things
        logger.info("Final design:")
        logger.info(f"Nte: {Nte}")
        esp = np.mean(np.diff(TEs)).item()
        logger.info(f"Echo spacing: {int(esp)} us")
        logger.info(f"Dur: {t.max():0.2f} ms (requested {samp_dur} ms)")
        logger.info(f"First TE: {TEs[0] / 1000:0.2f} ms")
        logger.info(f"Last TE: {TEs[-1] / 1000:0.2f} ms")
        logger.info(f"nsamp_ofs: {nsamp_ofs[0] * dt:.2f} ms")
        logger.info(f"nsamp_calib: {nsamp_calib[0] * dt:.2f} ms")
        logger.remove(SINK_ID)
        if (out_dir / "log.txt").exists():
            (out_dir / "log.txt").unlink()
        (out_dir / "epti_log.txt").rename(out_dir / "log.txt")

    if plot:
        fig = plot_waveforms(k[:, None], g[:, None], s[:, None], dt_adc, 1 / Nx, gmax, smax)
        if save:
            fig.savefig(os.path.join(out_dir, "waveforms.png"))

    return scanner_g, nsamp_ofs, nsamp_calib, k, g, s, t, dcf


def compute_ky_inds(Ny: int, Ry: int = 1, Ny_fs: int = 31, center=True):
    """
    Compute the ky indices for the EPTI waveform given Ny, Ry, and Ny_fs.
    """
    assert (
        Ny % 2 == 1
    ), "Assuming Ny is odd for EPTI, must be odd to have a center line and symmetric sampling."

    if Ry == 1:
        ky_inds = np.arange(Ny) - (Ny - 1) / 2
    else:
        kymax = (Ny - 1) // 2
        ky_fs_inds = np.arange(Ny_fs) - (Ny_fs - 1) // 2
        ky_us_inds = np.arange(Ny)[::Ry] - kymax
        ky_inds = np.unique(np.concatenate([ky_fs_inds, ky_us_inds]))

    ky_inds = ky_inds.astype(np.int64)

    if not center:
        ky_inds = ky_inds + (Ny - 1) // 2

    return ky_inds


def expand_fs_epti_phase_encodes(
    k: np.ndarray, g: np.ndarray, s: np.ndarray, Ny: int, Ry: int = 1, Ny_fs: int = 31
):
    """
    Expand (Nt, 2) EPTI waveform to (Nt, Npe, 2) where Npe is the number of phase encodes,
    given undersampling and fully sampled center region.
    """
    assert (
        Ny % 2 == 1
    ), "Assuming Ny is odd for EPTI, must be odd to have a center line and symmetric sampling."

    kymax = (Ny - 1) / 2
    ky_inds = compute_ky_inds(Ny, Ry, Ny_fs, center=True).astype(np.float32)
    ky_scales = ky_inds / kymax

    def expand_wav(x):
        x = np.repeat(x[:, None], len(ky_inds), axis=1)
        x[..., 1] *= ky_scales[None, :]
        return x

    k = expand_wav(k)
    g = expand_wav(g)
    s = expand_wav(s)

    # center ky_inds
    ky_inds = ky_inds + kymax
    ky_inds = ky_inds.astype(np.int64)

    return k, g, s, ky_inds
