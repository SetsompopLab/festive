"""
Generates variable-density spiral gradient waveform.
"""

import numpy as np
import tyro
from loguru import logger
from dataclasses import dataclass
from einops import rearrange, einsum
from typing import Tuple, Optional, Literal
import matplotlib.pyplot as plt
import matplotlib.figure

from sigpy.mri.rf.trajgrad import min_time_gradient
from sigpy.mri import spiral

from ..data_processing.waveforms import derive_gradient_waveforms
from ..utils import compute_im_size
from ..consts import GOLDEN_ANGLE_RADIANS, GAMMABAR
from .utils import (
    GradientConfig, 
    GradientDesignOutput,
    gradient_a2b_cp, 
    plot_waveforms, 
    min_time_trap_grad,
    ensure_modulo_us,
)
from .io import setup_output, remove_output



@dataclass
class SpiralConfig(GradientConfig):
    # General Parameters
    fov: int = 22  # Field of View in cm
    res: float = 0.1  # Resolution in cm
    n_inter: int = 4 # Number of interleaves

    # Spiral Design Parameters
    alpha_spi: float = 1 # Variable density alpha factor
    f_sampling: float = 0.08 # For oversampling along readout of the trajectory
    t_rewind: float = 1 # Time for rewinder in ms

    # add zeros at beginning
    prepend_zeros: int = 0

    # SMS Config
    sms_enable: bool = False # toggle SMS on or off
    sms_slcgap: float = 8  # [cm], gap desired between each slices in SMS grouping
    sms_factor: int = 2  # [number of sms slices]
    sms_blip_mode: Literal["zeros", "golden", "constant"] = "zeros"
    sms_blip_min_spacing: int = 0
    sms_smax: Optional[float] = None  # if None, use smax of main spiral
    sms_gmax: Optional[float] = None  # if None, use gmax of main spiral


def spiral_add_sms_gz(
    grad: np.ndarray,
    Nt_des: int,  # last timepoint we care about SMSing to
    dt: float,  # [ms]
    sms_slice_gap: float,  # [cm]
    sms_factor: int,
    sms_gmax: float,  # [G/cm]
    sms_smax: float,  # [G/cm/ms]
    blip_mode: Literal["zeros", "golden", "constant"] = "zeros",
    blip_min_spacing: int = 0,
    verbose: bool = False,
    plot_blip_states: bool = False,
) -> Tuple[np.ndarray, int, Optional[matplotlib.figure.Figure]]:
    """
    Generate SMS blip gradients.
    Will include addition of a pre-winder before start of spiral.

    Parameters
    ----------
    grad : np.ndarray
        The 2D spiral gradient waveform sampled at dt. Shape (Nro, Nshot, 2)
    Nt_des : int
        The last timepoint we care about SMSing to. Basically accounting for postwinder.
    dt : float
        The sampling rate in ms
    sms_slice_gap : float
        The desired gap between each slice in the SMS group in cm
    sms_factor : int
        The number of SMS slices
    sms_gmax : float
        The maximum gradient strength for SMS in G/cm
    sms_smax : float
        The maximum slew rate for SMS in G/cm/ms
    blip_mode : Literal["zeros", "golden", "constant"]
        The mode for blip placement
        - "zeros": blip at zero angle crossings
        - "golden": blip at golden angle increment
        - "constant": blip continuously throughout readout
    blip_min_spacing : int
        The minimum spacing between blips in timepoints. Useful for ensuring
        that the blips are not too close to each other.

    Returns
    -------
    grad_sms : np.ndarray
        The gradient waveform sampled at args.dt. Shape (Nro+n_prewin, Nshot, 3)
        The third dimension is the SMS blip.
    n_prewin : int
        The number of timepoints in the SMS blip prewinder
    fig_sms : matplotlib.figure.Figure
        The figure showing the trajectories for the SMS blip states.
        Will be None if plot_blip_states is False.
    """
    grad_z = []

    Nt, Npe, d = grad.shape
    assert d == 2
    assert Nt_des <= Nt
    assert sms_factor >= 2, "SMS factor must be >=2"
    assert blip_mode in ["zeros", "golden", "constant"], "Invalid blip mode"

    # get trj
    trj = derive_gradient_waveforms(grad, "grad", dt)[0]

    # create SMS blips
    dkz = 1 / (sms_slice_gap * sms_factor)  # [cm-1]
    dkmax = (sms_factor - 1) * dkz # delta from first to last state
    # blip from one state to next
    gz_blip =  min_time_trap_grad(dkz / GAMMABAR, sms_gmax, sms_smax, dt, trim_end_zero=False)
    # blip from last state to first state
    gz_blip_full = min_time_trap_grad(dkmax / GAMMABAR, sms_gmax, sms_smax, dt, trim_end_zero=False)
    # encoding pre / postwinder, which is half the full blip
    gz_blip_pw = min_time_trap_grad(dkmax / 2 / GAMMABAR, sms_gmax, sms_smax, dt, trim_end_zero=False)

    if blip_min_spacing > 0:
        gz_blip = np.concatenate((gz_blip, np.zeros((blip_min_spacing,))))
        gz_blip_full = np.concatenate((gz_blip_full, np.zeros((blip_min_spacing,))))
        gz_blip_pw = np.concatenate((gz_blip_pw, np.zeros((blip_min_spacing,))))

    Nblip = len(gz_blip)
    Nblip_full = len(gz_blip_full)
    Nblip_pw = len(gz_blip_pw)

    if verbose:
        logger.info(f"[SMS] Blip durations: Blip: {Nblip} samps, Full: {Nblip_full} samps, PW: {Nblip_pw} samps")

    # add SMS pre-winder, which varies based on the SMS state. will 
    pw = np.zeros((Nblip_pw, Npe, 3), dtype=grad.dtype)

    # offsets for each shot
    if Npe < sms_factor and sms_factor % Npe == 0:
        Ndiv = sms_factor // Npe
        scales_arr = np.arange(Npe) * Ndiv
    else:
        scales_arr = np.arange(Npe) % sms_factor

    pershot_pw_scales = -1 + 2 * scales_arr.astype(float) / (sms_factor - 1)
    pershot_init_states = scales_arr.astype(int)

    if verbose:
        logger.info(f"[SMS] Pershot starting SMS states: {pershot_init_states}")
        logger.info(f"[SMS] Pershot pw scales: {np.round(pershot_pw_scales, 2)}")
    
    for p in range(Npe):
        pw[:, p, 2] = gz_blip_pw * pershot_pw_scales[p]

    # for plotting
    kps        = [[] for _ in range(sms_factor)]
    kps_s0     = [[] for _ in range(sms_factor)]

    if blip_mode == "constant":
        # continuously blip throughout readout
        grad_z = []

        for p in range(Npe):
            init_sms_state = int(pershot_init_states[p])
            N_start = Nblip * (sms_factor - 1 - init_sms_state) + Nblip_full
            N_final = Nblip * (init_sms_state)
            N_inter = Nblip * (sms_factor - 1) + Nblip_full

            # determine how many sets we can fit
            if (Nt - Nt_des) < Nblip_pw:
                Nt_des = Nt - Nblip_pw - 1        
            
            # account for final set
            if Nt_des < N_final + N_start:
                raise ValueError(f"Cannot create blip strategy for {Nt_des} readout timepoints with SMS factor {sms_factor}")
            
            # count number of sets we can fit
            Nblip_count = int(np.floor((Nt_des - (N_final + N_start)) / N_inter))

            if verbose:
                logger.info(f"[SMS] Constant Mode shot {p}: Adding {Nblip_count + 2} sets of SMS={sms_factor} blips")

            def append_trj_sections(kps, kps_s0, pi, sst, iL, iR):
                if not plot_blip_states:
                    return kps, kps_s0
                W = iR - iL
                Wh = W // 3
                if pi == 0:
                    kps_s0[sst].append(trj[iL+Wh:iR-Wh, pi, :].copy())
                kps[sst].append(trj[iL+Wh:iR-Wh, pi, :].copy())
                return kps, kps_s0

            # build blip waveform
            gz = np.zeros((Nt,))
            idx = 0
            kps, kps_s0 = append_trj_sections(kps, kps_s0, p,init_sms_state, idx, idx+1)

            # start: go from first state to top state, then back to state 0
            for k in range(sms_factor - 1 - init_sms_state):
                gz[idx:idx+Nblip] = gz_blip
                kps, kps_s0 = append_trj_sections(kps, kps_s0, p, init_sms_state + k + 1, idx, idx+Nblip)
                idx += Nblip
            gz[idx:idx+Nblip_full] = -1 * gz_blip_full
            kps, kps_s0 = append_trj_sections(kps, kps_s0, p, 0, idx, idx+Nblip_full)
            idx += Nblip_full

            # intermediate: go from bottom to top state, then back to bottom
            for _ in range(Nblip_count):
                for k in range(sms_factor-1):
                    gz[idx:idx+Nblip] = gz_blip
                    kps, kps_s0 = append_trj_sections(kps, kps_s0, p, k+1, idx, idx+Nblip)
                    idx += Nblip
                gz[idx:idx+Nblip_full] = -1 * gz_blip_full
                kps, kps_s0 = append_trj_sections(kps, kps_s0, p, 0, idx, idx+Nblip_full)
                idx += Nblip_full

            # last state: go back to the starting state
            for k in range(init_sms_state):
                gz[idx:idx+Nblip] = gz_blip
                kps, kps_s0 = append_trj_sections(kps, kps_s0, p, k+1, idx, idx+Nblip)
                idx += Nblip

            # post-winder: back to center
            gz[Nt_des: Nt_des + Nblip_pw] = -1 * float(pershot_pw_scales[p]) * gz_blip_pw

            grad_z.append(gz)
    
    else:
        # angular-dependent blip placement
        for p in range(Npe):
            init_sms_state = int(pershot_init_states[p])

            # TODO: these work well for SMS = 2, Nshot = 4. But nto for SMS = 3, Nshot = 4. Maybe play with depending on shot scheme?
            if blip_mode == "zeros":
                # always with respect to first shot so part of kspace missing changes per interleave
                angle = np.unwrap(np.angle(trj[:, 0, 0] + 1j * trj[:, 0, 1]))
            else:
                if Npe == sms_factor or Npe % sms_factor != 0:
                    angle = np.unwrap(np.angle(trj[:, p, 0] + 1j * trj[:, p, 1]))
                else:
                    angle = np.unwrap(np.angle(trj[:, 0, 0] + 1j * trj[:, 0, 1]))

            # determine blip locs 
            if blip_mode == "zeros":
                angle_increment = 2 * np.pi
            elif blip_mode == "golden":
                angle_increment = GOLDEN_ANGLE_RADIANS * 2 / sms_factor
            else:
                raise ValueError(f"Invalid blip mode: {blip_mode}")

            locs = np.where(np.diff(angle // angle_increment))[0]
            if 0 not in locs.tolist():
                locs = np.concatenate(([0], locs))

            # remove first few if present
            locs = locs[locs > Nblip_full]

            # for simplicity, only include zero crossings separated at least by Nblip_full
            locs_last = locs[0]
            locs_filt = [locs_last]
            for z in locs[1:]:
                if (z - locs_last) > Nblip_full:
                    locs_filt.append(z)
                    locs_last = z
            locs = np.array(locs_filt).astype(int)

            # remove crossings past rewinder
            locs = locs[locs < Nt_des]

            # ensure we have enough room for the final blip rewinder placement
            locs = locs[locs < Nt - Nblip_full]

            if verbose:
                logger.info(f"[SMS]: Shot {p}: {len(locs)} blip locations found for angular increment: {angle_increment / np.pi * 180 : 0.1f}deg")

            def append_trj_sections(kps, kps_s0, state, p, iL, iR):
                if not plot_blip_states:
                    return kps, kps_s0
                if p == 0:
                    kps_s0[state].append(trj[iL:iR, p, :].copy())
                kps[state].append(trj[iL:iR, p, :].copy())
                return kps, kps_s0

            # build
            gz = np.zeros((Nt,))
            sms_state = init_sms_state
            idx_curr = 0
            Nlocs = len(locs)
            for i in range(Nlocs):
                if sms_state == (sms_factor - 1):
                    # rewind to first state
                    kps, kps_s0 = append_trj_sections(kps, kps_s0, sms_state, p, idx_curr, locs[i])
                    gz[locs[i] : locs[i] + Nblip_full] = -1 * gz_blip_full
                    idx_curr = locs[i] + Nblip_full
                    sms_state = 0
                else:
                    kps, kps_s0 = append_trj_sections(kps, kps_s0, sms_state, p, idx_curr, locs[i])
                    gz[locs[i] : locs[i] + Nblip] = gz_blip
                    idx_curr = locs[i] + Nblip
                    sms_state += 1

            # get back to center state after final blip
            dkz_post = (dkmax / 2) - (sms_state) * dkz
            if abs(dkz_post) > 1e-6:
                dkz_post_sgn = np.sign(dkz_post)
                gz_blip_postwin = min_time_trap_grad(abs(dkz_post) / GAMMABAR, sms_gmax, sms_smax, dt, trim_end_zero=False)
                idx_postwin = max(idx_curr, Nt_des)
                if (idx_postwin + len(gz_blip_postwin)) > Nt:
                    raise ValueError(f"Index out of bounds: idx_postwin + len(gz_blip_postwin) = {idx_postwin + len(gz_blip_postwin)} > Nt = {Nt}")
                kps, kps_s0 = append_trj_sections(kps, kps_s0, sms_state, p, idx_curr, idx_postwin + 1)
                gz[idx_postwin:idx_postwin + len(gz_blip_postwin)] = gz_blip_postwin * dkz_post_sgn
            
            grad_z.append(gz)
    
    # Plot resulting trajectories for SMS blip states
    fig_sms = None
    if plot_blip_states:
        fig_sms, ax = plt.subplots(2, sms_factor, figsize=(sms_factor * 4, 8), sharex=True, sharey=True)
        for i in range(sms_factor):
            ax[0, i].plot(trj[:Nt_des, 0, 0], trj[:Nt_des, 0, 1], color='k', alpha=0.5, linewidth=0.5)
            for j in range(Npe):
                ax[1, i].plot(trj[:Nt_des, j, 0], trj[:Nt_des, j, 1], color='k', alpha=0.5, linewidth=0.5)
            for ts in range(len(kps[i])):
                ax[1, i].plot(kps[i][ts][:, 0], kps[i][ts][:, 1], color='r')
            for ts in range(len(kps_s0[i])):
                ax[0, i].plot(kps_s0[i][ts][:, 0], kps_s0[i][ts][:, 1], color='r')
            ax[0, i].set_title(f"Single Shot, SMS State {i}")
            ax[1, i].set_title(f"All {Npe} Shots, SMS State {i}")
        fig_sms.suptitle(f"SMS={sms_factor} Blip States: Mode={blip_mode}, Min Spacing={blip_min_spacing}, Npe={Npe}")
        fig_sms.tight_layout()
    
    grad_z = np.stack(grad_z, axis=1)  # (Nt Npe)
    grad_sms = np.concatenate((grad, grad_z[..., None]), axis=2)  # (Nt Npe 3)

    # add prewinder
    grad_sms = np.concatenate((pw, grad_sms), axis=0)

    n_prewin = pw.shape[0]

    return grad_sms, n_prewin, fig_sms


def generate_spiral(args: SpiralConfig) -> GradientDesignOutput:
    """
    Spiral Design Function

    Parameters
    ----------
    args : SpiralConfig
        The configuration for the spiral design.
    
    Returns
    -------
    grad : np.ndarray
        The gradient waveform sampled at args.dt. Shape (Nro, Ninter, 2)
    """

    n_inter = args.n_inter

    # For Saving
    output_name = args.output_name or f'spiral_{args.n_inter}shot_{args.fov}fov_{args.res}res_{args.smax}mxs_{args.gmax}mxg'
    output_dir = args.output_dir / output_name
    output_dir = setup_output(output_dir, args=args)

    nt_prewin = np.zeros((n_inter,), dtype=int)
    nt_postwin = np.zeros((n_inter,), dtype=int)
        
    # Gen all cases
    trj = spiral(fov=args.fov, # cm even though m is what we need
                N=round(args.fov/args.res),  
                f_sampling=args.f_sampling,
                R=1.0,
                ninterleaves=n_inter,
                alpha=args.alpha_spi,
                gm=args.gmax*10, #T/m
                sm=args.smax*10, #T/m/s
    ) # will give us result in 1/cm

    trj = rearrange(trj, '(ninter nro) two -> nro ninter two',
                    nro=trj.shape[0] // n_inter, ninter=n_inter)

    # Min time on the first interleave
    trj_first = np.concatenate((trj[:, 0, :], trj[:, 0, :1] * 0), axis=-1)
    g, k, s, time = min_time_gradient(trj_first, 
                                    gmax=args.gmax*0.99, 
                                    smax=args.smax*0.99, 
                                    dt=args.dt,
                                    gamma=GAMMABAR)
    g = g[..., :2]
    
    if args.prepend_zeros > 0:
        g = np.concatenate((np.zeros((args.prepend_zeros, 2)), g), axis=0)
        if args.prepend_zeros > 1:
            nt_prewin += (args.prepend_zeros - 1)
    
    # get smax at end, take off last zero
    s = derive_gradient_waveforms(g, 'grad', args.dt)[-1][:-2]

    # Use CVXPY to design rewinder
    g = gradient_a2b_cp(
        g, 
        s,
        args.gmax, 
        args.smax, 
        args.t_rewind, 
        args.dt,
        gammabar=GAMMABAR,
        end_slew_max=min(args.smax, 3),
    )
    nt_postwin = nt_postwin + ensure_modulo_us(args.t_rewind*1e6, args.dt*1e6)
    
    # ensure gradient is even length.
    if len(g) % 2 == 1:
        g = np.concatenate((g, np.zeros((1, 2))), axis=0)
        nt_postwin += 1

    time = np.arange(len(g)) * args.dt

    # get slew and trajectory.
    k, g, s = derive_gradient_waveforms(g, 'grad', args.dt)

    # Plot just to make sure
    ymax = args.res / args.fov

    # 2x2 rotation matrix by theta
    def rot2d(theta_deg):
        theta = np.deg2rad(theta_deg)
        return np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
    
    gs, ks, ss = [], [], []

    # generate spiral interleaves
    for i in range(n_inter):
        angle = i * 360 / n_inter
        R = rot2d(angle)
        grot = einsum(R, g, 'twoout twoin, nro twoin -> nro twoout')
        krot = einsum(R, k, 'twoout twoin, nro twoin -> nro twoout')
        srot = einsum(R, s, 'twoout twoin, nro twoin -> nro twoout')
        gs.append(grot)
        ks.append(krot)
        ss.append(srot)
    gs = np.stack(gs, axis=1)
    ks = np.stack(ks, axis=1)
    ss = np.stack(ss, axis=1)

    nt_prewin_min = min(nt_prewin).item()
    nt_postwin_min = min(nt_postwin).item()
    nt = len(gs) - nt_prewin_min - nt_postwin_min

    # add SMS
    fov_z = 0
    res_z = 0
    if args.sms_enable:
        fov_z = args.sms_slcgap * args.sms_factor
        res_z = fov_z / args.sms_factor
        if args.verbose:
            logger.info(f"Adding SMS={args.sms_factor} blips with mode: {args.sms_blip_mode}, min spacing: {args.sms_blip_min_spacing}, FOV: {fov_z} cm, Res: {res_z} cm")
        gs, nt_prewin_sms, fig_sms_design = spiral_add_sms_gz(
            gs, nt + nt_prewin_min,
            args.dt, args.sms_slcgap, args.sms_factor,
            args.sms_gmax or args.gmax,
            args.sms_smax or args.smax,
            blip_mode = args.sms_blip_mode,
            blip_min_spacing = args.sms_blip_min_spacing,
            plot_blip_states = args.plot,
            verbose = args.verbose,
        )
        if args.plot and args.save:
            fig_sms_design.savefig(output_dir / "sms_design.png")
        nt_prewin = nt_prewin + nt_prewin_sms
        ks, gs, ss = derive_gradient_waveforms(gs, 'grad', args.dt)

    # make sure design constraints met
    if args.verbose:
        logger.info(f"Trajectory designed for {n_inter} interleaves")
        logger.info(f'  - {ks.shape[0]} samples, {time.max():.2f}[ms]')
        for i in range(ks.shape[1]):
            logger.info(f"  - Final k position after rewinder for shot {i}: {ks[-1, i]} cm-1")
        logger.info(f"  - Min, Max k position: {ks.min()}, {ks.max()} cm-1")
        logger.info(f"  - Max slew: {np.abs(np.max(ss))} G/cm/ms")
        logger.info(f"  - Max gradient: {np.abs(np.max(gs))} G/cm")

    im_size = compute_im_size(args.fov, args.res, ndim=2)
    if args.sms_enable:
        fov_out = (args.fov, args.fov, fov_z)
        res_out = (args.res, args.res, res_z)
        im_size = (im_size[0], im_size[1], args.sms_factor)
        trj = ks * np.array(fov_out)[None, None]
    else:
        fov_out = (args.fov, args.fov)
        res_out = (args.res, args.res)
        trj = ks * args.fov

    if args.plot:
        fig = plot_waveforms(trj, gs, ss, args.dt, ymax, args.gmax, args.smax, webagg=args.use_webagg)
        if args.sms_enable:
            fig_sms = plt.figure(figsize=(9, 7), dpi=150)
            ax_sms = fig_sms.add_subplot(111, projection="3d")
            for i in range(trj.shape[1]):
                lw = 0.9 if i == 0 else 0.7
                alph = 0.8 if i == 0 else 0.67
                ax_sms.plot(trj[:, i, 0], trj[:, i, 1], trj[:, i, 2], alpha=alph, linewidth=lw)
            ax_sms.set_xlabel("kx (cycles/image)")
            ax_sms.set_ylabel("ky (cycles/image)")
            ax_sms.set_zlabel("kz (cycles/image)")
            if args.save:
                fig_sms.savefig(output_dir / "trj_3d_sms.png")

    if args.save:
        if args.plot:
            fig.savefig(output_dir / 'waveforms.png')
        # if args.save:
        #     save_waveform_to_cpp(grot[:,0], f'grad_read_shot_{i+1}_x', clear = i == 0)
        #     save_waveform_to_cpp(grot[:,1], f'grad_read_shot_{i+1}_y')
        # np.save(output_dir / "trj.npy", ks * args.fov)
        np.save(output_dir / "grad.npy", gs)

    remove_output()

    
    return GradientDesignOutput(
        output_dir = output_dir,
        trj  = trj,
        grad = gs,
        slew = ss,
        dcf  = None,
        fov = fov_out,
        res = res_out,
        im_size = im_size,
        nt_prewin = nt_prewin,
        nt_postwin = nt_postwin,
        nt = nt,
    )
        
if __name__ == '__main__':
    args = tyro.cli(SpiralConfig)
    generate_spiral(args)