"""
EPI with shifted interleaves if desired.
"""

import numpy as np
import tyro
from dataclasses import dataclass

from ..utils import compute_im_size
from ..data_processing.waveforms import derive_gradient_waveforms
from .utils import plot_waveforms, plot_trj_dcf, min_time_trap_grad, GAMMABAR, GradientConfig, GradientDesignOutput
from .io import setup_output, remove_output

from loguru import logger

# Parameters
@dataclass
class EPIConfig(GradientConfig):
    # General Params 
    fov_x: int = 22  # Field of View in cm
    fov_y: int = 22  # Field of View in cm
    res_x: float = 0.1 # x resolution in cm
    res_y: float = 0.1 # y resolution in cm
    n_inter: int = 4  # Number of interleaves. 

    # For Top-Up. +1 Orders shots from top to bottom, -1 orders shots from bottom to top
    y_dir: int = 1

    # For DP-EPI. +1 is left-right (positive), -1 is right-left (negative)
    x_dir: int = 1

    # True will overlap the ky blip with the readout gradient to efficiently sample ky
    ramp_sampling: bool = True

    # True will make each successive shot start with an echo_spacing / n_inter delay to make b0 accumulate linearly across ky
    shift_interleaves: bool = True # True makes b0 accumulate linearly across echoes.

    # True means we sample y from -kmax to kmax, False means we sample from -kmax+1/2dk to kmax-1/2dk
    symmetric_y_shots: bool = False 

    
def generate_epi(args: EPIConfig = EPIConfig()):
    """
    2D EPI Design Function

    Parameters
    ----------
    args : EPIConfig
        The configuration for the EPI design.
    
    Returns
    -------
    GradientDesignOutput
        The gradient waveform sampled at args.dt. Shape (Nro, Ninter, 2)
    """

    # find nx and ny from resolutions
    nx = int(np.ceil(args.fov_x / args.res_x))
    ny = int(np.ceil(args.fov_y / args.res_y))
    fov = np.array([args.fov_x, args.fov_y])

    assert nx >1 and ny > 1, "Need to specify more points"
    assert ny % args.n_inter == 0, "ny must be divisible by n_inter"

    neg_str = "_neg" if args.x_dir == -1 else ""
    output_name = args.output_name or f'EPI_{args.n_inter}shot_{nx}x{ny}_{args.gmax:0.1f}mxg_{args.smax:0.1f}mxs{neg_str}'
    output_dir = args.output_dir / output_name
    output_dir = setup_output(output_dir, args)

    # ramp sampling requires going a bit farther out in x
    if args.ramp_sampling:
        nx = nx + args.n_inter
    else:
        nx = nx
    ny_shot = ny // args.n_inter

    # definitions
    resx = args.fov_x / (nx)
    kmax_x = 1/(2*resx)

    dk = 1 / args.fov_x
    dky = args.n_inter/args.fov_y
    dky_line = 1 / args.fov_y

    g_all = []
    dcf_all = []

    # constant per shot
    area_pw_x = kmax_x / GAMMABAR
    grad_pw_x = min_time_trap_grad(kmax_x / GAMMABAR, args.gmax, args.smax, args.dt)
    grad_ro_x = min_time_trap_grad(kmax_x * 2 / GAMMABAR, args.gmax, args.smax, args.dt)
    grad_blip_y = min_time_trap_grad(dky / GAMMABAR, args.gmax, args.smax, args.dt)
    nt_prewin = np.ones((args.n_inter,), dtype=int)
    nt_postwin = np.ones((args.n_inter,), dtype=int)
    nt_read = 0

    for j in range(args.n_inter):
        
        # Basic building blocks
        if args.symmetric_y_shots:
            # Make y shots go from [-kmax+1/2dk, kmax-1/2dk] but does not include y==0
            resy = args.fov_y / (ny-1)
            kmax_y = 1/(2*resy)
            area_prewin_y = (kmax_y - dky_line * j) / GAMMABAR
        else:
            # keep y=0 shot but y shots go from [-kmax, kmax-1dk]
            resy = args.fov_y / ny
            kmax_y = 1/(2*resy)
            area_prewin_y = (kmax_y - dky_line * (j+1)) / GAMMABAR
        
        area_postwin_y = (kmax_y - dky_line * (args.n_inter - j - 1)) / GAMMABAR

        # flip for top-down
        if args.y_dir == -1:
            area_tmp_ = area_prewin_y
            area_prewin_y = area_postwin_y
            area_postwin_y = area_tmp_

        # scale pw gradients to be the same
        if (area_pw_x >= area_prewin_y) and (area_pw_x >= area_postwin_y):
            grad_prewin_y = grad_pw_x / area_pw_x * area_prewin_y
            grad_postwin_y = grad_pw_x / area_pw_x * area_postwin_y
            grad_prewin_x = grad_pw_x
            grad_postwin_x = grad_pw_x
        else:
            grad_prewin_y = min_time_trap_grad(area_prewin_y, args.gmax, args.smax, args.dt)
            grad_postwin_y = min_time_trap_grad(area_postwin_y, args.gmax, args.smax, args.dt)
            max_len_prewin = max(len(grad_prewin_y), len(grad_pw_x))
            max_len_postwin = max(len(grad_postwin_y), len(grad_pw_x))
            if max_len_prewin > len(grad_pw_x):
                grad_prewin_x = np.concatenate((grad_pw_x, np.zeros((max_len_prewin - len(grad_pw_x),))))
            elif max_len_prewin > len(grad_prewin_y):
                grad_prewin_y = np.concatenate((grad_prewin_y, np.zeros((max_len_prewin - len(grad_prewin_y),))))
            if max_len_postwin > len(grad_pw_x):
                grad_postwin_x = np.concatenate((grad_pw_x, np.zeros((max_len_postwin - len(grad_pw_x),))))
            elif max_len_postwin > len(grad_postwin_y):
                grad_postwin_y = np.concatenate((grad_postwin_y, np.zeros((max_len_postwin - len(grad_postwin_y),))))
            

        gx_echo, gy_echo = [], []

        if args.ramp_sampling:
            n_overlap = (len(grad_blip_y) // 2) * 2 # ensure even
            if j == 0 and args.verbose:
                logger.info(f"Using ramp sampling with overlap of {n_overlap} samples")
        else:
            n_overlap = 0 

        # Print stuff
        if args.verbose:
            def log_grd_info(grad, name="", shot = j):
                logger.info(f"Shot {j+1}: {name}Smax: {np.max(np.abs(np.diff(grad)) / args.dt):0.2f}G/cm/ms Gmax: {np.abs(np.max(grad)):0.2f} G/cm, len: {len(grad)}")
            log_grd_info(grad_prewin_x,  "PreWx:  ")
            log_grd_info(grad_postwin_x, "PosWx:  ")
            log_grd_info(grad_prewin_y,  "PreWy:  ")
            log_grd_info(grad_postwin_y, "PosWy:  ")
            log_grd_info(grad_ro_x,      "ROx:    ")
            log_grd_info(grad_blip_y,    "Blpy:   ")

        l_esp = (len(grad_ro_x) + len(grad_blip_y[n_overlap:]))
        
        if args.verbose:
            logger.info(f"Shot {j+1}: Echo spacing = {l_esp * args.dt}ms")
            logger.info(f"Shot {j+1}: Echo samples = {l_esp}")
        if args.shift_interleaves:
            assert l_esp % args.n_inter == 0, "Echo spacing must be divisible by n_inter"

        # build echo train
        g_blip_sign = -1
        for i in range(ny_shot-1):

            gx_echo.append(grad_ro_x * (-1)**(i + (args.x_dir == -1)))

            if i == 0:
                gy_echo.append(grad_ro_x[n_overlap//2:] * 0)
            else:
                gy_echo.append(grad_ro_x[n_overlap:] * 0)
            
            # turnaround
            gy_echo.append(grad_blip_y * (g_blip_sign * args.y_dir))
            gx_echo.append(grad_blip_y[n_overlap:] * 0)

        # last line without turnaround
        gx_echo.append(grad_ro_x * (-1)**((ny_shot-1) + (args.x_dir == -1)))
        gy_echo.append(grad_ro_x[n_overlap//2:] * 0)

        gx_echo = np.concatenate(gx_echo)
        gy_echo = np.concatenate(gy_echo)

        grad_echo = np.stack([gx_echo, gy_echo], axis=1)
        
        grad_prewin = np.stack([grad_prewin_x * args.x_dir * -1, grad_prewin_y * args.y_dir], axis=1)
        nt_prewin[j] = len(grad_prewin)

        # flip postwin gradient if odd number of lines
        x_dir_return = 1 if ny_shot % 2 == 0 else -1
        grad_postwin = np.stack([grad_postwin_x * args.x_dir * x_dir_return, grad_postwin_y * args.y_dir], axis=1)
        nt_postwin[j] = len(grad_postwin)

        grad = np.concatenate([grad_prewin, grad_echo, grad_postwin])
        nt_read = max(nt_read, len(grad_echo))
        dcf_echo = np.abs(gx_echo) / np.max(np.abs(gx_echo))
        dcf_echo = np.concatenate([grad_prewin[:, 0] * 0, dcf_echo, grad_postwin[:, 0] * 0])

        g_all.append(grad)
        dcf_all.append(dcf_echo)

    # append shots
    grad = np.stack(g_all, axis=1) # [Nro, Nshot, 2]
    dcf = np.stack(dcf_all, axis=1) # [Nro, Nshot]
    

    # shifting
    if args.shift_interleaves:
        l_shift = l_esp / args.n_inter
        if args.verbose:
            logger.info(f"Shifting interleaves for constant b0 accumulation (for {l_esp} samples per echo)")
        grad = np.concatenate((grad, np.zeros((int(l_shift * (args.n_inter-1)), args.n_inter, 2))), axis=0)
        dcf = np.concatenate((dcf, np.zeros((int(l_shift * (args.n_inter-1)), args.n_inter))), axis=0)
        for j in range(args.n_inter):
            if args.verbose:
                logger.info(f"Shot {j+1}: shifted by {int(j * l_shift)} samples")
            grad[:, j, :] = np.roll(grad[:, j, :], int(j * l_shift), axis=0)
            dcf[:, j] = np.roll(dcf[:, j], int(j * l_shift), axis=0)
            nt_prewin[j] += int(j * l_shift)

    # ensure gradient is even length.
    if len(grad) % 2 == 1:
        grad = np.concatenate((grad, np.zeros((1, args.n_inter, 2))), axis=0)
        dcf = np.concatenate((dcf, np.zeros((1, args.n_inter))), axis=0)
        nt_prewin += 1

    trj, grad, slew = derive_gradient_waveforms(grad, 'grad', args.dt)

    # make sure design constraints met
    if args.verbose:
        logger.info(f"{args.n_inter}-shot EPI designed with length {args.dt * len(trj)}ms per shot.")
        logger.info(f"Gradient Shape: {grad.shape} = [Nro, Nshot, 2]")
        logger.info(f"  - Final k deviation from zero after rewinder: {np.linalg.norm(trj[-1], axis=-1)} cm-1")
        logger.info(f"  - Min, Max k position: {trj.min()}, {trj.max()} cm-1")
        logger.info(f"  - Max slew: {np.abs(np.max(slew))} G/cm/ms")
        logger.info(f"  - Max gradient: {np.abs(np.max(grad))} G/cm")

    ymax = max(resx / args.fov_x, resy / args.fov_y) if nx * ny > 1 else 100
    if args.plot:
        fig = plot_waveforms(trj * fov, grad, slew, args.dt, ymax, args.gmax, args.smax)
        fig2 = plot_trj_dcf(trj * fov, dcf, args.dt)
        if args.save:
            fig.savefig(output_dir / 'waveforms.png')
            fig2.savefig(output_dir / 'dcf.png')

    if args.save:
        # for i in range(args.n_inter):
        #     save_waveform_to_cpp(grad[:, i, 0], f'grad_epi_shot_{i+1}_x', clear = i == 0)
        #     save_waveform_to_cpp(grad[:, i, 1], f'grad_epi_shot_{i+1}_y')
        # np.save(output_dir / "trj.npy", ks * args.fov)
        np.save(output_dir / 'grad.npy', grad)
        np.save(output_dir / 'dcf.npy', dcf)

    remove_output()

    fov_out = (args.fov_x, args.fov_y)
    res_out = (args.res_x, args.res_y)
    im_size = compute_im_size(fov_out, res_out, ndim=2)
    
    return GradientDesignOutput(
        output_dir = output_dir,
        trj  = trj * fov,
        grad = grad,
        slew = slew,
        dcf  = dcf,
        fov = fov_out,
        res = res_out,
        im_size = im_size,
        nt_prewin = nt_prewin,
        nt_postwin = nt_postwin,
        nt = nt_read,
    )
        
if __name__ == '__main__':
    args = tyro.cli(EPIConfig)
    generate_epi(args)