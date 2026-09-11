"""
EPTI single-shot Trajectory with kyt triangle wave ky sampling 
(Meant for Festive Calibration shots, not tested for imaging)
"""

import numpy as np
import tyro
from typing import Optional
from dataclasses import dataclass

from ..utils import compute_im_size
from ..data_processing.waveforms import derive_gradient_waveforms
from .utils import plot_waveforms, min_time_trap_grad, GAMMABAR, GradientDesignOutput, GradientConfig
from .io import setup_output, remove_output, save_waveform_to_cpp

from loguru import logger

@dataclass
class EPTIConfig(GradientConfig):
    # General Params 
    fov_x: float = 22.0  # Field of View in x in cm
    fov_y: Optional[float] = None  # Field of View in y in cm. Defaults to fov_x if not provided.
    nx: int = 3 # if ny=3, use nx=4 for 3x3 with n_overlap somewhere around 8-10 (needs tuning)
    ny: int = 3
    Ry: int = 1 # acceleration in Y (increase blip size)

    y_dir: int = 1 # positive is top-down, -1 is bottom-up. Flip for Top-Up
    x_dir: int = 1 # positive is left-right, -1 is right-left. Flip for Dual-Polarity
    ramp_sampling: bool = True # use ramp sampling with efficient ky blipping simultaneously to kx 

    # Different ways to parameterize the echo train. Must supply one of these
    N_ro: Optional[int] = None # samples in final readout
    N_te: Optional[int] = 50 # samples in echo train. N_te = 1 is EPI  

    # Prepending zeros
    N_prepend_zeros: Optional[int] = 0 # prepend zeros to the beginning of the gradient waveform


def generate_epti(args: EPTIConfig = EPTIConfig()) -> GradientDesignOutput:
    """
    2D EPTI Design Function
    """

    assert (args.N_ro is not None) or (args.N_te is not None), "Need to specify only 1 of N_ro or N_te"
    if args.N_ro is not None:
        assert args.N_ro % 2 == 0, "N_ro must be even"
    if args.N_te == 1:
        raise ValueError("Use mr_sequences.generate_epi(mr_sequences.EPIConfig) for better EPI behavior.")

    assert args.dt == round(args.dt * 1000) / 1000, "dt must be rounded to nearest us"

    N_ro_str = f"_{args.N_ro:0.0f}samples" if args.N_ro is not None else ""
    N_te_str = f"_{args.N_te:0.0f}Nt" if args.N_te is not None else ""
    output_name = args.output_name or f'EPTI_1shot_{args.nx}x{args.ny}_{int(args.gmax)}mxg_{int(args.smax)}mxs{N_ro_str}{N_te_str}'
    output_dir = args.output_dir / output_name
    output_dir = setup_output(output_dir, args=args)

    fov_x = args.fov_x
    fov_y = args.fov_y
    if fov_y is None:
        fov_y = fov_x
    fov = np.array([fov_x, fov_y])

    # ramp sampling requires going a bit farther out in x
    if args.ramp_sampling:
        nx = args.nx + 1
    else:
        nx = args.nx
    ny = args.ny
    assert ny % 2 == 1, "EPTI only implemented for ny odd."

    if (args.Ry > 1):
        assert (ny - 1) % args.Ry == 0, "ensure (ny - 1) % Ry = 0"
        nyline = (ny - 1) // args.Ry + 1
    else:
        nyline = ny

    # definitions
    if nx == 1:
        resx = 0
        kmax_x = 0
    else:
        resx = fov_x/ (nx-1)
        kmax_x = 1/(2*resx)
    if ny == 1:
        resy = 0
        kmax_y = 0
    else:
        # TODO: allow an option to sample the center
        resy = fov_y / (ny-1)
        kmax_y = 1/(2*resy)
    dk_x = 1/fov_x
    dk_y = 1/fov_y

    # Edge case
    if args.nx == 1 and args.ny == 1:
        assert args.N_ro is not None, "Need to specify args.N_ro for FID readout"
        grad = np.zeros((args.N_ro,2))
        dcf = np.zeros((args.N_ro,))
        echo_spacing = 0
    else:

        # Basic building blocks
        grad_pw_x = min_time_trap_grad(kmax_x / GAMMABAR, args.gmax, args.smax, args.dt, trim_end_zero=True)
        grad_pw_y = min_time_trap_grad(kmax_y / GAMMABAR, args.gmax, args.smax, args.dt, trim_end_zero=True)
        grad_ro_x = min_time_trap_grad(kmax_x * 2 / GAMMABAR, args.gmax, args.smax, args.dt, trim_end_zero=True)

        # scale pw gradients to be the same
        if nx > ny:
            grad_pw_y = grad_pw_x / kmax_x * kmax_y
        elif ny > nx:
            grad_pw_x = grad_pw_y / kmax_y * kmax_x

        if args.verbose:
            def print_g_s(grad, name=""):
                logger.info(f"{name}Smax: {np.max(np.abs(np.diff(grad)) / args.dt):0.2f}G/cm/ms Gmax: {np.abs(np.max(grad)):0.2f} G/cm, len: {len(grad)}")

            print_g_s(grad_pw_x, "PWx:  ")
            print_g_s(grad_pw_y, "PWy:  ")
            print_g_s(grad_ro_x, "ROx:  ")

        # build echo train
        gx_echo, gy_echo = [], []

        if ny == 1:
            # no ky blips
            l_echo = len(grad_ro_x)
            l_pre = len(grad_pw_x)
            l_post = len(grad_pw_x)
            echo_spacing = int(l_echo * args.dt * 1e3) # in us
            if args.verbose:
                logger.info(f"Echo spacing: {echo_spacing}us (freq = {1/(echo_spacing * 2 * 1e-6):0.2f}Hz)")

            if args.N_ro is not None:
                N_echo_pairs = (args.N_ro - (l_pre + l_post)) // (l_echo * 2)
                N_echo = N_echo_pairs * 2
            elif args.N_te is not None:
                N_echo = args.N_te

            for k in range(N_echo):
                gx_echo.append(grad_ro_x * (-1)**(k + (args.x_dir == -1)))

            gx_echo = np.concatenate(gx_echo)
            gy_echo = gx_echo * 0

            grad_pw_y = grad_pw_y * 0

            if args.verbose:
                logger.info(f"Number of echoes: {N_echo}")
                logger.info(f"Number of ky lines: {N_echo}")

        else:
            # additionally design of ky blip 
            grad_blip_y = min_time_trap_grad(dk_y * args.Ry / GAMMABAR, args.gmax, args.smax, args.dt, trim_end_zero=True)

            if args.verbose:
                print_g_s(grad_blip_y, "Blpy: ")

            if args.ramp_sampling:
                n_overlap = (len(grad_blip_y) // 2) * 2 # ensure even
                if args.verbose:
                    logger.info(f"Using ramp sampling with overlap of {n_overlap} samples")
            else:
                n_overlap = 0 

            # ky blips
            l_echo = (len(grad_ro_x) + len(grad_blip_y) - n_overlap) * (nyline - 1)
            l_pre = len(grad_pw_x)
            l_post = len(grad_pw_x)

            echo_spacing = int(len(grad_ro_x) * args.dt * 1e3) # in us
            echo_spacing_full = int(l_echo * args.dt * 1e3) # in us
            if args.verbose:
                logger.info(f"Echo spacing: {echo_spacing}us (freq = {1/(echo_spacing * 2 * 1e-6):0.2f}Hz)")
                logger.info(f"TE space (full acq): {echo_spacing_full}us (freq = {1/(echo_spacing_full * 2 * 1e-6):0.2f}Hz)")

            if args.N_ro is not None:
                N_echo_init = (args.N_ro - (l_pre + l_post)) // (l_echo)
                padding = len(grad_ro_x) if (N_echo_init % 2) == 0 else 10
                N_echo = (args.N_ro - (l_pre + l_post + padding)) // (l_echo)
            elif args.N_te is not None:
                N_echo = args.N_te

            gx_sign = -1 if args.x_dir == -1 else 1

            for k in range(N_echo):
                g_blip_sign = -1 if k % 2 == 0 else 1

                for i in range(nyline-1):

                    gx_echo.append(grad_ro_x * gx_sign)
                    gx_sign *= -1

                    if k == 0 and i == 0:
                        gy_echo.append(grad_ro_x[n_overlap//2:] * 0)
                    else:
                        gy_echo.append(grad_ro_x[n_overlap:] * 0)
                    
                    gy_echo.append(grad_blip_y * (g_blip_sign * args.y_dir))

                    # odd echo edge case
                    if k == N_echo - 1 and i == nyline - 2:
                        gx_echo.append(grad_blip_y[n_overlap:] * 0)
                        gx_echo.append(grad_ro_x * gx_sign)
                        gy_echo.append(grad_ro_x[n_overlap//2:] * 0)

                    else:
                        if k == (N_echo - 1) and i == nyline - 2:
                            gx_echo.append(grad_blip_y[n_overlap//2:] * 0)
                        else:
                            gx_echo.append(grad_blip_y[n_overlap:] * 0)

            gx_echo = np.concatenate(gx_echo)
            gy_echo = np.concatenate(gy_echo)

            if args.verbose:
                logger.info(f"Number of echoes: {N_echo}")
                logger.info(f"Number of ky lines: {N_echo * (nyline-1)}")

        # checks for stitching
        tol = 1e-4
        if not ((abs(gx_echo[-1]) < tol) or (abs(grad_pw_x[0]) < tol)):
            gx_echo = np.concatenate([gx_echo, np.zeros((1,))])
            gy_echo = np.concatenate([gy_echo, np.zeros((1,))])
        if not ((abs(gy_echo[-1]) < tol) or (abs(grad_pw_y[0]) < tol)):
            gx_echo = np.concatenate([gx_echo, np.zeros((1,))])
            gy_echo = np.concatenate([gy_echo, np.zeros((1,))])
        if not ((abs(gx_echo[0]) < tol) or (abs(grad_pw_x[-1]) < tol)):
            gx_echo = np.concatenate([np.zeros((1,)), gx_echo])
            gy_echo = np.concatenate([np.zeros((1,)), gy_echo])
        if not ((abs(gy_echo[0]) < tol) or (abs(grad_pw_y[-1]) < tol)):
            gx_echo = np.concatenate([np.zeros((1,)), gx_echo])
            gy_echo = np.concatenate([np.zeros((1,)), gy_echo])
        
        grad_echo = np.stack([gx_echo, gy_echo], axis=1)

        # weighting function
        dcf_echo = np.abs(gx_echo) / np.max(np.abs(gx_echo))
        
        grad_prewin = np.stack([grad_pw_x * args.x_dir * -1, grad_pw_y * args.y_dir], axis=1)

        if N_echo == 1:
            if ny % 2 == 0:
                grad_postwin = np.stack([grad_pw_x * args.x_dir, grad_pw_y * args.y_dir], axis=1)
            else:
                grad_postwin = np.stack([grad_pw_x * args.x_dir * -1, grad_pw_y * args.y_dir], axis=1)
        else:
            gtmp = np.concatenate([grad_prewin, grad_echo])
            ktmp_end = derive_gradient_waveforms(gtmp, 'grad', args.dt)[0][-1]
            gx_pw_sign = -1 if (ktmp_end[0] > 0) else 1
            gy_pw_sign = -1 if (ktmp_end[1] > 0) else 1
            grad_postwin = np.stack([grad_pw_x * gx_pw_sign, grad_pw_y * gy_pw_sign], axis=1)

        N_echo = int(N_echo)

        if args.verbose:
            logger.info(f"Read time: {len(gx_echo) * args.dt}ms")
            logger.info(f"Read samples: {len(gx_echo)}")

        grad = np.concatenate([grad_prewin, grad_echo, grad_postwin])
        dcf = np.concatenate([grad_prewin[:, 0] * 0, dcf_echo, grad_postwin[:, 0] * 0])
        
        # unweight parts where ky changes
        dcf[np.abs(grad[:, 1]) > 0] = 0

    # add zero to end if not there
    if (np.abs(grad[-1, :]) > 1e-5).any():
        grad = np.concatenate([grad, np.zeros((1, 2))])
        dcf = np.concatenate([dcf, np.zeros((1,))])

    if args.N_ro is not None and len(grad) < args.N_ro:
        grad = np.concatenate([grad, np.zeros((args.N_ro - grad.shape[0], 2))])
        dcf = np.concatenate([dcf, np.zeros((args.N_ro - dcf.shape[0],))])

    if args.N_ro is not None and len(grad) > args.N_ro:
        raise ValueError(f"Gradient waveform is too long. {len(grad)} > {args.N_ro}")

    # Prepend zeros
    if args.N_prepend_zeros > 0:
        grad = np.concatenate([np.zeros((args.N_prepend_zeros, 2)), grad])
        dcf = np.concatenate([np.zeros((args.N_prepend_zeros,)), dcf])

    # ensure gradient is even length.
    if len(grad) % 2 == 1:
        grad = np.concatenate((grad, np.zeros((1, 2))), axis=0)
        dcf = np.concatenate((dcf, np.zeros((1,))), axis=0)

    trj, grad, slew = derive_gradient_waveforms(grad, 'grad', args.dt)

    # scale cycles/img [-N/2, N/2]
    trj = trj * fov

    # make sure design constraints met
    if args.verbose:
        logger.info(f"1-shot EPI designed with total duration {args.dt * len(trj)}ms per shot.")
        logger.info(f"  - Final k position after rewinder: {trj[-1]} cycles/image")
        logger.info(f"  - Min, Max k position: {trj.min()}, {trj.max()} cycles/image")
        logger.info(f"  - Max slew: {np.abs(np.max(slew))} G/cm/ms")
        logger.info(f"  - Max gradient: {np.abs(np.max(grad))} G/cm")

    ymax = max(resx / fov_x, resy / fov_y) if nx * ny > 1 else 100
    if args.plot:
        fig = plot_waveforms(trj, grad, slew, args.dt, ymax, args.gmax, args.smax)

    if args.save:
        save_waveform_to_cpp(grad[:, 0], 'grad_epti_cal_x', clear=True)
        save_waveform_to_cpp(grad[:, 1], 'grad_epti_cal_y')

        fig.savefig(output_dir / 'waveforms.png')

        # Scaled to image dims
        np.save(output_dir / 'trj.npy', trj)
        np.save(output_dir / 'grad.npy', grad)
        np.save(output_dir / 'dcf.npy', dcf)

    remove_output()
    
    fov_out = (fov_x, fov_y)
    res_out = (resx, resy)
    im_size = compute_im_size(fov_out, res_out, ndim=2)
    return GradientDesignOutput(
        output_dir=output_dir,
        trj=trj,
        grad=grad,
        slew=slew,
        dcf=dcf,
        fov = fov_out,
        res = res_out,
        im_size = im_size,
    )
        
if __name__ == '__main__':
    args = tyro.cli(EPTIConfig)
    generate_epti(args)