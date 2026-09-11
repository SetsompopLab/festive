"""
Generates variable-density spiral gradient waveform.
"""

import numpy as np
import tyro
from loguru import logger
from dataclasses import dataclass
from einops import einsum

from sigpy.mri.rf.trajgrad import min_time_gradient

from ..data_processing.waveforms import derive_gradient_waveforms
from ..utils import compute_im_size
from .utils import (
    GAMMABAR, 
    GradientConfig, 
    GradientDesignOutput,
    plot_waveforms, 
)
from .io import setup_output, remove_output

@dataclass
class RosetteConfig(GradientConfig):
    # General Parameters
    fov: int = 22  # Field of View in cm
    res: float = 0.1  # Resolution in cm
    n_inter: int = 4 # Number of interleaves

    # Rosette Design Parameters
    n1: int = 43
    n2: int = 37
    npoints: int = 5000 # Number of points to design initial trajectory in

    # add zeros at beginning
    prepend_zeros: int = 0


def rosetteTraj(res, n1=7, n2=5, npoints=int(1e3)):
    """
    Designs a rosette trajectory in arbitrary parameterization with the desired k-space coverage.
    Code courtey of Matthew McCready

    Parameters
    ----------
    fov : float
        Field of view for trajectory [cm].
    res : float
        Resolution for trajectory [cm].
    nshots : int, optional
        Number of shots to use. Defaults to 1.
    npoints : int, optional
        Number of points to discretize trajectory into. Longer trajectories require more points.

    Returns
    -------
    C : ndarray
        K-space spiral trajectory as a 1D complex array [cm^-1].
    """
    t = np.linspace(0, 0.5, num=npoints)
    kmax = 1 / (2 * res)
    C = kmax * np.sin(2 * np.pi * n1 * t) * np.exp(1j * 2 * np.pi * n2 * t)
    C = C[:, np.newaxis]
    return C


def generate_rosette(args: RosetteConfig) -> GradientDesignOutput:
    """
    Rosette Design Function

    Parameters
    ----------
    args : RosetteConfig
        The configuration for the rosette design.
    
    Returns
    -------
    grad : np.ndarray
        The gradient waveform sampled at args.dt. Shape (Nro, Ninter, 2)
    """

    n_inter = args.n_inter

    # For Saving
    output_name = args.output_name or f'rosette_{args.n_inter}shot_{args.fov}fov_{args.res}res_{args.smax}mxs_{args.gmax}mxg'
    output_dir = args.output_dir / output_name
    output_dir = setup_output(output_dir, args=args)

    nt_prewin = np.zeros((n_inter,), dtype=int)
    nt_postwin = np.zeros((n_inter,), dtype=int)
        
    # Trajectory
    trj = rosetteTraj(args.res, n1=args.n1, n2=args.n2, npoints=args.npoints)
    trj_first = np.concatenate([trj.real, trj.imag, trj.real * 0], axis=-1)

    # Min time on the first interleave
    g, k, s, time = min_time_gradient(trj_first, 
                                    gmax=args.gmax*0.99, 
                                    smax=args.smax*0.99, 
                                    dt=args.dt,
                                    gamma=GAMMABAR,
                                    gfin=0)
    g = g[..., :2]
    
    if args.prepend_zeros > 0:
        g = np.concatenate((np.zeros((args.prepend_zeros, 2)), g), axis=0)
        if args.prepend_zeros > 1:
            nt_prewin += (args.prepend_zeros - 1)
    
    # ensure gradient is even length.
    if len(g) % 2 == 1:
        g = np.concatenate((g, np.zeros((1, 2))), axis=0)
        nt_postwin += 1

    time = np.arange(len(g)) * args.dt

    # get slew and trajectory.
    k, g, s = derive_gradient_waveforms(g, 'grad', args.dt)

    # make sure design constraints met
    if args.verbose:
        logger.info(f"Trajectory designed for {n_inter} interleaves")
        logger.info(f'  - {k.shape[0]} samples, {time.max():.2f}[ms]')
        logger.info(f"  - Final k position after rewinder: {k[-1]} cm-1")
        logger.info(f"  - Min, Max k position: {k.min()}, {k.max()} cm-1")
        logger.info(f"  - Max slew: {np.abs(np.max(s))} G/cm/ms")
        logger.info(f"  - Max gradient: {np.abs(np.max(g))} G/cm")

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

    if args.plot:
        fig = plot_waveforms(ks * args.fov, gs, ss, args.dt, ymax, args.gmax, args.smax, webagg=args.use_webagg)

    if args.save:
        if args.plot:
            fig.savefig(output_dir / 'waveforms.png')
        np.save(output_dir / "grad.npy", gs)

    remove_output()

    return GradientDesignOutput(
        output_dir = output_dir,
        trj  = ks * args.fov,
        grad = gs,
        slew = ss,
        dcf  = None,
        fov = (args.fov, args.fov),
        res = (args.res, args.res),
        im_size = compute_im_size(args.fov, args.res, ndim=2),
        nt_prewin = nt_prewin,
        nt_postwin = nt_postwin,
        nt = len(gs) - min(nt_prewin).item() - min(nt_postwin).item(),
    )
        
if __name__ == '__main__':
    args = tyro.cli(RosetteConfig)
    generate_rosette(args)