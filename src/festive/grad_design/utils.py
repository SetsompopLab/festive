import numpy as np
import cvxpy as cp
from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Literal
from jaxtyping import Float, Int

from ..consts import GAMMABAR

@dataclass
class GradientConfig:
    # I/O
    output_dir: Path = Path('./out/')
    output_name: Optional[str] = None
    use_webagg: bool = True
    save: bool = True
    plot: bool = True
    verbose: bool = True

    # Constraints
    gmax: int = 4  # Maximum gradient amplitude in G/cm
    smax: int = 12 # Maximum slew rate in G/cm/ms
    dt: float = 8e-3 # Gradient sampling time in ms


@dataclass
class GradientDesignOutput:
    # output directory
    output_dir: Path
    # trj scaled in cycles/image
    trj: Float[np.ndarray, "Nt Nshot d"]
    # Gradient scaled in G/cm
    grad: Float[np.ndarray, "Nt Nshot d"]
    # slew scaled in G/cm/ms
    slew: Float[np.ndarray, "Nt Nshot d"]
    # field of view per axis
    fov: Float[np.ndarray, "d"]
    # resolution per axis
    res: Float[np.ndarray, "d"]
    # image size
    im_size: Int[np.ndarray, "d"]
    # density compensation, or weighting function
    dcf: Optional[Float[np.ndarray, "Nt Nshot"]] = None
    # Length of the readout
    nt: Optional[int] = None
    # number of prewinder points for each interleave
    nt_prewin: Optional[Int[np.ndarray, "Nshot"]] = None
    # number of postwinder points for each interleave
    nt_postwin: Optional[Int[np.ndarray, "Nshot"]] = None

    def __str__(self):
        return f"GradientDesignOutput(\n\ttrj.shape={self.trj.shape}\n\tgrad.shape={self.grad.shape}\n\tslew.shape={self.slew.shape}\n\tfov={self.fov}\n\tres={self.res}\n\tim_size={self.im_size}\n\tnt_prewin={self.nt_prewin}\n\tnt_postwin={self.nt_postwin}\n\tnt={self.nt}\n\tdcf.shape={self.dcf.shape if self.dcf is not None else 'None'})"

def ensure_modulo_us(x: float, y: float) -> float:
    """
    Integer divide two inputs in microseconds
    """
    x = int(x)
    y = int(y)
    assert x % y == 0, f"x {x} [us] is not evenly divisible by y {y} [us]"
    return x // y


def plot_waveforms(k, g, s, dt, res, gmax, smax, webagg=False):
    """
    Plot k-space, gradient, and slew rate waveforms.

    Parameters:
    -----------
    k : np.ndarray
        K-space trajectory in cycles/cm
        has shape (N, d) or (N, nshot, d)
    g : np.ndarray
        Gradient waveform in G/cm
        has shape (N, d) or (N, nshot, d)
    s : np.ndarray
        Slew rate waveform in G/cm/ms
        has shape (N, d) or (N, nshot, d)
    dt : float
        Gradient dwell time in ms
    res : float
        Resolution in cycles/cm
    gmax : float
        Max gradient amplitude in G/cm
    smax : float
        Max slew rate in G/cm/ms
    webagg : bool
        Use webagg for plotting
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The figure object
    """
    if k.ndim == 2:
        k = k[:, None]
    if g.ndim == 2:
        g = g[:, None]
    if s.ndim == 2:
        s = s[:, None]

    if webagg:
        import matplotlib
        matplotlib.use('WebAgg')
    fig, axs = plt.subplots(2, 2, figsize=(14,7))
    t = np.arange(0, len(g)) * dt
    nshot = k.shape[1]
    colors = plt.cm.tab10.colors
    ls_args = {'alpha': 0.6, 'linewidth': 0.5}
    labels = ['x', 'y', 'z']
    axs[0,0].set_title('2D trajectory')
    for i in range(nshot):
        pargs = {} if i == 0 else ls_args
        axs[0,0].plot(k[:, i, 0], k[:, i, 1], color=colors[(i + 3) % len(colors)], **pargs)
    axs[0,0].set_aspect('equal')
    axs[0,1].set_title('k(t)')

    for i in range(nshot):
        for j in range(k.shape[-1]):
            pargs = {'label': labels[j]} if i == 0 else ls_args
            axs[0,1].plot(t, k[:, i, j], color=colors[j % len(colors)], **pargs)
    axs[0,1].axhline(y=1/res/2, color='r', linestyle='--', label='Kmax')
    axs[0,1].axhline(y=-1/res/2, color='r', linestyle='--')
    axs[0,1].legend()
    axs[1,0].set_title('g(t)')
    for i in range(nshot):
        for j in range(g.shape[-1]):
            pargs = {'label': labels[j]} if i == 0 else ls_args
            axs[1,0].plot(t[:g.shape[0]], g[:, i, j], color=colors[j % len(colors)], **pargs)
    axs[1,0].axhline(y=gmax, color='r', linestyle='--', label='Gmax')
    axs[1,0].axhline(y=-gmax, color='r', linestyle='--')
    axs[1,0].legend()
    axs[1,1].set_title('s(t)')
    for i in range(nshot):
        for j in range(s.shape[-1]):
            pargs = {'label': labels[j]} if i == 0 else ls_args
            axs[1,1].plot(t[:s.shape[0]], s[:, i, j], color=colors[j % len(colors)], **pargs)
    axs[1,1].axhline(y=smax, color='r', linestyle='--', label='Smax')
    axs[1,1].axhline(y=-smax, color='r', linestyle='--')
    axs[1,1].legend()
    for a in axs.ravel():
        a.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    fig.tight_layout()
    return fig


def plot_trj_dcf(k, dcf, dt, webagg=False):
    """
    Plot k-space, gradient, and slew rate waveforms.

    Parameters:
    -----------
    k : np.ndarray
        K-space trajectory in cycles/cm
        has shape (N, 2) or (N, nshot, 2)
    dcf : np.ndarray
        Density compensation function in G/cm/ms
        has shape (N, 2) or (N, nshot, 2)
    dt : float
        Gradient dwell time in ms
    res : float
        Resolution in cycles/cm
    webagg : bool
        Use webagg for plotting
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The figure object
    """
    if webagg:
        import matplotlib
        matplotlib.use('WebAgg')
    fig, axs = plt.subplots(3, 1, figsize=(14,8))
    t = np.arange(0, len(k)) * dt
    axs[0].set_title('kx')
    axs[1].set_title('ky')
    axs[2].set_title('DCF')
    axs[0].plot(t, k[..., 0], label='Kx')
    axs[1].plot(t, k[..., 1], label='Ky')
    axs[2].plot(t, dcf, label='DCF')
    for a in axs.ravel():
        a.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    fig.tight_layout()
    return fig

def design_rewinder(grad: np.ndarray, 
                    t_rewind: float, 
                    g_max: float, 
                    s_max: float, 
                    dt_grad: float):
    """
    Appends a rewinder to the end of a gradient waveform.

    Parameters:
    -----------
    grad : np.ndarray
        Gradient waveform to append the rewinder to [G/cm]
        has shape (N, 2)
    t_rewind : float
        Rewinder waveform time [ms]
    g_max : float
        Max gradient amplitude [G/cm]
    s_max : float
        Max slew rate [G/cm/ms]
    dt_grad : float
        Gradient dwell time [ms]

    Returns:
    --------
    grad_new : np.ndarray
        New gradient waveform with the rewinder appended [G/cm]
        has shape (N + L, 2)
        where L = round(t_rewind / dt_grad)
    """

    # Create rewinder at fixed length
    L = round(t_rewind / dt_grad)
    gcp = cp.Variable((L, 2))

    # Build constraints
    constraints = [
        gcp[0] == grad[-1], # Start at the end of the gradient
        gcp[-1, 0] == 0, # End at zero
        gcp[-1, 1] == 0, # End at zero
        cp.sum(gcp[:-1], axis=0) + (gcp[-1])/2 + \
        np.sum(grad[1:], axis=0) + grad[0] / 2 == 0.0, # End at center (0) k-space
        cp.sum(cp.square(gcp), axis=1) <= g_max ** 2, # Max gradient
        cp.sum(cp.square(cp.diff(gcp, axis=0)), axis=1) \
            <= (s_max * dt_grad) ** 2, # Max slew rate
    ]

    # Make sure the feasibility problem is DCP
    problem = cp.Problem(cp.Minimize(1), constraints) 
    assert problem.is_dcp(), 'Problem is not DCP, choose larger t_rewind_ms'

    # Solve
    problem.solve(solver=cp.ECOS, verbose=False)
    assert problem.status == cp.OPTIMAL, f'Solution status is {problem.status}'

    # Append to gradient and return new waveforms
    grad_new = np.concatenate((grad, gcp.value), axis=0)

    return grad_new


def gradient_a2b_cp(g: np.ndarray, 
                    s: np.ndarray,
                    gmax: float, 
                    smax: float, 
                    t_interval: float, 
                    dt_grad: float, 
                    ke: np.array = np.array([0.,0.]),
                    ge: np.array = np.array([0.,0.]), 
                    end_slew_max: Optional[float] = None,
                    solver: Literal['ECOS', 'MOSEK'] = 'ECOS',
                    gammabar=GAMMABAR):
    """
    Appends to the end of a gradient waveform to get to new k-space position.

    Parameters:
    -----------
    g : np.ndarray
        Gradient waveform to append to [G/cm]
        has shape (N, 2)
        Default: (0,0)
    g_max : float
        Max gradient amplitude [G/cm]
    s_max : float
        Max slew rate [G/cm/ms]
    t_interval : float
        Appending waveform time [ms]
    dt_grad : float
        Gradient dwell time [ms]
    ke : np.ndarray
        Ending k-space position [cm^-1] desired.
        has shape (2,)
        Default: (0,0)
    ge : np.ndarray
        Ending gradient [G/cm] desired.

    Returns:
    --------
    g_new : np.ndarray
        New gradient waveform with the rewinder appended [G/cm]
        has shape (N + L, 2)
        where L = round(t_rewind / dt_grad)
    """
    assert solver in ['ECOS', 'MOSEK'], f"Solver {solver} not recognized"
    if solver == 'MOSEK':
        if not cp.installed_solvers().count('MOSEK'):
            print("MOSEK not installed, using ECOS instead")
            solver_use = cp.ECOS
        else:
            solver_use = cp.MOSEK
    else:
        solver_use = cp.ECOS

    L = round(t_interval / dt_grad) + 1 # +1 for the redundant starting point
    d = g.shape[-1]
    gi = cp.Variable((L,d))

    # absolute kspace position doesn't matter, but dk does
    ks = (np.sum(g[1:,:], axis=0) + g[0:1,:]/2) * GAMMABAR * dt_grad
    dk = (ke - ks).flatten()
    
    # make starting slew extrapolate from previous slew
    sstart = np.clip(2 * s[-1, :] - s[-2, :], -smax, smax)

    # Build constraints
    constraints = [ 
        gi[0,:] == g[-1], # starting gradient
        gi[-1,:] == ge, # ending gradient
        (gi[1, :] - gi[0, :]) == sstart * dt_grad, # starting slew remains the same
        (cp.sum(gi[1:L-1, :], axis=0) + gi[-1]/2)*GAMMABAR*dt_grad == dk, # ending kspace
        cp.sum(cp.square(gi),axis=1) <= gmax ** 2, # Max gradient constraint
        cp.sum(cp.square(cp.diff(gi, axis=0)),axis=1) <= (smax * dt_grad) ** 2, # Max slew rate constraint]
    ]

    if end_slew_max is not None:
        constraints.append(cp.sum(cp.square((gi[-1, :] - gi[-2, :]))) <= (end_slew_max * dt_grad) ** 2)

    obj = cp.sum(cp.square(cp.diff(cp.diff(gi, axis=0), axis=0)))

    # Make sure the feasibility problem is DCP
    problem = cp.Problem(cp.Minimize(obj), constraints)

    # Solve
    problem.solve(solver=solver_use, verbose=False)
    assert problem.status == cp.OPTIMAL, f'Solution status is {problem.status}'

    # Append to gradient and return new waveforms
    g_add = gi.value[1:] # first point is redundant

    g_new = np.concatenate((g, g_add), axis=0)

    return g_new


def max_slew_ramp(gmax, smax, dt, tol=1e-8):
    """
    gmax: G / cm
    smax : G / cm / ms
    dt : ms

    create ramp from 0 to gmax with max slew rate smax

    return: ramp gradient waveform
    """

    dg_max = smax * dt
    n_pt = int(gmax / dg_max)

    # exact slew condition
    ramp = np.arange(1, n_pt+1) * dg_max

    if ramp[-1] < gmax - tol:
        # inexact slew condition
        ramp = np.linspace(dg_max, gmax, int(gmax/dg_max)+1)

    ramp = np.concatenate([np.zeros(1), ramp])

    return ramp


def min_time_trap_grad(area, gmax, smax, dt, gammabar=GAMMABAR, ensure_checks = True, trim_end_zero=False):
    """
    Create a trapezoidal gradient waveform of minimum time duration with:
    - area = area (G/cm * ms) under entire trap (for ramp-sampled pulses)
    - max gradient amplitude = gmax (G/cm)
    - max slew rate = smax (G/cm/ms)
    - dwell time = dt (ms)
    - trim_end_zero: remove zero at end of waveform if it exists.

    Gyromagnetic ratio expected in kHz/Gauss (default 4.2577 kHz/gauss)

    Return:
    - trap : trapezoidal gradient waveform with area area
    """
    if area == 0:
        return np.zeros((1,))
    assert area > 0, "Area must be positive"

    # create ramp
    ramp = max_slew_ramp(gmax, smax, dt)

    # case where ramps have too much area
    area_tol = area * (1+1e-6)
    while np.sum(ramp) * dt * 2 > area_tol:
        # shorten ramp
        ramp = ramp[:-1]

    # case where ramp does not have enough area
    if np.sum(ramp) * dt * 2 < area:

        gplat = ramp[-1]

        rem_area = area - np.sum(ramp) * dt * 2

        n_plateau = int(np.ceil((rem_area / dt) / gplat)) # how many samples to plateau
        
        pw_plateau = np.ones(n_plateau) * gplat

    else:
        pw_plateau = np.array([])

    # form full gradient
    g_trap = np.concatenate(
        [
            ramp,
            pw_plateau,
            ramp[::-1],
        ]
    )

    # trap area should be >= area. scale accordingly.
    g_trap = g_trap * area / (np.sum(g_trap) * dt)

    s_trap = np.diff(g_trap) / dt
    if ensure_checks:
        assert np.all(np.abs(s_trap) <= smax), "Slew rate constraint violated"
        assert np.all(np.abs(g_trap) <= gmax), "Gradient constraint violated"

    if trim_end_zero:
        tol = 1e-6
        if (abs(g_trap[0]) < tol) and (abs(g_trap[-1]) < tol):
            g_trap = g_trap[:-1]

    return g_trap
