"""
General helpful functions for waveform processing.
"""

from typing import Literal, Union

import numpy as np
import torch
from scipy import integrate
from scipy.interpolate import interp1d

from ..consts import GAMMABAR

def shift(
    x: Union[np.ndarray, torch.Tensor], shift: float, axis: int = 0
) -> Union[np.ndarray, torch.Tensor]:
    """
    Perform a shift by a potentially fractional index length.

    Parameters
    ----------
    x : array
        The array to shift
    shift : float
        The shift to apply. If shift > 0, the array is shifted to the right.
    axis : int
        The axis to shift along.

    Returns
    -------
    y : array
        The shifted array
    """

    if shift == 0:
        return x

    N = x.shape[axis]

    dev, dtype = None, None
    if isinstance(x, torch.Tensor):
        dev = x.device
        dtype = x.dtype
        x = x.detach().cpu().numpy()

    # interpolate along first axis to inds shifted by shift
    new_inds = np.arange(N) + shift
    old_inds = np.arange(N)

    # perform fractional shift
    interp_function = interp1d(old_inds, x, kind="linear", fill_value="extrapolate", axis=axis)
    y = interp_function(new_inds)

    if dev is not None:
        y = torch.from_numpy(y).to(device=dev, dtype=dtype)

    return y


def upsample_waveform(
    waveform: Union[np.ndarray, torch.Tensor], M: int, axis: int = 0
) -> Union[np.ndarray, torch.Tensor]:
    """
    Upsample the gradient waveform by a factor of M

    Parameters
    ----------
    waveform : array
        The gradient waveform to upsample
    M : int
        The upsampling factor
    axis : int
        The axis to upsample along

    Returns
    -------
    waveform_up : array
        The upsampled waveform
    """

    dev, dtype = None, None
    if isinstance(waveform, torch.Tensor):
        dev = waveform.device
        dtype = waveform.dtype
        waveform = waveform.detach().cpu().numpy()

    N = waveform.shape[axis]
    x = np.arange(0, N * M, M)
    xq = np.arange(0, N * M)

    # Perform linear interpolation
    # fill_value = 0 if last value in array is close to 0
    last_vals = waveform.take(-1, axis=axis)
    if np.abs(np.sum(last_vals)) < 1e-3 * np.max(np.abs(waveform)):
        interp_function = interp1d(
            x, waveform, kind="linear", fill_value=0, bounds_error=False, axis=axis
        )
    else:
        interp_function = interp1d(x, waveform, kind="linear", fill_value="extrapolate", axis=axis)
    waveform_up = interp_function(xq)

    if dev is not None:
        waveform_up = torch.from_numpy(waveform_up).to(device=dev, dtype=dtype)

    return waveform_up


def derive_gradient_waveforms(
    waveform: Union[np.ndarray, torch.Tensor],
    waveform_name: Literal["trj", "grad", "slew"],
    dt: float,
    time_axis: int = 0,
    integration_method: Literal["cumtrapz", "rect"] = "cumtrapz",
) -> tuple[
    Union[np.ndarray, torch.Tensor],
    Union[np.ndarray, torch.Tensor],
    Union[np.ndarray, torch.Tensor],
]:
    """
    Given either trj, grad, or slew, get the other 2 waveforms.

    Parameters:
    -----------
    waveform : np.ndarray
        The waveform to derive from. Expect one of the following:
        - 'trj': trajectory in cycles/cm
        - 'grad': gradient in G/cm
        - 'slew': slew rate in G/cm/ms
    waveform_name : str
        The name of the input waveform, either 'trj', 'grad', or 'slew'
    dt : float
        The time step of the waveform, in ms
    time_axis : int
        The time axis of the waveform to derive/integrate over
    integration_method: str
        The method to use for integration. Options are 'cumtrapz' or 'rect'.
        Should use 'cumtrapz' for MRI. 'rect' is for testing purposes only.

    Returns:
    --------
    (trj, grad, slew) : tuple
        The derived waveforms, in units of 1/cm, G/cm, and G/cm/ms respectively

    NOTE: trj converted to units of cycles/cm by dividing cycles/image by FOV (in cm)
    """

    assert waveform_name.lower() in [
        "trj",
        "grad",
        "slew",
    ], f"waveform_name {waveform_name} not recognized"
    assert integration_method in ["cumtrapz", "rect"]

    dev, dtype = None, None
    if isinstance(waveform, torch.Tensor):
        dev = waveform.device
        dtype = waveform.dtype
        waveform = waveform.detach().cpu().numpy()

    append_slc = tuple(
        [slice(-1, None) if i == time_axis else slice(None) for i in range(waveform.ndim)]
    )

    if integration_method == "cumtrapz":
        int_func = lambda x: integrate.cumulative_trapezoid(x, dx=dt, axis=time_axis, initial=0)
    elif integration_method == "rect":
        int_func = lambda x: np.cumsum(x * dt, axis=time_axis)

    if waveform_name.lower() == "trj":
        trj = waveform  # cycles/cm
        grad = np.diff(trj, append=trj[append_slc], axis=time_axis) / (dt * GAMMABAR)  # G/cm
        slew = np.diff(grad, append=grad[append_slc], axis=time_axis) / dt  # G/cm/ms

    elif waveform_name.lower() == "grad":
        grad = waveform  # G/cm
        slew = np.diff(grad, append=grad[append_slc], axis=time_axis) / dt  # G/cm/ms
        trj = int_func(grad) * GAMMABAR

    elif waveform_name.lower() == "slew":
        slew = waveform
        grad = int_func(slew)  # G/cm
        trj = int_func(grad) * GAMMABAR  # cycles/cm

    if dev is not None:
        trj = torch.from_numpy(trj).to(device=dev, dtype=dtype)
        grad = torch.from_numpy(grad).to(device=dev, dtype=dtype)
        slew = torch.from_numpy(slew).to(device=dev, dtype=dtype)

    return trj, grad, slew
