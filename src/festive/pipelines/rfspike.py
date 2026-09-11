"""
Addresses RF data spiking in k-space data sometimes observed on terraX system.
"""

from typing import Optional, Dict, Any, Union
import gc
import numpy as np
import torch
from jaxtyping import Float, Complex, Bool

from mr_util.despike import rf_spike_filter
from mr_util.utils import tqdm_batch_iterator

def ksp_norm_memsafe(
    ksp: Complex[torch.Tensor, "Coil ... T Shot"],
    device: torch.device,
    verbose: bool = True,
    safety_frac: float = 0.8,
) -> torch.Tensor:
    """
    Compute ||ksp|| over the Coil dimension, batching over B to avoid OOM.

    Args:
        ksp: Complex tensor of shape (Coil, B, T, Shot)
        device: Device on which to perform the norm computation
        verbose: Whether to show progress
        safety_frac: Fraction of currently free GPU memory to consider usable

    Returns:
        Tensor of shape (B, T, Shot) on `device`
    """
    batch_dims = ksp.shape[1:-2]
    C = ksp.shape[0]
    T, S = ksp.shape[-2:]
    B = int(np.prod(batch_dims).item())
    ksp = ksp.reshape(C, B, T, S)

    # Output of norm over Coil dimension is real-valued
    out_dtype = torch.float32 if ksp.dtype in (torch.complex64, torch.float32) else torch.float64

    # Estimate usable batch size
    if device.type == "cuda":
        free_mem, _ = torch.cuda.mem_get_info(device)
        usable_mem = int(free_mem * safety_frac)

        complex_bytes = ksp.element_size()  # already includes full complex element size
        real_bytes = torch.empty((), dtype=out_dtype).element_size()

        bytes_per_b = C * T * S * (complex_bytes + real_bytes) + T * S * real_bytes

        batch_size = max(usable_mem // max(bytes_per_b, 1), 1)
        batch_size = min(batch_size, B)
    else:
        batch_size = B

    ksp_norm = torch.empty((B, T, S), dtype=out_dtype, device=device)
    for iL, iR in tqdm_batch_iterator(B, batch_size, disable=not verbose, leave=False, desc="Computing ksp norm"):
        ksp_norm[iL:iR] = torch.linalg.vector_norm(ksp[:, iL:iR].to(device), dim=0)

    ksp_norm = ksp_norm.reshape(*batch_dims, T, S)

    torch.cuda.empty_cache()
    gc.collect()

    return ksp_norm

def get_rf_spike_mask(
    ksp: Complex[torch.Tensor, "Coil Slc [Rep] T Shot"],
    trj: Float[torch.Tensor, "[Rep] T Shot d"],
    grad: Float[torch.Tensor, "T Shot d"],
    dt: float,
    device: torch.device,
    verbose: bool = True,
    debug: bool = False,
    rf_spike_filter_kwargs: Optional[Dict[str, Any]] = dict(
        freq_ranges = [(400, 1200)],
        height_factor = 2.0,
    )
) -> Bool[torch.Tensor, "Coil Slc [Rep] T Shot"]:
    """
    Generate a mask of invalid indices in the k-space data.
    Hard-coded for festgre sequence dimensions.
    """

    # check input dimensions
    has_rep = False
    if ksp.ndim == 4:
        assert trj.ndim == 3, f"trj has invalid number of dimensions: {trj.ndim}"
        ksp = ksp[:, :, None]
        trj = trj[None,]
    elif ksp.ndim == 5:
        has_rep = True
        assert trj.ndim == 4, f"trj has invalid number of dimensions: {trj.ndim}"
    else:
        raise ValueError(f"ksp has invalid number of dimensions: {ksp.ndim}")

    # compute norm of ksp along coil dimension with looping over slice dimension
    ksp_cc = ksp_norm_memsafe(ksp, device, verbose=verbose)

    # generate mask
    out = rf_spike_filter(
        ksp_cc,
        trj, 
        grad, 
        dt,
        verbose=verbose,
        return_valid = True,
        return_ksp_detrended = debug,
        **rf_spike_filter_kwargs,
    )

    if debug:
        rf_spike_mask, ksp_detrended, ksp_thresh = out
        rf_spike_mask = rf_spike_mask.cpu()
        ksp_detrended = ksp_detrended.cpu()
        ksp_thresh = ksp_thresh.cpu()
    else:
        rf_spike_mask = out.cpu()
        ksp_detrended = None
        ksp_thresh = None

    if debug:
        # plot masks generated with interactive plot
        print("[DEBUG]: plotting ksp and masks generated with interactive plot")
        import panel as pn
        import bokeh.plotting as bkp
        from bokeh.models import Slider, ColumnDataSource, Legend
        pn.extension('bokeh')
        pk_mask = (~rf_spike_mask).cpu().numpy()
        ksp_np = ksp_cc.abs().cpu().numpy()
        ksp_detrended_np = ksp_detrended.abs().cpu().numpy()
        ksp_thresh_np = ksp_thresh.cpu().numpy()

        Nslc = pk_mask.shape[0]
        Nofs = pk_mask.shape[1]
        T = pk_mask.shape[2]
        Nshot = pk_mask.shape[3]
        def data_dict(z, r, s):
            msk = pk_mask[z, r, :, s].astype(float)
            ksp_val = ksp_np[z, r, :, s]
            ksp_filt = ksp_val * (~(msk.astype(bool))).astype(float)
            ksp_detrended_val = ksp_detrended_np[z, r, :, s]
            ksp_thresh_val = ksp_thresh_np[z, r, :, s]

            return dict(
                x = np.arange(T),
                msk = msk,
                abs = ksp_val,
                filt = ksp_filt,
                detrended = ksp_detrended_val,
                thresh = ksp_thresh_val,
            )
        z0, r0, s0 = 0, 0, 0
        source = ColumnDataSource(data=data_dict(z0, r0, s0))
        p1 = bkp.figure(height=250, width=1500, title="Peak mask (fast and gt)", x_axis_label="Readout", y_axis_label="Mask value")
        l1_1 = p1.line('x', 'msk', source=source, line_width=2, color="orange", alpha=0.5, legend_label="masked inds")
        p1.legend.location = "top_left"

        p2 = bkp.figure(height=250, width=1500, title="|Ksp|", x_axis_label="Readout", y_axis_label="ksp.abs()", x_range=p1.x_range, y_axis_type="log")
        l2_1 = p2.line('x', 'abs', source=source, line_width=1, color="black")

        p3 = bkp.figure(height=250, width=1500, title="|Ksp| (filtered)", x_axis_label="Readout", y_axis_label="ksp.abs() * mask", x_range=p1.x_range, y_axis_type="log")
        l3_1 = p3.line('x', 'filt', source=source, line_width=1, color="green", legend_label="filtered abs")

        p4 = bkp.figure(height=250, width=1500, title="|Ksp| (detrended & normalized for peak thresholding)", x_axis_label="Readout", y_axis_label="ksp.abs() - ksp.abs().trend()", x_range=p1.x_range, y_axis_type="log")
        l4_1 = p4.line('x', 'detrended', source=source, line_width=1, color="blue", legend_label="detrended abs")
        l4_2 = p4.line('x', 'thresh', source=source, line_width=1, color="red", legend_label="thresh")

        def update_plot(z, r, s):
            source.data = data_dict(z, r, s)
        z_slider = Slider(start=0, end=Nslc-1, value=z0, step=1, title="z (slice)")
        r_slider = Slider(start=0, end=Nofs-1, value=r0, step=1, title="r (offset)")
        s_slider = Slider(start=0, end=Nshot-1, value=s0, step=1, title="s (shot)")
        def _callback(attr, old, new):
            update_plot(z_slider.value, r_slider.value, s_slider.value)
        z_slider.on_change('value', _callback)
        r_slider.on_change('value', _callback)
        s_slider.on_change('value', _callback)
        layout = pn.Column(
            pn.Row(z_slider, r_slider, s_slider),
            bkp.column(p1, p2, p4, p3),
        )
        try:
            pn.serve(layout, show=True, title="RF Spike Mask Debugger")
        except RuntimeError as e:
            print(f"Error serving panel: {e}")

    if verbose:
        # print percent filtered
        spik_tot = rf_spike_mask.sum()
        n = np.prod(rf_spike_mask.shape)
        spik_frac = (n - spik_tot) / n
        print(f"Percent ksp data filtered: {spik_frac*100:.2f}%")

    # remove rep dimension
    if not has_rep:
        rf_spike_mask = rf_spike_mask[:, 0]

    return rf_spike_mask

