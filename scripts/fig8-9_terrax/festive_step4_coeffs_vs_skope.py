"""
This script generates the plot of spherical harmonic coefficients between FESTiVE and Skope variants
for the MRM paper.
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('webagg')
plt.rcParams['text.usetex'] = False

from pathlib import Path
from festive.dataloader.psdconfig import load_header
from festive.dataloader.coordinates import get_imaging_coordinates
from festive.data_processing.waveforms import derive_gradient_waveforms
from festive.fit.sh import SH_COEFFICIENT_NAMES
from festive.plot.sh import find_worst_case_phase

from skope.skope_helpers import load_skope_0p3mm, SKOPE_ROOT

scan_folder = Path(__file__).parent.parent.parent / "data" / "fig8-9" / "scans" / "FestiveCal"
header = load_header(scan_folder / "header.yaml")
trjd = torch.load(scan_folder / "target" / "trj.pt", weights_only=True, map_location="cpu")
mask = torch.load(scan_folder / "source" / "recon" / "recons.pt", map_location="cpu")["mps"].norm(dim=0) > 0
coords = get_imaging_coordinates(header, mask.shape[:2])
grad_nom = trjd["grad"]
trj_nom = trjd["trj"]

# Festive
fc = torch.load(scan_folder / "festive" / "coeffs.pt", weights_only=True, map_location="cpu")
kspha_festive = fc["coeffs"]
kspha_times = (fc["times"] - fc["times"][0])[:, 0]
tslc = slice(0, None)
tt = kspha_times[tslc].cpu().numpy() * 1e3
tt = tt - tt.min()
ttmax = tt.max() + 0.5

# Skope Variants
kspha_stitch = load_skope_0p3mm(
    skope_type = "stitch",
    skope_root = SKOPE_ROOT,
)
kspha_raw = load_skope_0p3mm(
    skope_type = "raw",
    skope_root = SKOPE_ROOT,
)
kspha_rescale = load_skope_0p3mm(
    skope_type = "rescale_after_truncated",
    skope_root = SKOPE_ROOT,
)
Nt = trj_nom.shape[0]

"""
Plot waveforms
"""
trj = trj_nom
grad = grad_nom
slew = derive_gradient_waveforms(grad, 'grad', dt=1e-3)[-1]
stack = torch.concatenate([grad[tslc, 0], slew[tslc, 0],], dim=-1).cpu().numpy()
N = stack.shape[-1]
fig, ax = plt.subplots(1, 3, figsize=(N*6, 4.1), sharey=False, sharex=False, dpi=400, width_ratios=[1, 2.5, 2.5])
spi_color = "#cc3300"
spi_color_dark = "#990000"
ax[0].plot(trj[tslc, 0, 0].cpu().numpy(), trj[tslc, 0, 1].cpu().numpy(), color="k", linewidth=1.5)
ax[0].set_aspect("equal")
ax[0].set_xlabel(r"$k_x$ [cycles/image]", fontsize=14)
ax[0].set_ylabel(r"$k_y$ [cycles/image]", fontsize=14)
ax[1].plot(tt[tslc], grad[tslc, 0, 0].cpu().numpy() * 10, color=spi_color, linewidth=1.5, label=r"$G_x$")
ax[1].plot(tt[tslc], grad[tslc, 0, 1].cpu().numpy() * 10, color=spi_color_dark, linewidth=1.5, label=r"$G_y$")
ax[1].set_xlabel("Time [ms]", fontsize=14)
ax[1].set_ylabel("Gradient [mT/m]", fontsize=14, weight="bold")
ax[1].legend(fontsize=12, loc="upper left")
ax[1].grid(True)
ax[1].set_xlim(0, ttmax)
ax[2].plot(tt[tslc], slew[tslc, 0, 0].cpu().numpy() * 10, color=spi_color, linewidth=1.5, label=r"$S_x$")
ax[2].plot(tt[tslc], slew[tslc, 0, 1].cpu().numpy() * 10, color=spi_color_dark, linewidth=1.5, label=r"$S_y$")
ax[2].set_xlabel("Time [ms]", fontsize=14)
ax[2].set_ylabel("Slew Rate [T/m/s]", fontsize=14, weight="bold")
ax[2].legend(fontsize=12, loc="upper right")
ax[2].grid(True)
ax[2].set_xlim(0, ttmax)
fig.tight_layout()


"""
Plot coefficients
"""
coeffs = list(range(16))
spatial_scales, _ = find_worst_case_phase(coords.cpu(), mask=mask.cpu(), order=3, coeff_inds=coeffs)
coeffs_0 = [0]
coeffs_1 = [1, 2, 3]
coeffs_2 = [4, 5, 6, 7, 8]
coeffs_3 = [9, 10, 11, 12, 13, 14, 15]
coeffs_order = [coeffs_0, coeffs_1, coeffs_2, coeffs_3]
N = len(coeffs)
kspha_skope_slc = kspha_stitch[tslc, 0, coeffs].cpu().numpy()
kspha_skope_raw_slc = kspha_raw[tslc, 0, coeffs].cpu().numpy()
kspha_skope_rescaled_slc = kspha_rescale[tslc, 0, coeffs].cpu().numpy()
kspha_festive_slc = kspha_festive[tslc, 0, coeffs].cpu().numpy()

def pp_kspha(kspha):
    kspha = kspha - kspha[0:1]
    # kspha = kspha - np.mean(kspha, axis=0)
    for i in range(kspha.shape[1]):
        kspha[:, i] = kspha[:, i] * spatial_scales[i]
    return kspha

kspha_skope_slc = pp_kspha(kspha_skope_slc)
kspha_skope_raw_slc = pp_kspha(kspha_skope_raw_slc)
kspha_skope_rescaled_slc = pp_kspha(kspha_skope_rescaled_slc)
kspha_festive_slc = pp_kspha(kspha_festive_slc)

N = 4
fig, ax = plt.subplots(4, N, figsize=(N*6, 15), sharey=True, sharex=True, dpi=300)
colors = ["blue", "green", "red", "orange", "purple", "brown", "pink", "gray", "olive", "cyan"]
labels = [rf"${SH_COEFFICIENT_NAMES[c]}$" for c in coeffs]
labels[0] = r"DC"
for a in ax.ravel():
    a.set_yticks([-np.pi * 2, -np.pi, 0, np.pi, np.pi * 2])
    a.set_yticklabels([r"$-2\pi$", r"$-\pi$", r"$0$", r"$\pi$", r"$2\pi$"])
order_titles = ["0th Order", "1st Order", "2nd Order", "3rd Order"]
for i in range(N):
    ax[0, i].set_title(order_titles[i], fontsize=16)
    for j, jj in enumerate(coeffs_order[i]):
        label = rf"${SH_COEFFICIENT_NAMES[jj]}$"
        if jj == 0:
            label = r"DC"
        ax[0, i].plot(tt, kspha_skope_raw_slc[:, jj], color=colors[j], label=label, alpha=1 - len(coeffs_order[i]) * 0.05)
        ax[1, i].plot(tt, kspha_skope_slc[:, jj], color=colors[j], label=label, alpha=1 - len(coeffs_order[i]) * 0.05)
        ax[2, i].plot(tt, kspha_skope_rescaled_slc[:, jj], color=colors[j], label=label, alpha=1 - len(coeffs_order[i]) * 0.05)
        ax[3, i].plot(tt, kspha_festive_slc[:, jj], color=colors[j], label=label, alpha=1 - len(coeffs_order[i]) * 0.05)
    if i == 0:
        fs = 20
        ax[0, 0].set_ylabel("Skope Raw [rad]", fontsize=fs, weight="bold")
        ax[1, 0].set_ylabel("Skope Stitched [rad]", fontsize=fs, weight="bold")
        ax[2, 0].set_ylabel("Skope Rescaled [rad]", fontsize=fs, weight="bold")
        ax[3, 0].set_ylabel("FESTiVE [rad]", fontsize=fs, weight="bold")
    ax[3, i].set_xlabel("Time [ms]", fontsize=14)
for a in ax.ravel():
    handles, labels = a.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    a.legend(by_label.values(), by_label.keys(), loc="upper left", ncol=2, fontsize=10)
    a.set_ylim(-np.pi * 2 * 0.95, np.pi * 2 * 0.95)
    a.grid(True)
    a.set_xlim(-0.5, ttmax)
fig.tight_layout()

plt.show()