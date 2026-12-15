"""
Plot Figure 5 waveforms and coefficients, comparing festive real/sim to skope.
"""

import matplotlib
matplotlib.use("webagg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt
import yaml

from common import DATA_ROOT, load_coefficients, load_tensor, output_path
from festive.fit.sh import SH_COEFFICIENT_NAMES

# Step 1: Load the saved FESTiVE and Skope coefficients on the same time grid.
run_name = "short"
scan = DATA_ROOT / run_name
real_folder = "festive"
sim_folder = "festive-sim"
festive = load_coefficients(scan, real_folder)
times = festive["times"][:, 0].numpy()
time_ms = (times - times[0]) * 1e3
dt = yaml.safe_load((scan / "header.yaml").read_text())["dt"]
numerator, denominator = butter(4, 10000 / (1 / (2 * dt)), "low")
scales = load_tensor(DATA_ROOT / "reference/plot_scales.pt")["scales"].numpy()
coefficients = {
    "Skope": load_tensor(DATA_ROOT / "skope/ro21.pt"),
    "FESTiVE (Real)": festive["coeffs"],
    "FESTiVE (Sim)": load_coefficients(scan, sim_folder)["coeffs"],
}

# Filter to 10khz for plot vis
traces = {}
for label, coeffs in coefficients.items():
    values = filtfilt(numerator, denominator, coeffs[:, 0].numpy(), axis=0)
    traces[label] = (values - values.mean(axis=0)) * scales

# Step 2: Plot coefficients by spherical-harmonic order, as in UHP and TerraX.
groups = ([0], [1, 2, 3], [4, 5, 6, 7, 8], list(range(9, 16)))
colors = ["blue", "green", "red", "orange", "purple", "brown", "pink"]
fig, axes = plt.subplots(
    len(traces), 4, figsize=(24, 4 * len(traces)), sharex=True, sharey=True
)
for row_index, (label, values) in enumerate(traces.items()):
    for order, indices in enumerate(groups):
        axis = axes[row_index, order]
        for color, coefficient_index in zip(colors, indices):
            name = (
                "DC"
                if coefficient_index == 0
                else f"${SH_COEFFICIENT_NAMES[coefficient_index]}$"
            )
            axis.plot(
                time_ms,
                values[:, coefficient_index],
                color=color,
                label=name,
                alpha=1 - len(indices) * 0.05,
            )
        if row_index == 0:
            axis.set_title(
                ["0th Order", "1st Order", "2nd Order", "3rd Order"][order]
            )
        if order == 0:
            axis.set_ylabel(f"{label} [rad]")
        axis.set_xlabel("Time [ms]")
        axis.set_yticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
        axis.set_ylim(-1.25 * np.pi, 1.25 * np.pi)
        axis.set_xlim(-0.5, time_ms[-1] + 0.5)
        axis.grid(True)
        axis.legend(loc="upper left", ncol=2, fontsize=10)
fig.tight_layout()
fig.savefig(output_path(scan / "figs/coefficients_comparison.png"), dpi=200)

# Step 3: Plot the nominal trajectory, gradient, and slew waveforms.
trajectory = load_tensor(scan / "target/trj.pt")["trj"][:, 0].numpy()
waveforms = load_tensor(DATA_ROOT / "reference/waveforms.pt")
fig_wave, axes_wave = plt.subplots(
    1, 3, figsize=(18, 4.1), width_ratios=[1, 2.5, 2.5]
)
axes_wave[0].plot(trajectory[:, 0], trajectory[:, 1], color="black", linewidth=1.5)
axes_wave[0].set_aspect("equal")
axes_wave[0].set_xlabel(r"$k_x$ [cycles/image]")
axes_wave[0].set_ylabel(r"$k_y$ [cycles/image]")
for axis, key, symbol, ylabel in zip(
    axes_wave[1:],
    ("grad", "slew"),
    ("G", "S"),
    ("Gradient [mT/m]", "Slew Rate [T/m/s]"),
):
    for component, color, direction in zip(
        range(2), ("#cc3300", "#990000"), ("x", "y")
    ):
        axis.plot(
            time_ms,
            waveforms[key][:, 0, component].numpy() * 10,
            color=color,
            linewidth=1.5,
            label=f"${symbol}_{direction}$",
        )
    axis.set(xlabel="Time [ms]", ylabel=ylabel, xlim=(0, time_ms[-1] + 0.5))
    axis.grid(True)
    axis.legend()
fig_wave.tight_layout()
fig_wave.savefig(output_path(scan / f"figs/waveforms.png"), dpi=200)

plt.show()
