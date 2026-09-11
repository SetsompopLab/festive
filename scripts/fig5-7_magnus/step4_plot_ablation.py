"""
Generate MRM paper Figure 6 from the pre-computed ablation data.
"""

from dataclasses import dataclass

import matplotlib
matplotlib.use("webagg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import torch
import tyro

from common import DATA_ROOT, load_tensor, offset_indices, output_path
from festive.fit.sh.sh import form_spherical_bases
from mr_util.utils import gen_grd, normalize, spatial_resize
from pyeyes.metrics import PSNR


@dataclass
class Args:
    include_five: bool = False
    error_scale: float = 8.0
    slice_index: int = 5


def phase_gram(reference):
    coords = gen_grd((80, 80), fovs=[0.22, 0.22])
    coords = coords[:, :, None].repeat_interleave(7, dim=2)
    coords = torch.cat((coords, torch.zeros_like(coords[..., :1])), dim=-1)
    coords[..., 2] = torch.arange(-15, 16, 5) / 1000
    mask = spatial_resize(
        (reference.abs() > 1e-4).float().moveaxis(-1, 0), (80, 80)
    ).moveaxis(0, -1)
    bases = form_spherical_bases(
        coords[..., 0], coords[..., 1], coords[..., 2], order=3
    )
    # A spatial Gram matrix gives the same phase norm without large phase volumes.
    weighted = (bases * mask[..., None]).reshape(-1, 16).double()
    return weighted.T @ weighted


def phase_energy(coefficients, gram):
    return ((coefficients @ gram) * coefficients).sum().clamp_min(0)


def main(args):
    if args.error_scale <= 0 or not 0 <= args.slice_index < 7:
        raise ValueError(
            "error-scale must be positive and slice-index must be in [0, 6]"
        )
    folder = DATA_ROOT / "ablation" / "recons"
    # Step 1: Load sweep data
    reference_data = load_tensor(folder / "filt-K5-Nrep81-Navg1_5xtrain.pt")
    reference = reference_data["recon"].abs()
    uncorrected = load_tensor(folder / "skope.pt")["uncorr"].abs()
    normalized_uncorrected = normalize(uncorrected, reference)
    counts = (5, 9, 13, 25, 41, 81) if args.include_five else (9, 13, 25, 41, 81)
    kernels = (1, 3, 5)
    gram = phase_gram(reference)
    ref_coefficients = reference_data["coeffs"][::10].reshape(-1, 16).double()
    ref_coefficients -= ref_coefficients[:1].clone()
    ref_energy = phase_energy(ref_coefficients, gram)
    # Step 2: Compute global image metrics and time-centered phase errors.
    records = []
    errors = {}
    for kernel in kernels:
        for count in counts:
            name = f"filt-K{kernel}-Nrep{count}-Navg1_sp_5xtrain.pt"
            data = load_tensor(folder / name)
            magnitude = data["recon"].abs()
            normalized = normalize(magnitude, reference)
            coefficients = data["coeffs"][::10].reshape(-1, 16).double()
            coefficients -= coefficients[:1].clone()
            phase_difference = coefficients - ref_coefficients
            records.append(
                dict(
                    kernel=kernel,
                    offsets=count,
                    file=name,
                    nrmse=float((normalized - reference).norm() / reference.norm()),
                    psnr=float(PSNR(normalized.numpy(), reference.numpy())),
                    phase_nrmse=float(
                        (phase_energy(phase_difference, gram) / ref_energy).sqrt()
                    ),
                )
            )
            errors[kernel, count] = (magnitude - reference).abs()
    maximum = float(reference.max())
    crop = (slice(50, 211), slice(25, 240), args.slice_index)
    offsets = load_tensor(DATA_ROOT / "ablation" / "ref" / "ofs_9x9.pt")
    timing = {
        9: 30,
        13: 32,
        25: 36,
        41: 41,
        81: 54,
    }  # Manuscript acquisition times [sec].
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(3.0 + 2.25 * len(counts), 10.4))
    grid = fig.add_gridspec(
        4,
        len(counts) + 1,
        width_ratios=[1.25] + [1] * len(counts),
        height_ratios=[1.05, 1.3, 1.3, 1.3],
        hspace=0.16,
        wspace=0.12,
    )
    label_axis = fig.add_subplot(grid[0, 0])
    label_axis.text(
        0.5,
        0.56,
        "FESTiVE: Ref Calib.\nFull DP / 81 offsets\n5×5 kernel / 82 sec.",
        ha="center",
        va="center",
        transform=label_axis.transAxes,
        fontsize=12,
    )
    label_axis.set_axis_off()
    uncorr_nrmse = float((normalized_uncorrected - reference).norm() / reference.norm())
    panels = (
        (reference, "Reference Recon", "gray", maximum),
        (uncorrected, f"Grad. Uncorrected\nNRMSE: {uncorr_nrmse:.3f}", "gray", maximum),
        (
            (normalized_uncorrected - reference).abs(),
            "Uncorrected Error",
            "inferno",
            maximum / args.error_scale,
        ),
    )
    for row, (volume, title, cmap, limit) in enumerate(panels, start=1):
        axis = fig.add_subplot(grid[row, 0])
        axis.imshow(np.rot90(volume[crop].numpy()), vmin=0, vmax=limit, cmap=cmap)
        axis.set_title(title, fontsize=11)
        axis.set_axis_off()
    for column, count in enumerate(counts, start=1):
        axis = fig.add_subplot(grid[0, column])
        axis.scatter(offsets[:, 0], offsets[:, 1], c="#888888", s=14)
        selected = offsets[offset_indices(count)]
        axis.scatter(selected[:, 0], selected[:, 1], c="#FF00FF", s=27)
        axis.set_aspect("equal")
        timing_text = f" / {timing[count]} sec." if count in timing else ""
        axis.set_title(f"$N_{{ofs}}$ = {count}{timing_text}", fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        for row, kernel in enumerate(kernels, start=1):
            axis = fig.add_subplot(grid[row, column])
            axis.imshow(
                np.rot90(errors[kernel, count][crop].numpy()),
                vmin=0,
                vmax=maximum / args.error_scale,
                cmap="inferno",
            )
            record = next(
                record
                for record in records
                if record["kernel"] == kernel and record["offsets"] == count
            )
            axis.text(
                0.02,
                0.98,
                f"NRMSE: {record['nrmse']:.3f}",
                ha="left",
                va="top",
                transform=axis.transAxes,
                fontsize=9,
            )
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 1:
                axis.set_ylabel(f"{kernel}×{kernel}", fontsize=12)
            for spine in axis.spines.values():
                spine.set_visible(False)
    fig.suptitle(
        f"Error per Derated SP Case vs. Full DP Ref ({args.error_scale:g}× scale)",
        fontsize=16,
        y=0.98,
    )
    fig.subplots_adjust(left=0.015, right=0.93, top=0.92, bottom=0.025)
    color_axis = fig.add_axes([0.95, 0.12, 0.012, 0.62])
    colorbar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1 / args.error_scale), cmap="inferno"),
        cax=color_axis,
    )
    colorbar.set_ticks(
        [0, 1 / args.error_scale], labels=["0%", f"{100/args.error_scale:g}%"]
    )
    out = DATA_ROOT / "ablation" / "figs"
    suffix = "_with5" if args.include_five else ""
    fig.savefig(
        output_path(out / f"ablation{suffix}.png"),
        dpi=220,
        facecolor="black",
    )
    plt.show()


if __name__ == "__main__":
    main(tyro.cli(Args))
