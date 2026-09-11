"""
Generate the Figure 5 phantom reconstruction comparisons for real, sim, and skope data cases.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Literal
import torch
import tyro

from common import (
    DATA_ROOT,
    load_coefficients,
    load_tensor,
    normalize_magnitude,
    output_path,
    seed_everything,
)
from festive.pipelines import (
    FestiveReconPipelineOutput,
    TargetReconPipelineConfig,
    load_target_readout_data,
    target_recon_pipeline,
)
from festive.recon.higher_order import (
    EncodingType,
    ImperfParams,
    ReconParams,
    ReconType,
)
from festive.utils import cleanup_device

from pyeyes import launch_comparative_viewer

@dataclass
class Args:
    run_name: Literal["short", "long"] = "short"
    readout: Literal["reference", "calibration"] = "reference" # calib = 1 average, reference = 4 averages
    device_idx: int = 0
    reprocess: bool = False
    slice_index: int = 1

def main(args: Args):
    seed_everything()

    scan = DATA_ROOT / args.run_name
    readout = load_target_readout_data(scan)
    if args.readout == "reference":
        readout.ksp = load_tensor(DATA_ROOT / "reference/ksp_recon.pt")
        maps = load_tensor(DATA_ROOT / "reference/recon_maps.pt")
    else:
        maps = load_tensor(scan / "target/recon_maps.pt")
    skope = load_tensor(DATA_ROOT / "skope/ro21.pt")
    linear_skope = skope.clone()
    linear_skope[..., 4:] = 0

    # Run recons
    methods = {
        "Skope": ("skope", skope),
        "Grad Uncorrected": ("uncorrected", None),
        "Skope 0/1st Only": ("skope_linear", linear_skope),
        "FESTiVE (Real Data)": ("festive", load_coefficients(scan, "festive")["coeffs"]),
        "FESTiVE (Simulated)": ("festive_sim", load_coefficients(scan, "festive-sim")["coeffs"]),
    }
    cfg = TargetReconPipelineConfig(
        save=True,
        compress_coils=False,
        rf_spike_correction=False,
        fov_shifts=(0.0, 0.0),
        imperf_params=ImperfParams(
            encoding_type=EncodingType.HOFFT,
            enable_b0=True,
            enable_coco=True,
            enable_kspha=True,
            L=14,
            kernel_size=3,
            os_factor=1.25,
            hofft_apods_init="80_alphas_8",
        ),
        recon_params=ReconParams(
            recon_type=ReconType.CG, max_iter=12, lamda=1e-3, max_eigen=None
        ),
    )
    recons = {}
    for label, (name, coefficients) in methods.items():
        cfg.recon_name = f"recon_{args.readout}_{name}"
        output_path(scan / f"target/recon/{cfg.recon_name}.pt")
        correction = (
            None
            if coefficients is None
            else FestiveReconPipelineOutput(coeffs=coefficients, times=readout.times)
        )
        result = target_recon_pipeline(
            scan,
            device_idx=args.device_idx,
            reprocess=args.reprocess,
            cfg=deepcopy(cfg),
            readout_data=readout.clone(),
            mps=maps["mps"].clone(),
            b0=maps["B0"].clone(),
            festive_output=correction,
        )
        recons[label] = result.recon.cpu()
        del result
        cleanup_device(torch.device(f"cuda:{args.device_idx}"))


    reference = recons["Skope"].abs()
    normalized = {
        label: normalize_magnitude(value, reference) for label, value in recons.items()
    }

    # column_count = len(normalized)
    # fig, axes = plt.subplots(
    #     2,
    #     column_count,
    #     figsize=(3.5 * column_count, 7),
    #     gridspec_kw={"height_ratios": [4, 1]},
    #     facecolor="black",
    # )
    # if not 0 <= args.slice_index < reference.shape[-1]:
    #     raise ValueError(f"slice-index must be in [0, {reference.shape[-1]-1}]")
    # crop = (slice(44, 223), slice(3, 252), args.slice_index)
    # ref_slice = reference[crop]
    # vmax = float(torch.quantile(ref_slice, 0.99))
    # metrics = {}
    # for column, (label, magnitude) in enumerate(normalized.items()):
    #     image = magnitude[crop]
    #     error = (image - ref_slice).abs()
    #     metrics[label] = dict(
    #         cropped_slice_nrmse=float(error.norm() / ref_slice.norm()),
    #         volume_nrmse=float((magnitude - reference).norm() / reference.norm()),
    #     )
    #     axis = axes[0, column]
    #     axis.imshow(
    #         image.T.numpy(),
    #         cmap="gray",
    #         origin="lower",
    #         vmin=0,
    #         vmax=vmax,
    #         extent=(44, 223, 3, 252),
    #     )
    #     if column:
    #         midpoint = image.shape[0] // 2
    #         axis.imshow(
    #             error[:midpoint].T.numpy(),
    #             cmap="inferno",
    #             origin="lower",
    #             vmin=0,
    #             vmax=vmax / 2,
    #             extent=(44, 44 + midpoint, 3, 252),
    #         )
    #         axis.axvline(44 + midpoint, color="red", linestyle="--", linewidth=1)
    #         axis.text(
    #             0.02,
    #             0.98,
    #             f"NRMSE: {metrics[label]['cropped_slice_nrmse']:.3f}",
    #             color="white",
    #             transform=axis.transAxes,
    #             va="top",
    #         )
    #     axis.add_patch(
    #         Rectangle((80, 12), 106, 39, fill=False, edgecolor="red", linewidth=1)
    #     )
    #     axis.set_xlim(44, 223)
    #     axis.set_ylim(3, 252)
    #     axis.set_title(label, color="white", fontsize=12)
    #     axis.set_axis_off()
    #     axes[1, column].imshow(
    #         magnitude[80:186, 12:51, args.slice_index].T.numpy(),
    #         cmap="gray",
    #         origin="lower",
    #         vmin=0,
    #         vmax=vmax / 4,
    #     )
    #     axes[1, column].set_xticks([])
    #     axes[1, column].set_yticks([])
    #     for spine in axes[1, column].spines.values():
    #         spine.set_color("red")
    # fig.tight_layout(rect=(0, 0, 0.94, 1))
    # for position, maximum, cmap, label in (
    #     ([0.95, 0.64, 0.008, 0.23], 1.0, "gray", "Mag. (1X)"),
    #     ([0.95, 0.35, 0.008, 0.23], 0.5, "inferno", "Diff. vs. Skope (2X)"),
    #     ([0.95, 0.07, 0.008, 0.18], 0.25, "gray", "Mag. (4X)"),
    # ):
    #     color_axis = fig.add_axes(position)
    #     colorbar = fig.colorbar(
    #         ScalarMappable(norm=Normalize(0, maximum), cmap=cmap), cax=color_axis
    #     )
    #     colorbar.set_ticks([0, maximum], labels=["0", f"{maximum:.0%}"])
    #     colorbar.set_label(label, color="white", fontsize=9)
    #     color_axis.tick_params(colors="white", labelsize=8)
    # # Step 4: Save the figure and newly measured NRMSE, not manuscript annotations.
    # suffix = "comparison" if args.compare_new else "archived"
    # if args.compare_sim:
    #     suffix = "all_comparison" if args.compare_new else "sim_comparison"
    # for extension in ("png", "pdf"):
    #     fig.savefig(
    #         output_path(scan / f"figs/recon_{args.readout}_{suffix}.{extension}"),
    #         dpi=200,
    #         facecolor="black",
    #     )
    # if args.compare_new:
    #     metrics["new_vs_archived"] = dict(
    #         volume_nrmse=float(
    #             (normalized["Festive (New)"] - normalized["Festive (Real Data)"]).norm()
    #             / normalized["Festive (Real Data)"].norm()
    #         )
    #     )
    # if args.compare_sim and "Festive (Simulated)" in normalized:
    #     metrics["sim_new_vs_archived"] = dict(
    #         volume_nrmse=float(
    #             (
    #                 normalized["Festive (Simulated New)"]
    #                 - normalized["Festive (Simulated)"]
    #             ).norm()
    #             / normalized["Festive (Simulated)"].norm()
    #         )
    #     )
    # output_path(scan / f"figs/recon_{args.readout}_{suffix}.json").write_text(
    #     json.dumps(metrics, indent=2) + "\n"
    # )
    # print(json.dumps(metrics, indent=2))
    # plt.close(fig)

    launch_comparative_viewer(
        normalized, "xyz", "xy", title=f"MAGNUS {args.run_name}",
        config_path = DATA_ROOT / "reference/pyeyes-config.yaml",
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
