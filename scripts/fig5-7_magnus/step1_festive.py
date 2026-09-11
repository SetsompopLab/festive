"""
Run FESTIVE for magnus data.

Runs on 2 cases: 
- "short": short festive acquisition from figure 5
- "long": long festive acquistion for ablation in figure 6

Also with option to simulate festive using the skope measurement as the ground truth.
"""

from dataclasses import dataclass
from typing import Literal

import tyro
import torch

from common import DATA_ROOT, output_path, seed_everything
from festive.pipelines import (
    FestiveReconPipelineConfig,
    SourceReconPipelineConfig,
    festive_recon_pipeline,
    source_recon_pipeline,
)
from festive.utils import cleanup_device

@dataclass
class Args:
    run_name: Literal["short", "long"] = "short"
    device_idx: int = 0
    reprocess: bool = False
    reprocess_source: bool = False
    simulate: bool = False # for running festive sims
    regenerate_data: bool = False
    save_src_data: bool = False

seed_everything()
args = tyro.cli(Args)
run_name = args.run_name
device_idx = args.device_idx
reprocess = args.reprocess
reprocess_source = args.reprocess_source
simulate = args.simulate
regenerate_data = args.regenerate_data
save_src_data = args.save_src_data
scan = DATA_ROOT / run_name

skope = None
times = None
if simulate:
    # Step 1: Load Skope on the exact target sampling grid, without plotting filters.
    skope = torch.load(DATA_ROOT / "skope/ro21.pt", map_location="cpu", weights_only=True)
    times = torch.load(scan / "target/times.pt", map_location="cpu", weights_only=True)


# Step 1: Reconstruct / load the source images
source_cfg = SourceReconPipelineConfig(
    plot=False,
    save=True,
    verbose=True,
    return_coil_img_recons=True,
    dp_enable=run_name == "long",
    fov_shifts=(0.0, 0.0),
    correct_coco=True,
    avg_len=3,
    fid_cal_enable=False,
    mps_crop_thresh=0.965,
    mps_fit_at_tar_size=True,
    mps_fit_3d=False,
    eddy_odd_even_args=dict(fit_method="sh", sh_fit_order=3, mag_thresh=0.15),
    eddy_residual_args=dict(
        mag_thresh=0.4,
        time_filter_sigma=1.5,
        remove_mean=False,
        pre_filter_phase=True,
        fit_method="sh",
        sh_fit_order=3,
    ),
)
source = source_recon_pipeline(
    scan,
    device_idx=args.device_idx,
    reprocess=args.reprocess_source,
    cfg=source_cfg,
)
del source
cleanup_device(torch.device(f"cuda:{args.device_idx}"))

# Step 2: Estimate the field with the current FESTiVE pipeline.
num_steps = (5000 if run_name == "short" else 25000)
cfg = FestiveReconPipelineConfig(
    save_name_default="festive",
    save=True,
    save_src_data=False,
    plot=False,
    recon=False,
    show_plots=False,
    save_phase_gif=False,
    # Estimation parameters
    K_src=3 if run_name == "short" else 5,
    num_steps=num_steps,
    Ncoil_est=12,
    Ncoil_recon=20,
    N_est_x=100,
    N_est_y=100,
    sh_fit_order=3,
    # K-space pre-processing parameters
    fov_shifts=(0.0, 0.0),
    rf_spike_correction=False,
    compress_coils=False,
    norm_by_init_recon=True,
    apply_npad_ofs=False,
    # Concomitant correction is applied outside the FESTiVE fit.
    correct_coco=True,
    correct_coco_blips=False,
    # Remove bulk zero-order phase before learning the smaller residual field.
    rough_zero_order_correct=True,
    zero_order_sigma=150,
    # Post-processing: retain the archived short/long smoothing choices.
    estimation_rescaling_unwrap=True,
    remove_singularities=True,
    estimation_temporal_unwrap=False,
    weight_sh_fit_by_rec_mag=True,
    L_sh=None if run_name == "short" else 25,
    sh_lr_med_filt_size=None if run_name == "short" else 50,
    fmax=None,
    sh_temporal_smooth_poly_order=None,
    sh_temporal_smooth_window_size=None,
    L_sh_compress=None,
    sh_lr_compress_inds=None,
)   
if simulate:
    cfg.simulate = True
    cfg.save_src_data = save_src_data
    cfg.src_data_pth = output_path(scan / f"simulation/ksp_src_{cfg.K_src}x{cfg.K_src}.pt")
    cfg.regen_src = args.regenerate_data

festive_output = festive_recon_pipeline(
    scan,
    device_idx=args.device_idx,
    reprocess=args.reprocess or args.reprocess_source,
    cfg=cfg,
    skopeCoeffs=skope if simulate else None,
)
print("Done.")
