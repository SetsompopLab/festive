"""
Runs the full FESTIVE pipeline for the UHP datasets collected.

This includes: (1) source image reconstruction, (2) FESTiVE data preparation and coefficient estimation, and (3) target reconstruction with/without FESTiVE correction.

Data was collected on UHP 3T at Stanford University in Early 2026.
To pick between spiral and rosette, change "run_name".
"""

seed = 42
import numpy as np
import torch
import random
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
random.seed(seed)

from pathlib import Path
from copy import deepcopy
import tyro
import yaml
from dataclasses import dataclass

from pyeyes import launch_comparative_viewer
from mr_util.utils import spatial_resize, normalize

from festive.utils import cleanup_device
from festive.dataloader import extract_festive_archive
from festive.dataloader.coordinates import orient_image_inplane
from festive.pipelines import (
    SourceReconPipelineConfig,
    source_recon_pipeline,
    TargetReconPipelineConfig,
    load_target_readout_data,
    target_recon_pipeline,
    FestiveReconPipelineConfig,
    FestiveReconPipelineOutput,
    festive_recon_pipeline,
)
from festive.recon.higher_order import (
    EncodingType, 
    ReconType, 
    ImperfParams, 
    ReconParams,
)
from festive.dataloader.psdconfig import PSDHeaderFestive, load_header

@dataclass
class Args:
    device_idx: int = 0
    reprocess: bool = False
    verbose: bool = True
    run_name: str = "spiral"

args = tyro.cli(Args)
device_idx = args.device_idx
reprocess = args.reprocess
verbose = args.verbose
run_name = args.run_name

data_dir = Path(__file__).parent.parent.parent / "data" / "fig4"
scan_folder = data_dir / run_name

fov_shifts = (0.0, 0.0)
recons_plot = {}

device = torch.device(device_idx)

# get data header
header = load_header(Path(scan_folder) / "header.yaml")
assert isinstance(header, PSDHeaderFestive), f"Header is not a PSDHeaderFestive: {type(header)}"
src_meta = yaml.safe_load((scan_folder / "source" / "trj_metadata.yaml").read_text())
Nx_tar = int(src_meta["Nx_tar"])
Ny_tar = int(src_meta["Ny_tar"])
recons_out_size = (Nx_tar, Ny_tar)

"""
Step 2: Recon the source images 
NOTE: Since they are saved in this dataset, this will just return the reconned images,
unless `reprocess` is set to True.
"""
src_rec_cfg = SourceReconPipelineConfig(
    plot=True,
    save=True,
    verbose=verbose,
    return_coil_img_recons=True,
    fov_shifts=fov_shifts,
    mps_crop_thresh = 0.96,
    mps_fit_at_tar_size = True,
    correct_coco = True,
    mps_fit_3d=False,
    b0_args = dict(
        use_b0_mag_msk=True,
        b0_mag_msk_thresh=0.05,
        b0_mag_msk_inpaint=True,
        Nte_b0=30, # limit echoes for fitting b0 to later fit out source long-term eddy
        b0_median_filter_size=(3,3,1),
        b0_gaussian_sigma=0.2,
        fmax = 250.0, # Hz
    ),
)
src_recon_data = source_recon_pipeline(
    scan_folder, 
    device_idx=device_idx, 
    reprocess=reprocess, 
    cfg=src_rec_cfg,
)

recons_plot["Source First Echo"] =  orient_image_inplane(spatial_resize(
    src_recon_data.recons[0].abs().moveaxis(-1, 0), recons_out_size, method="poly", order=3
).moveaxis(0, -1).cpu(), header)

"""
Step 3: Run FESTiVE to get the gradient imperfection.
This will:
1. Create the source/target k-space data kernels
2. Train a MLP to fit the gradient imperfection
3. Reconstruct the imperfection phase from the trained MLP
4. Fit the imperfection phase to spherical harmonics for reconstruction

NOTE: already done for this dataset, so this will just return the pre-computed festive output,
unless `reprocess` is set to True.
"""
festive_cfg = FestiveReconPipelineConfig(
    save_name_default="festive", 
    save=True,
    save_src_data=False,
    plot=True,
    recon=False,
    show_plots=False,
    save_phase_gif=False,

    # Estimation parameters
    K_src=3,
    num_epochs = 100,
    Ncoil_est = 10,
    N_est_x = 100,
    N_est_y = 100,
    sh_fit_order=3,

    # K-space pre-processing parameters
    fov_shifts = fov_shifts, # Shift FOV to put image in center of field of view (NOTE: must match source shifts)
    rf_spike_correction=False, # Correct for RF spiking in raw k-space data.
    compress_coils = False, # coils already compressed
    norm_by_init_recon=True, # Normalize source/target k-space by complex scalar on reconstructed images
    apply_npad_ofs=False,

    # Concomitant parameters
    correct_coco = True, # correct symmetric concominant terms outside of FESTiVE fitting

    # Roughly estimate out the zero-order phase difference between target and source coils
    # before Festive, just so the estimation kernels are not responsible for bulk b0 phase accumulation
    rough_zero_order_correct=True,
    zero_order_sigma=250,

    # Post-procesing coefficient parameters (keeping post-processing steps minimal here for clairity of what festive fit looks like).
    estimation_rescaling_unwrap=True,
    remove_singularities=True,
    estimation_temporal_unwrap=False,
    weight_sh_fit_by_rec_mag=True,
    fmax = None,
    sh_temporal_smooth_poly_order = None,
    sh_temporal_smooth_window_size = None,
    L_sh=None,
    sh_lr_med_filt_size=None,
    L_sh_compress=None,
    sh_lr_compress_inds=None,
)
festive_output = festive_recon_pipeline(
    data_folder=scan_folder,
    device_idx=device_idx,
    cfg=festive_cfg,
    reprocess=reprocess,
)

"""
Step 4: Reconstruct the target images with/without FESTiVE to see improvement.
"""
tar_rec_cfg = TargetReconPipelineConfig(
    save = True,
    compress_coils = False,
    rf_spike_correction = False,
    fov_shifts = fov_shifts,
    imperf_params = ImperfParams(
        encoding_type = EncodingType.HOFFT,
        enable_b0 = True,
        enable_coco = True,
        enable_kspha = True,
        L = 15,
        hofft_apods_init="150_alphas_10",
    ),
    recon_params = ReconParams(
        recon_type = ReconType.CG,
    ),
)
readout_data = load_target_readout_data(scan_folder)

# Recon without festive
tar_rec_cfg.recon_name = "recon_uncorr"
recons_plot["Target (Uncorrected)"] =  target_recon_pipeline(
    scan_folder,
    device_idx=device_idx,
    reprocess=reprocess,
    cfg=deepcopy(tar_rec_cfg),
    readout_data = readout_data.clone(),
    mps = src_recon_data.mps_tar.clone(),
    b0 = src_recon_data.b0_tar.clone(),
    festive_output = None,
).recon.abs().cpu()

# Recon with festive
tar_rec_cfg.recon_name = "recon_festive"
recons_plot["Target (Festive)"] =  target_recon_pipeline(
    scan_folder,
    device_idx=device_idx,
    reprocess=reprocess,
    cfg=deepcopy(tar_rec_cfg),
    readout_data = readout_data.clone(),
    mps = src_recon_data.mps_tar.clone(),
    b0 = src_recon_data.b0_tar.clone(),
    festive_output = festive_output,
).recon.abs().cpu()
cleanup_device(device)

# Recon with Skope
skope_coeffs = torch.load(data_dir / "skope" / f"{run_name}.pt", weights_only=True)
Nshot = readout_data.trj.shape[1]
skope_coeffs = skope_coeffs[:, :Nshot, :].clone()
skope_output = FestiveReconPipelineOutput(
    coeffs = skope_coeffs,
    times = festive_output.times.clone(),
)
tar_rec_cfg.recon_name = "recon_skope"
recons_plot["Target (Skope)"] =  target_recon_pipeline(
    scan_folder,
    device_idx=device_idx,
    reprocess=reprocess,
    cfg=deepcopy(tar_rec_cfg),
    readout_data = readout_data.clone(),
    mps = src_recon_data.mps_tar.clone(),
    b0 = src_recon_data.b0_tar.clone(),
    festive_output = skope_output,
).recon.abs().cpu()
cleanup_device(device)

recons_plot["Source First Echo"] = normalize(recons_plot["Source First Echo"], recons_plot["Target (Festive)"])

# View Recons
launch_comparative_viewer(recons_plot, "xyz", "xy", title=f"UHP FESTiVE {run_name}")