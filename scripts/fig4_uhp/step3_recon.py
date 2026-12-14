"""
This script generates the final recon figures used for the rosette and spiral imaging cases for Figure 4 of the festive paper.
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
from festive.utils import cleanup_device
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
    run_name: str = "rosette"

args = tyro.cli(Args)
device_idx = args.device_idx
reprocess = args.reprocess
verbose = args.verbose
run_name = args.run_name
run_name_recon = f"{run_name}-new-session" if run_name == "rosette" else run_name

data_dir = Path(__file__).parent.parent.parent / "data" / "fig4"
scan_folder = data_dir / run_name_recon
festive_folder = data_dir / run_name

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
    plot=False,
    save=True,
    verbose=verbose,
    return_coil_img_recons=False,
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
    reprocess=False, 
    cfg=src_rec_cfg,
)

festive_output = festive_recon_pipeline(
    data_folder=festive_folder,
    device_idx=device_idx,
    cfg=FestiveReconPipelineConfig(save_name_default="festive"),
    reprocess=False,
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

# View Recons
launch_comparative_viewer(
    recons_plot, "xyz", "xy", title=f"UHP FESTiVE {run_name_recon}",
    config_path = Path(__file__).resolve().parent / "pyeyes-configs" / f"{run_name}.yaml"
)
