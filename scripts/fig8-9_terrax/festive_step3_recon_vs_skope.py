"""
After FESTiVE Coefficients have been estimated via step 2, now we run the recons in comparison to Skope.

There are 3 datasets for this: 
  (1) The phantom festive calibration scan itself, showing if festive "overfits" to the source data.
  (2) A separate phantom scan at a different date and different slice positions with the same gradient waveform. This is the phantom example in the FESTIVE MRM Paper.
  (3) A separate gradient echo in vivo scan at a different date and different slice positions with the same gradient waveform. This is the in-vivo example in the FESTIVE MRM Paper.
Select between datasets using the `scan_name` argument.
"""

import numpy as np
import torch
import random
def set_seed(seed = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
set_seed()

from pathlib import Path
from copy import deepcopy
import tyro
from dataclasses import dataclass
from typing import Literal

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

from skope.skope_helpers import load_skope_0p3mm, SKOPE_TRUNC_POINT


@dataclass
class Args:
    device_idx: int = 0
    reprocess: bool = False
    verbose: bool = True
    skope_vars: bool = True
    scan_name: Literal["Invivo", "Phantom", "CalibOverfit"] = "Invivo"

args = tyro.cli(Args)
device_idx = args.device_idx
reprocess = args.reprocess
verbose = args.verbose
skope_vars = args.skope_vars

data_dir = Path(__file__).parent.parent.parent / "data" / "fig8-9"
gradspec_folder = data_dir / "gradspecs"
raw_folder = data_dir / "scans" 
festive_folder = raw_folder / "FestiveCal"
recons_plot = {}
device = torch.device(device_idx) if torch.cuda.is_available() else torch.device("cpu")

if args.scan_name == "Phantom":
    scan_folder = raw_folder / "Phantom"
    fov_shifts = (0.0, 15.0)
    b0_ofs = 4.0 # estimated bias in source
elif args.scan_name == "CalibOverfit":
    scan_folder = festive_folder
    fov_shifts = (0.0, 15.0)
    b0_ofs = 0.0 # estimated bias in source
elif args.scan_name == "Invivo":
    scan_folder = raw_folder / "Invivo"
    fov_shifts = (0.0, 15.0)
    b0_ofs = 8.0 # estimated bias in source
else:
    raise ValueError(f"Invalid scan name: {args.scan_name}")


# get data header
header = load_header(Path(scan_folder) / "header.yaml")
assert isinstance(header, PSDHeaderFestive), f"Header is not a PSDHeaderFestive: {type(header)}"

# Get b0 field map / sensitivity maps for specific scan
src_recon_data = source_recon_pipeline(
    scan_folder, 
    device_idx=device_idx, 
    reprocess=False, 
    cfg=SourceReconPipelineConfig(return_coil_img_recons=False),
)
b0 = src_recon_data.b0_tar.clone()
mps = src_recon_data.mps_tar.clone()

# Get pre-computed festive coefficients from the calibration scan
festive_output = festive_recon_pipeline(
    data_folder=festive_folder,
    device_idx=device_idx,
    cfg=FestiveReconPipelineConfig(save_name_default="festive"),
    reprocess=False,
)
kspha_festive = festive_output.coeffs.cpu()
kspha_times = festive_output.times.cpu()

# Setup reconstruction
tar_rec_cfg = TargetReconPipelineConfig(
    save = True,
    compress_coils = False,
    rf_spike_correction = True,
    fov_shifts = fov_shifts,
    imperf_params = ImperfParams(
        encoding_type = EncodingType.HOFFT,
        enable_b0 = True,
        enable_coco = True,
        enable_kspha = True,
        correct_coco_asym_dev = False,
        L = 16,
        hofft_apods_init="200_alphas_10",
        rs_max_phis_N = 300,
    ),
    recon_params = ReconParams(
        recon_type = ReconType.CG,
        max_eigen = 1.0,
        max_iter = 12,
    ),
)
readout_data = load_target_readout_data(scan_folder)

def run_recon(recon_dict, recon_name, recon_key, kspha=None, reprocess=reprocess, b0_ofs=b0_ofs):
    set_seed()
    tar_rec_cfg.recon_name = recon_name
    festive_output = None
    if kspha is not None:
        festive_output = FestiveReconPipelineOutput(
            coeffs = kspha.float().clone(),
            times = kspha_times.float().clone(),
        )
    recon_dict[recon_key] = target_recon_pipeline(
        scan_folder,
        device_idx=device_idx,
        reprocess=reprocess,
        cfg=deepcopy(tar_rec_cfg),
        readout_data = readout_data.clone(),
        mps = mps.clone(),
        b0 = b0.clone() + (b0_ofs if b0_ofs is not None else 0.0),
        festive_output = festive_output,
    ).recon.abs().cpu()
    cleanup_device(device)
    return recon_dict

# Recon without festive
recons_plot = run_recon(
    recons_plot,
    "recon_uncorr",
    "Uncorrected",
    kspha=None,
)

if skope_vars:
    # Skope truncated measurement
    kspha_raw = load_skope_0p3mm(skope_type = "raw")
    kspha_raw[SKOPE_TRUNC_POINT:] = 0
    recons_plot = run_recon(
        recons_plot,
        "recon_skope_truncated",
        "Skope Truncated",
        kspha=kspha_raw,
    )

    # Skope stitched measurement
    kspha_stitch = load_skope_0p3mm(skope_type = "stitch")
    recons_plot = run_recon(
        recons_plot,
        "recon_skope_stitched",
        "Skope Stitched",
        kspha=kspha_stitch,
    )

    # Skope rescaled measurement
    kspha_rescale = load_skope_0p3mm(skope_type = "rescale_after_truncated")
    recons_plot = run_recon(
        recons_plot,
        "recon_skope_rescaled_after_truncated",
        "Skope Rescaled",
        kspha=kspha_rescale.clone(),
    )

# Recon with festive
recons_plot = run_recon(
    recons_plot,
    "recon_festive",
    "Festive",
    kspha=kspha_festive.clone(),
)

# View Recons
launch_comparative_viewer(
    recons_plot, "xyz", "xy", 
    title=f"{args.scan_name}: TerraX 300um Spiral",
    config_path = Path(__file__).resolve().parent / "pyeyes-configs" / f"skope-v-festive-{args.scan_name}.yaml",
)