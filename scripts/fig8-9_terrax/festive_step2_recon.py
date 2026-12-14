"""
Runs FESTiVE recon for the gradient waveforms created in `festive_step1_build_gradspec.py`.
Data was collected on TerraX 7T at Stanford University in 2026.

Reconstruction code provided as an example.

NOTE: See the outputs in the run's `festive` folder, which contains the saved measured coefficients and a .png of the coefficient evolutions.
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
from dataclasses import dataclass

from pyeyes import launch_comparative_viewer
from mr_util.utils import spatial_resize, normalize

from festive.utils import cleanup_device
from festive.dataloader import extract_festive_archive
from festive.dataloader.coordinates import orient_image_inplane
from festive.data_processing.coco import get_coco_phase_axial_splits
from festive.pipelines import (
    SourceReconPipelineConfig,
    source_recon_pipeline,
    TargetReconPipelineConfig,
    load_target_readout_data,
    target_recon_pipeline,
    FestiveReconPipelineConfig,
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
    festive_estimate_asym = False

args = tyro.cli(Args)
device_idx = args.device_idx
reprocess = args.reprocess
verbose = args.verbose
festive_estimate_asym = args.festive_estimate_asym

data_dir = Path(__file__).parent.parent.parent / "data" / "fig8-9"
gradspec_folder = data_dir / "gradspecs"
raw_folder = data_dir / "scans"
fov_shifts = (0.0, 15.0)
recons_plot = {}
recons_out_size = (734, 734)
scan_name = "FestiveCal"
device = torch.device(device_idx) if torch.cuda.is_available() else torch.device("cpu")
"""
Step 1: Extract .dat raw data into PyTorch tensors.  
NOTE: The raw file is not actually included in this data.
This is just how we would extract the raw siemens .dat file, 
but it is not included in the upload since the raw file would be ~60GB.
"""
extract_raw_archive = False
if extract_raw_archive:
    scan_folder = extract_festive_archive(
        raw_folder / f"{scan_name}.dat",
        gradspec_folder / f"GRADSPEC06.dat", 
        reprocess = False, 
        out_folder = raw_folder / scan_name,
        verbose = verbose,
        compress_coil_thresh=22,
    )
scan_folder = raw_folder / scan_name

# get data header
header = load_header(Path(scan_folder) / "header.yaml")
assert isinstance(header, PSDHeaderFestive), f"Header is not a PSDHeaderFestive: {type(header)}"

"""
Step 2: Recon the source images 
NOTE: Since they are saved in this dataset, this will just return the reconned images,
unless `reprocess` is set to True.
"""
src_rec_cfg = SourceReconPipelineConfig(
    plot=False,
    save=True,
    verbose=verbose,
    return_coil_img_recons=True,
    fov_shifts=fov_shifts,
    mps_crop_thresh = 0.9,
    mps_fit_at_tar_size = True,
    correct_coco = True,
    correct_coco_asym_dev = True,
    mps_fit_3d=False,
    b0_args = dict(
        use_b0_mag_msk=True,
        b0_mag_msk_thresh=0.05,
        b0_mag_msk_inpaint=True,
        Nte_b0=15, # limit echoes for fitting b0 to later fit out source long-term eddy
        b0_median_filter_size=(3,3,1),
        b0_gaussian_sigma=0.2,
        fmax = 400.0, # Hz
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
save_name = "festive"
festive_cfg = FestiveReconPipelineConfig(
    save_name_default=save_name, 
    save=True,
    save_src_data=False,
    plot=True,
    recon=False,
    show_plots=False,
    save_phase_gif=False,
    fit_mlp_per_pe = False,

    # Estimation parameters
    K_src = 3,
    num_epochs = 100,
    Ncoil_est = 12,
    N_est_x = 100,
    N_est_y = 100,
    sh_fit_order=3,

    # K-space pre-processing parameters
    fov_shifts = fov_shifts, # Shift FOV to put image in center of field of view (NOTE: must match source shifts)
    rf_spike_correction=True, # Correct for RF spiking in raw k-space data.
    compress_coils = False, # coils already compressed
    norm_by_init_recon=True, # Normalize source/target k-space by complex scalar on reconstructed images
    apply_npad_ofs=True,

    # Concomitant parameters
    correct_coco = True, # correct symmetric concominant terms outside of FESTiVE fitting
    correct_coco_blips = True,
    correct_coco_asym_dev = not festive_estimate_asym, # Let FESTiVE fit the asymmetric concominant deviation term, though we know this for this system.

    # Roughly estimate out the zero-order phase difference between target and source coils
    # before Festive, just so the estimation kernels are not responsible for bulk b0 phase accumulation
    # if any exists.
    rough_zero_order_correct = festive_estimate_asym,
    zero_order_sigma=2000,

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
if not festive_estimate_asym:
    festive_save_path = Path(scan_folder) / save_name / f"coeffs.pt"
    festive_coeffs_raw = torch.load(festive_save_path, weights_only=True, map_location="cpu")
    if not ("adjusted_flag" in festive_coeffs_raw and festive_coeffs_raw["adjusted_flag"] is not None):
        # put asymmetric coco back into the festive coefficients
        print(f'Adding pre-compensated coco deviation terms back into festive coefficients...')
        grad_nom = torch.load(Path(scan_folder) / "target" / "trj.pt", weights_only=True, map_location="cpu")["grad"]
        coco_0th, coco_zth = get_coco_phase_axial_splits(grad_nom / 100, header)
        festive_output.coeffs[..., 0] += coco_0th.to(festive_output.coeffs.device)
        festive_output.coeffs[..., 3] += coco_zth.to(festive_output.coeffs.device)
        torch.save(
            dict(
                coeffs=festive_output.coeffs.cpu(),
                times=festive_output.times.cpu(),
                adjusted_flag=torch.tensor(1).bool(),
            ),
            festive_save_path
        )



"""
Step 4: Reconstruct the target images with/without FESTiVE to see improvement.
"""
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
        rs_max_phis_N = 250,
        L = 13,
        hofft_apods_init="120_alphas_10",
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
recons_plot["Source First Echo"] = normalize(recons_plot["Source First Echo"], recons_plot["Target (Festive)"])

# View Recons
launch_comparative_viewer(
    recons_plot, "xyz", "xy", 
    title="TerraX 300um FESTiVE Recons",
    detached = True
)