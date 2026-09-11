"""
Festive recon pipeline.
"""

from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from typing import Optional, Union, Tuple, Sequence, Dict, Any, Literal
from copy import deepcopy

import numpy as np
import torch
import yaml
from einops import rearrange, einsum
from jaxtyping import Float
from loguru import logger
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

from mr_util.utils import gen_grd, spatial_resize
from mr_util.unwrap import torch_unwrap_1d

from .. import PYEYES_DIR
from ..recon.coils import compress_coils
from ..recon.linops import batching_params
from ..data_processing.epti import get_coil_sensitivites
from ..data_processing.coco import get_coco_phase_axial, form_coco_spatials, form_coco_temporals
from ..data_processing.waveforms import derive_gradient_waveforms
from ..dataloader.coordinates import get_imaging_coordinates, orient_image_inplane, orient_image_shifts
from ..dataloader.psdconfig import PSDHeaderFestive, ScanPlane, load_header, MriVendor
from ..est import ComplexLatentFestiveMLP, FestiveModelConfig
from ..est.src import create_festive_kernel, epti_interp_to_src_trj_interp_img_space
from ..fit import DiscreteSphericalHarmonicTransform
from ..yaml import yaml_deserialize_object, yaml_serialize_object
from ..plot.phase import plot_contour_phasemaps
from ..recon.higher_order import ImperfParams, ReconParams, EncodingType, ReconType, imperf_recon_wrapper, imperf_linop
from ..utils import batch_iterator, cleanup_device
from .src_recon import SourceReconPipelineConfig, source_recon_pipeline
from .festive import FestivePipeline, FestivePipelineConfig
from .rfspike import get_rf_spike_mask

@dataclass
class FestiveReconPipelineConfig:
    # TODO: simplify params as much as possible
    debug_mode: bool = False # plot a bunch of stuff
    simulate: bool = False # simulate with Skope, if supplied
    src_data_pth: Optional[Union[str, Path]] = None # if None, generate src data
    save_src_data: bool = True # save src data to file
    save_name_default: str = "festive"

    correct_coco: bool = True
    correct_coco_blips: bool = True # correct coco coming from individual gradient blips to get to each target repetition
    correct_coco_asym_dev: bool = True # True = use heursitic to pre-correct coco from asym coils if z0[x/y]_dev is specified for system; False = don't pre-correct

    save: bool = True
    plot: bool = True
    recon: bool = True
    show_plots: bool = True
    save_phase_gif: bool = False  # Takes a long time but good for figures
    phase_gif_time_stride: int = 4

    K_src: int = 3
    K_src_y: Optional[int] = None  # for asymmetric x/y. otherwise defualts to K_src
    regen_src: bool = False

    # source interpolation
    Ninterp_echoes: int = 11
    apply_npad_ofs: bool = True

    compress_coils: bool = True
    Ncoil_est: int = 12
    
    N_est_x: int = 100  # Image-space dimension for phase estimation
    N_est_y: Optional[int] = None  # Image-space dimension for phase estimation. By default is N_est_x
    center_rep_only: bool = False  # just recon center rep

    # for rough debugging recon
    L_hofft_recon: int = 10  # only for init recon
    Ncoil_recon: Optional[int] = None  # If None, use Ncoil_est

    # Shifts in image space
    fov_shifts: Optional[Tuple[int, int]] = None # (x, y) shifts in pixels

    # Estimation stuff
    estimation_rescaling_unwrap: bool = False
    estimation_temporal_unwrap: bool = False
    remove_singularities: bool = False
    weight_sh_fit_by_rec_mag: bool = True
    num_epochs: int = 100
    num_steps: Optional[int] = None # overrides num_epochs by doing total steps instead
    loss_weighting: Literal["none", "time_count", "high_k"] = "none"
    kernel_initialization: Literal["none", "clustered"] = "none"
    early_temporal_subsample: bool = True
    sh_fit_order: int = 3  # try 4?
    feature_names: Optional[Sequence[str]] = None  # if None, use all features
    net_params: Optional[dict] = None
    norm_by_init_recon: bool = False # normalize tar to src by init recon bgnd phase and scale

    # Sequential correction
    rough_zero_order_correct: bool = True
    zero_order_sigma: float = 80  # smoothing factor

    # temporal smoothing. NOTE: removed from default now
    sh_temporal_smooth_poly_order: Optional[int] = None # order of polynomial smoothing for temporal functions
    sh_temporal_smooth_window_size: Optional[int] = None # window size for smoothing temporal functions
    fmax: Optional[float] = None # Hz
    
    # Low-rank coefficients
    L_sh: Optional[int] = 15
    L_sh_compress: Optional[int] = None # Compress higher order coeffs even more
    sh_lr_compress_inds: Optional[Sequence[int]] = None # Indices of coeffs to compress, if None compress all > L_sh_compress
    sh_lr_med_filt_size: Optional[int] = None # median filter after low-ranking

    # derating target acq
    rep_inds: Optional[Sequence[int]] = None # Indices of reps to use, if None use all
    coil_imgs_pth: Optional[Union[str, Path]] = None # path to override default coil images

    # Interleave options
    Npe_max: Optional[int] = None # for debugging, reduce the number of shots to do FESTiVE on 
    pe_slc: Optional[slice] = None
    fit_mlp_per_pe: bool = False # Will fit one MLP operation per interleave, and not use PE as a feature. TODO

    # RF spiking correction
    rf_spike_correction: bool = False
    rf_spike_filter_kwargs: Optional[Dict[str, Any]] = None

    # for gradient characterization where images are not meant to be formed from target
    data_not_reconnable: bool = False

    def to_yaml(self, file_path: Union[str, Path]) -> None:
        """Convenience method to save this config to a YAML file."""
        config_dict = asdict(self)
        config_dict = yaml_serialize_object(config_dict)
        with open(file_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, file_path: Union[str, Path]) -> "FestiveReconPipelineConfig":
        """Convenience class method to load config from a YAML file."""
        with open(file_path, "r") as f:
            config_dict = yaml.safe_load(f)
        config_dict = yaml_deserialize_object(config_dict)
        return FestiveReconPipelineConfig(**config_dict)


@dataclass
class FestiveReconPipelineOutput:
    coeffs: Float[torch.Tensor, "Nt Npe S"]
    times: Float[torch.Tensor, "Nt"]


def sim_src_tar(
        header: PSDHeaderFestive,
        cfg: FestiveReconPipelineConfig,
        device: torch.device,
        ksp_orig: torch.Tensor,
        trj_orig: torch.Tensor,
        festive_kernel: torch.Tensor,
        coord_ofs: torch.Tensor,
        grad: torch.Tensor,
        dcf: torch.Tensor,
        times: torch.Tensor,
        im_size_rec: Tuple[int, int],
        mps_recon: torch.Tensor,
        b0_recon: torch.Tensor,
        coords_recon: torch.Tensor,
        skopeCoeffs: torch.Tensor,
        skopeCoeffs_sim: Optional[torch.Tensor] = None,
        remove_coco_src_data: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simulate source and target k-space data using Skope.
    Pretty realistic but doesn't include T2* or magnitude effects.

    """

    if skopeCoeffs_sim is None:
        skopeCoeffs_sim = skopeCoeffs

    for coefficients in (skopeCoeffs, skopeCoeffs_sim):
        if coefficients.ndim != 3 or coefficients.shape[:2] != times.shape:
            raise ValueError(
                "Skope coefficients must have shape (time, shot, coefficient) matching times"
            )
        if not coefficients.is_floating_point() or not torch.isfinite(coefficients).all():
            raise ValueError("Skope coefficients must be finite real values")

    # X init for skope
    tar_ndim = header.coord.ndim
    Nc = mps_recon.shape[0]
    Nz = ksp_orig.shape[1]
    Nc_rec = cfg.Ncoil_recon or Nc
    ksp_gt_rec = ksp_orig[:Nc_rec].clone()
    Nslc = ksp_gt_rec.shape[1]
    dcf_rec = dcf.float().clone()
    times_rec = times.float().clone()
    trj_rec = trj_orig[:, :, :2].float().clone()
    grad_rec = grad[:, ..., :tar_ndim].float().clone()
    recon_skope = torch.zeros((*im_size_rec, Nslc), dtype=torch.complex64, device=device)
    imperf_cfg = ImperfParams(
        encoding_type = EncodingType.HOFFT,
        enable_coco=cfg.correct_coco and remove_coco_src_data, 
        enable_b0=True,
        enable_kspha=True,
        L = int(cfg.L_hofft_recon * 1.5),
        correct_coco_asym_dev=cfg.correct_coco_asym_dev,
        kernel_size=5,
    )
    rec_cfg = ReconParams(
        recon_type=ReconType.CG,
        max_iter=12,
        lamda=1e-3,
        max_eigen='rough',
    )
    for i in tqdm(range(Nslc), desc="gt recon", leave=False):
        mps_ = mps_recon[:Nc_rec, ..., i].to(device)
        recon_skope[..., i] = imperf_recon_wrapper(
            header,
            ksp_gt_rec[:, i].clone().to(device),
            mps_.clone(),
            trj_rec.clone().to(device),
            dcf_rec.clone().to(device),
            coords=coords_recon[:, :, i].clone().to(device),
            grad=grad_rec.clone().to(device),
            times=times_rec.clone().to(device),
            b0=b0_recon[:, :, i].clone().to(device),
            kspha=skopeCoeffs.clone().to(device),
            cfg=imperf_cfg,
            rec_cfg=rec_cfg,
            fov_shifts=cfg.fov_shifts,
        )

    cleanup_device(device)

    Nrep = coord_ofs.shape[0]
    Nk = festive_kernel.shape[0]
    Nt, Npe = trj_orig.shape[:2]

    trj_src_ = trj_orig[:, :, None].float() + festive_kernel[None, None, :].float().to(trj_orig.device)

    # simulate without magnitude changes
    ksp_tar = torch.zeros((Nc, Nz, Nrep, Nt, Npe), dtype=torch.complex64).to(device)
    ksp_src = torch.zeros((Nc, Nz, Nrep, Nt, Npe, Nk), dtype=torch.complex64).to(device)
    sim_cfg = ImperfParams(
        encoding_type=EncodingType.EXPANDED_ENCODING, # TODO: speed up with HOFFT
        enable_b0=True,
        enable_kspha=True,
        enable_coco=cfg.correct_coco and remove_coco_src_data, 
        correct_coco_asym_dev=cfg.correct_coco_asym_dev,
    )
    x_gt = recon_skope.clone().to(device)
    sim_size = x_gt.shape[:2]
    bparams = batching_params(coil_batch_size=Nc, field_batch_size=1)

    # replicate for src data
    dcf_src = dcf[:, :, None].repeat(1, 1, Nk).to(device)
    grad_src = grad[:, :, None, :].repeat(1, 1, Nk, 1).to(device)
    times_src = times[:, :, None].repeat(1, 1, Nk).to(device)

    # offset phases
    sim_size = mps_recon.shape[1:3]
    grid = gen_grd(sim_size, device=device)
    coord_phs = torch.exp(1j * 2 * torch.pi * (grid[None,] * coord_ofs[:, None, None, :].to(grid.device).float()).sum(dim=-1))

    pbar = tqdm(total=Nz, desc="Src/Target data sim slices", leave=True)
    for z in range(Nz):
        
        sim_cfg.enable_kspha = True
        A_tar = imperf_linop(
            header,
            mps=mps_recon[..., z].clone().to(device),
            trj=trj_orig.clone().to(device),
            dcf=dcf.clone().to(device),
            coords=coords_recon[..., z, :].clone(),
            grad = grad.to(device).clone(),
            times=times.to(device).clone(),
            b0 = b0_recon[:, :, z].to(device).clone(),
            kspha=skopeCoeffs_sim.to(device).clone(), # only z term
            cfg = deepcopy(sim_cfg),
            bparams = bparams,
            fov_shifts=cfg.fov_shifts,
        )

        for k in range(Nrep):
            ksp_tar[:, z, k, :, :] = A_tar(x_gt[..., z] * coord_phs[k])

        sim_cfg.enable_kspha = False
        A_src = imperf_linop(
            header,
            mps=mps_recon[..., z].clone().to(device),
            trj=trj_src_.clone().to(device),
            dcf=dcf_src.clone(),
            coords=coords_recon[..., z, :].clone(),
            grad = grad_src.clone(),
            times = times_src.clone(),
            b0 = b0_recon[:, :, z].to(device).clone(),
            cfg = deepcopy(sim_cfg),
            bparams = bparams,
            fov_shifts=cfg.fov_shifts,
        )
        for k in range(Nrep):
            ksp_src[:, z, k, :, :, :] = A_src(x_gt[..., z] * coord_phs[k])
        
        pbar.update(1)

    pbar.close()

    cleanup_device(device)

    return ksp_src, ksp_tar


def festive_recon_pipeline(
    data_folder: Path,
    device_idx: int,
    cfg: FestiveReconPipelineConfig = FestiveReconPipelineConfig(),
    reprocess: bool = False,
    skopeCoeffs: Optional[Float[torch.Tensor, "Nt Npe Ncoeff"]] = None,
    initEstCoeffs: Optional[Float[torch.Tensor, "Nt Npe S"]]= None,
) -> FestiveReconPipelineOutput:

    device = torch.device(device_idx)
    data_not_reconnable = cfg.data_not_reconnable # NOTE: for cases like GIRF

    if cfg.simulate:
        assert skopeCoeffs is not None, "Must provide skopeCoeffs if simulating"

    if isinstance(data_folder, str):
        data_folder = Path(data_folder).resolve()
    if isinstance(cfg, (str, Path)):
        cfg_path = Path(cfg).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file {cfg_path} does not exist.")
        cfg = FestiveReconPipelineConfig.from_yaml(cfg_path)

    if cfg.N_est_y is None:
        cfg.N_est_y = cfg.N_est_x
    im_size_est = (cfg.N_est_x, cfg.N_est_y)

    save_name = f"{cfg.save_name_default}-sim" if cfg.simulate else cfg.save_name_default
    save_folder = data_folder / save_name
    fig_dir = save_folder / "figs"
    if not fig_dir.exists() and cfg.save:
        save_folder.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)

    if (not reprocess) and (save_folder / "coeffs.pt").exists():
        logger.info(f"Found completed recons, returning...")
        coeffs_data = torch.load(save_folder / "coeffs.pt", weights_only=True, map_location=device)
        return FestiveReconPipelineOutput(
            coeffs=coeffs_data["coeffs"], times=coeffs_data["times"]
        )

    if cfg.plot:
        viewer_dict = {}
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("webagg")
        from festive.plot import plot_spherical_harmonic_coeffs
        from pyeyes import ComparativeViewer as cv
        from pyeyes import launch_viewers

    # logger
    if cfg.save:
        logger_file = save_folder / "recon.log"
        if logger_file.exists():
            logger_file.unlink()
        logger_sink = logger.add(
            save_folder / "recon.log", level="INFO", rotation="10 MB", backtrace=True, diagnose=True
        )

    # device memory management
    dev_mem_gb = torch.cuda.get_device_properties(device_idx).total_memory / 1024**3
    dev_mem_gb_avail = (torch.cuda.mem_get_info(device_idx)[0]) / 1024**3
    logger.info(f"Using device {device} with {dev_mem_gb:.1f} GB total, {dev_mem_gb_avail:.1f} GB available")

    # target data
    header = load_header(data_folder / "header.yaml")
    assert isinstance(
        header, PSDHeaderFestive
    ), f"Expected header to be of type PSDHeaderFestive, got {type(header)}"

    with open(data_folder / "target" / "trj_metadata.yaml", "r") as f:
        trj_metadata = yaml.safe_load(f)
    im_size_rec = (trj_metadata["Nx"], trj_metadata["Ny"]) # recon image size
    tar_ndim = trj_metadata["ndim"]
    fov = header.coord.fov # list in [mm]

    src_meta = yaml.safe_load((data_folder / "source" / "trj_metadata.yaml").read_text())
    Nx_src = int(src_meta["Nx"])
    Ny_src = int(src_meta["Ny"])
    npad_ofs = int(src_meta["npad_ofs"])

    # Source data
    logger.info("Loading source recon data...")
    cfg_src_rec = SourceReconPipelineConfig(
        return_coil_img_recons=(cfg.coil_imgs_pth is None),
        fov_shifts=cfg.fov_shifts,
    )
    epti_recon_data = source_recon_pipeline(
        data_folder, device_idx=device_idx, reprocess=False, cfg=cfg_src_rec
    )
    if cfg.coil_imgs_pth is not None:
        logger.info(f"Loading custom coil images from {cfg.coil_imgs_pth}...")
        epti_coil_imgs = torch.load(cfg.coil_imgs_pth, map_location=device, weights_only=True)
    else:
        epti_coil_imgs = epti_recon_data.coil_imgs
    TEs = epti_recon_data.TEs
    b0 = epti_recon_data.b0
    mps_recon = epti_recon_data.mps_tar
    b0_recon = epti_recon_data.b0_tar
    epti_rec_mean = epti_recon_data.recons.abs().mean(dim=0)
    logger.info(f"coil_imgs shape: {epti_coil_imgs.shape}, {epti_coil_imgs.device}")
    logger.info(f"TEs: {TEs.min()*1000:0.1f}-{TEs.max()*1000:0.1f}ms")

    # get fresh sense maps at low-res image size
    mps = get_coil_sensitivites(
        epti_coil_imgs, 
        im_size=im_size_est,
        fit_3d=False,
        N_acs=header.op.src_nfs,
        esp_crop_thresh=0.95,
        maps_time_indices=[0,],
        fill_mask_holes_2d = True,
        device = device,
        verbose=True,
    )
    
    # Initialize estimate with a provided set of coefficients (i.e. for iterative refinement or skope refinement)
    init_est = False
    if initEstCoeffs is not None:
        init_est = True
        initEstCoeffs = initEstCoeffs.to(device)
        logger.info(f"Using provided initial estimate for festive coefficients.")

    """
    Unpack data
    """
    logger.info(f"Loading target data...")
    ksp_tar = torch.load(data_folder / "target" / "ksp.pt",  weights_only=True, map_location="cpu")
    times = torch.load(data_folder / "target" / "times.pt", weights_only=True, map_location="cpu")
    trjdat = torch.load(data_folder / "target" / "trj.pt", weights_only=True, map_location="cpu")
    trj = trjdat["trj"]
    grad = trjdat["grad"]
    if "grad_unscaled" in trjdat:
        logger.info(f"Using unscaled gradient for per-axis festive...")
        grad_feat = trjdat["grad_unscaled"]
    else:
        if header.op.tar_gx_scale_pct < 100 or header.op.tar_gy_scale_pct < 100 or header.op.tar_gz_scale_pct < 100:
            logger.warning(f"No unscaled gradient found for axis-scaled festive, using normal scale gradient for festive features....")
        grad_feat = grad.clone()
    
    slew = derive_gradient_waveforms(grad_feat, 'grad', dt=header.dt * 1e3)[2]
    dcf = trjdat["dcf"]

    # scaling
    ksp_tar = ksp_tar / ksp_tar.abs().max()

    # coco compensation if axial, otherwise get spatial/temporals
    remove_coco_src_data = False
    if cfg.correct_coco and (tar_ndim == 3):
        logger.info(f"Will remove coco phase from z axis for 3D data...")
        remove_coco_src_data = True
    elif cfg.correct_coco and (header.plane != ScanPlane.AXIAL.value):
        logger.info(f"Will remove coco phase from non-axial data...")
        remove_coco_src_data = True

    if cfg.correct_coco and (header.plane == ScanPlane.AXIAL.value) and tar_ndim == 2:
        logger.info(f"Correcting axial coco phase. Asym dev correction: {cfg.correct_coco_asym_dev}...")
        coco_phase = get_coco_phase_axial(grad / 100, header=header, correct_asym_dev=cfg.correct_coco_asym_dev)
        ksp_tar = ksp_tar * coco_phase[None, :, :, :, None, None]

    # 3D nominal trj removal
    if tar_ndim == 3:
        logger.info(f"Removing slice-phase for 2D acquisition.")
        slcpos = torch.tensor(header.coord.slcpos).to(trj.device).to(trj.dtype)
        trj_z_phase = torch.exp(1j * 2 * torch.pi * trj[..., 2][None,] / fov[2] * slcpos[:, None, None])
        if header.vendor.lower() == MriVendor.SIEMENS.value.lower():
            trj_z_phase = trj_z_phase.conj()
        ksp_tar = ksp_tar * trj_z_phase[None, :, :, :, None, None]

    # only use 2D trajectory from here.
    trj = trj[..., :2]

    coord_ofs = torch.load(
        data_folder / "target" / "coord_ofs.pt", weights_only=True, map_location="cpu"
    ).float()
    Nx_cent, Ny_cent = torch.where(coord_ofs.norm(dim=-1) == 0)
    Nx_cent = int(Nx_cent[0].item())
    Ny_cent = int(Ny_cent[0].item())

    # flatten replicate dimension
    ksp_tar = rearrange(ksp_tar, "... X Y -> ... (X Y)").moveaxis(-1, 2)
    coord_ofs = rearrange(coord_ofs, "X Y d -> (X Y) d")

    # blip coco phase correction
    remove_blip_coco_src_data = False
    blip_pth = data_folder / "blip_offset.pt"
    if blip_pth.exists() and cfg.correct_coco_blips:
        if cfg.correct_coco and (header.plane == ScanPlane.AXIAL.value):
            logger.info(f"Correcting blip coco phase for axial data...")
            blip_dat = torch.load(blip_pth, weights_only=True, map_location="cpu")
            blip_scales = coord_ofs / blip_dat["kmax"][None,]
            blip_grad = blip_dat["grad"][:, None, None] * blip_scales[None, :, :]
            blip_coco_phase = get_coco_phase_axial(
                blip_grad / 100, 
                header=header, 
                correct_asym_dev=cfg.correct_coco_asym_dev, 
            )[:, -1, :] # (Nslc, Nrep,)
            ksp_tar = ksp_tar * blip_coco_phase[None, :, :, None, None]
        elif remove_coco_src_data:
            logger.info(f"Applying higher order blip coco correction on source data...")
            remove_blip_coco_src_data = True
    else:
        logger.warning(f"No blip offset found at {blip_pth}. Skipping blip coco correction.")

    logger.info(f"ksp_tar full shape: {ksp_tar.shape}, {ksp_tar.device}")

    # possibly further reduce number of shots for debugging
    Nshot_acq = dcf.shape[-1] # total number of shots acquired
    pe_slc = slice(None,)
    if cfg.Npe_max is not None:
        pe_slc = slice(None,)
        if (cfg.Npe_max % Nshot_acq == 0):
            logger.info(
                f"Derating #shots for FESTiVE with equal interleave reduction (every {cfg.Npe_max // Nshot_acq} for {Nshot_acq} shots)"
            )
            pe_slc = slice(0, Nshot_acq, cfg.Npe_max // Nshot_acq)
        elif (cfg.Npe_max < Nshot_acq):
            logger.info(
                f"Derating #shots for FESTiVE by just taking the first {cfg.Npe_max}/{Nshot_acq}..."
            )
            pe_slc = slice(0, cfg.Npe_max)
        else:
            logger.warning(f"Requested derate to {cfg.Npe_max}, but only {Nshot_acq} shots acquired. Keeping all shots.")
        ksp_tar = ksp_tar[..., pe_slc]
        trj = trj[:, pe_slc, :].clone()
        grad = grad[:, pe_slc, :].clone()
        grad_feat = grad_feat[:, pe_slc, :].clone()
        slew = slew[:, pe_slc, :].clone()
        dcf = dcf[:, pe_slc].clone()
        times = times[:, pe_slc].clone()
    elif cfg.pe_slc is not None:
        logger.info(f"Using custom pe_slc: {cfg.pe_slc}")
        pe_slc = cfg.pe_slc
        ksp_tar = ksp_tar[..., pe_slc].clone()
        trj = trj[:, pe_slc, :].clone()
        grad = grad[:, pe_slc, :].clone()
        grad_feat = grad_feat[:, pe_slc, :].clone()
        slew = slew[:, pe_slc, :].clone()
        dcf = dcf[:, pe_slc].clone()
        times = times[:, pe_slc].clone()

    # derating coord ofs
    if cfg.rep_inds is not None:
        logger.info(f"Derating target acquisition by using only {len(cfg.rep_inds)} reps indices: {cfg.rep_inds}")
        coord_ofs = coord_ofs[cfg.rep_inds].clone()
        ksp_tar = ksp_tar[:, :, cfg.rep_inds].clone()

    """
    Interpolation of source recon images to source kernel points
    """
    # source/tar
    trj_orig = trj.clone()
    trj_tar = trj[None,] - coord_ofs[:, None, None]  # (Nrep, Nt, Npe, d) # NOTE: subtract don't add
    # d = trj.shape[-1]
    if cfg.K_src_y is None:
        cfg.K_src_y = cfg.K_src
    festive_kernel = create_festive_kernel((cfg.K_src, cfg.K_src_y), dk=1, flatten=True)
    trj_src = (
        trj_tar[:, :, :, None, :] + festive_kernel[None, None, None, :, :]
    )  # (Nrep, Nt, Npe, Nsrc, d)

    # shift FOV
    if cfg.fov_shifts is not None:
        fov_shifts = orient_image_shifts(cfg.fov_shifts, header)
        if abs(fov_shifts[0]) > 0:
            ksp_tar = ksp_tar * torch.exp(-1j * 2 * torch.pi * fov_shifts[0] / fov[0] * trj_tar[..., 0])[None, None,].to(ksp_tar.device)
        if abs(fov_shifts[1]) > 0:
            ksp_tar = ksp_tar * torch.exp(-1j * 2 * torch.pi * fov_shifts[1] / fov[1] * trj_tar[..., 1])[None, None,].to(ksp_tar.device)

    # Determine time interval to use for interpolation based on echo spacing
    interp_twidth = ceil(cfg.Ninterp_echoes * TEs.diff().mean().item() * 1000) / 1000

    # Target bookkeeping
    z_pos_train = torch.tensor(header.coord.slcpos).float() / 1000  # [mm]->[m]
    Nslc = z_pos_train.shape[0]

    # Find nominals
    rp_nom_idx = torch.argmin(trj_tar[:, 0, 0, :].norm(p=2, dim=-1)).item()
    kern_nom_idx = torch.argmin(festive_kernel.norm(p=2, dim=-1)).item()

    logger.info(f"Trj src shape: {trj_src.shape}")
    logger.info(f"trj tar shape: {trj_tar.shape}")
    logger.info(f"rp nom idx: {rp_nom_idx}")
    logger.info(f"kern nom idx: {kern_nom_idx}")
    logger.info(f"Interp twidth: {interp_twidth*1000}ms")

    # Compress coils before simulation of ksp_src for speed
    if cfg.compress_coils:
        comp_zslc = slice(0, Nslc, int(ceil(Nslc / 10)))
        comp_pslc = slice(0, ksp_tar.shape[-1], int(ceil(ksp_tar.shape[-1] / 10)))
        comp_ksp = ksp_tar[:, comp_zslc, rp_nom_idx, :, comp_pslc].clone().to(device)
        epti_coil_imgs = epti_coil_imgs.permute(1, 0, 2, 3, 4)
        _, epti_coil_imgs, ksp_tar, mps, mps_recon = compress_coils(
            comp_ksp, cfg.Ncoil_est, epti_coil_imgs.cpu(), ksp_tar, mps, mps_recon
        )
        epti_coil_imgs = epti_coil_imgs.permute(1, 0, 2, 3, 4)
    elif ksp_tar.shape[0] > cfg.Ncoil_est:
        # NOTE: this path is for if coils have been pre-compressed 
        logger.info(f"Truncating to {cfg.Ncoil_est} coils for festive recon...")
        epti_coil_imgs = epti_coil_imgs[:, :cfg.Ncoil_est]
        ksp_tar = ksp_tar[:cfg.Ncoil_est]
        mps = mps[:cfg.Ncoil_est]
        mps_recon = mps_recon[:cfg.Ncoil_est]
    elif ksp_tar.shape[0] < cfg.Ncoil_est:
        logger.warning(f"Requested {cfg.Ncoil_est} coils for festive recon, but only {ksp_tar.shape[0]} coils available.")
        cfg.Ncoil_est = ksp_tar.shape[0]


    """
    Image space things
    """
    coords = get_imaging_coordinates(header, im_size_est, fov_shifts=cfg.fov_shifts)
    coords_recon = get_imaging_coordinates(header, im_size_rec, fov_shifts=cfg.fov_shifts)
    b0 = spatial_resize(b0.moveaxis(-1, 0), im_size_est, method="poly", order=3, preserve_dc_position=True).moveaxis(0, -1)

    # kmax for source data
    kmax_x = (Nx_src - 1) // 2
    kmax_y = (Ny_src - 1) // 2
    if cfg.apply_npad_ofs:
        kmax_x = kmax_x - npad_ofs
        kmax_y = kmax_y - npad_ofs
    logger.info(f"Using kmax = ({kmax_x}, {kmax_y}) cycles/image (pad={cfg.apply_npad_ofs})")

    # Invalid mask (we don't need to simulate to these points)
    trj_src_scale = trj_src.clone()
    trj_src_scale[..., 0] = trj_src_scale[..., 0] / kmax_x
    trj_src_scale[..., 1] = trj_src_scale[..., 1] / kmax_y
    invalid_mask = (trj_src_scale.norm(p=torch.inf, dim=-1) > 1.0).any(dim=-1)  # [Nrp, Nt, Npe]
    valid_mask = ~invalid_mask

    """
    Target data 
    """
    if cfg.simulate:
        # Simulate source and target data, assuming skope coeffs as ground truth imperfection

        # Simulating without T2s for now
        logger.info(f"Simulating source and target data with Skope model...")
        src_data_dir = data_folder / save_name / "sim_data"
        if not src_data_dir.exists() and cfg.save:
            src_data_dir.mkdir(parents=True, exist_ok=True)
        if cfg.src_data_pth is not None:
            src_data_pth = Path(cfg.src_data_pth)
        else:
            src_data_pth = src_data_dir / f"ksp_src_{cfg.K_src}x{cfg.K_src_y}.pt"
        if (not cfg.regen_src) and src_data_pth.exists():
            logger.info(f"Loading pre-computed ksp_src from {src_data_pth}...")
            sim_data = torch.load(src_data_pth, map_location="cpu", weights_only=True)
            ksp_src = sim_data["ksp_src"]
            ksp_tar = sim_data["ksp_tar"]
        else:
            # simulate without magnitude changes
            ksp_src, ksp_tar = sim_src_tar(
                header,
                cfg,
                device,
                ksp_tar[:, :, rp_nom_idx].clone().to(device),
                trj_orig.to(device),
                festive_kernel.to(device),
                coord_ofs.to(device),
                grad.to(device),
                dcf.to(device),
                times.to(device),
                im_size_rec,
                mps_recon,
                b0_recon,
                coords_recon,
                skopeCoeffs=skopeCoeffs.to(device),
                remove_coco_src_data=remove_coco_src_data,
            )
                    
            # save
            if cfg.save and cfg.save_src_data:
                torch.save(dict(ksp_src=ksp_src, ksp_tar=ksp_tar), src_data_pth)
    else:
        """
        Make true source data from EPTI
        """
        src_data_dir = data_folder / save_name / "src_data"
        if not src_data_dir.exists() and cfg.save and cfg.save_src_data:
            src_data_dir.mkdir(parents=True, exist_ok=True)
        if cfg.src_data_pth is not None:
            src_data_pth = Path(cfg.src_data_pth)
        else:   
            src_data_pth = src_data_dir / f"ksp_src_{cfg.K_src}x{cfg.K_src_y}.pt"
        if (not init_est) and (not cfg.regen_src) and src_data_pth.exists():
            logger.info(f"Loading pre-computed ksp_src from {src_data_pth}...")
            ksp_src = torch.load(src_data_pth, map_location="cpu", weights_only=True)
        else:
            # heuristic on what fits in 48GB GPU
            src_bs = int(256 * (9.0/(interp_twidth*1000)) * (dev_mem_gb / 48) * (25 * 9) / (trj_src.shape[0] * trj_src.shape[2] * trj_src.shape[3]))
            src_bs = max(min(src_bs, 512), 2)
            
            st_phase_lr = None
            st_phase = None
            remove_spatial_coco_blips = False
            if init_est:
                logger.info(f"Simulating initial est onto ksp_src...")
                im_size_epti = epti_coil_imgs.shape[2:4]
                epti_nslc = epti_coil_imgs.shape[4]
                coords_src = get_imaging_coordinates(header, im_size_epti, fov_shifts=cfg.fov_shifts)
                DSHT = DiscreteSphericalHarmonicTransform(
                    coords_src.to(device),
                    ndim=3,
                    default_mask=None, # TODO: mask
                    lambda_reg=1e-15,
                    subsample_factor=1,
                    sh_order=3,
                )
                Nt, Npe = initEstCoeffs.shape[:2]
                st_phase = torch.zeros((Nt, Npe, *im_size_epti, epti_nslc), dtype=torch.float32)
                iterator, Niterator = batch_iterator(Nt, 100, return_len=True)
                for iL, iR in tqdm(iterator, total=Niterator, desc="SH fit calculations", leave=False):
                    st_phase[iL:iR] = DSHT.adjoint(initEstCoeffs[iL:iR]).cpu() # * mask.cpu()
                st_phase = st_phase.permute(0, 1, 4, 2, 3)  # Nt Npe Nslc Nx Ny
            elif remove_coco_src_data:
                im_size_epti = epti_coil_imgs.shape[2:4]
                epti_nslc = epti_coil_imgs.shape[4]
                coords_src = get_imaging_coordinates(header, im_size_epti, fov_shifts=cfg.fov_shifts)
                coco_spatials = form_coco_spatials(coords_src, header=header, correct_asym_dev=cfg.correct_coco_asym_dev) # (X, Y, Z, 3)
                coco_temporals = form_coco_temporals(grad.cpu() / 100, header, times=times.cpu(), correct_asym_dev=cfg.correct_coco_asym_dev) * 2 * torch.pi
                remove_spatial_coco_blips = remove_blip_coco_src_data
                if not remove_spatial_coco_blips:
                    coco_msk = (coco_temporals.abs().sum(dim=(1,2)) > 0) & (coco_spatials.abs().sum(dim=(1,2,3)) > 0)
                    coco_spatials = coco_spatials[coco_msk]
                    coco_temporals = coco_temporals[coco_msk]
                st_phase_lr = (coco_temporals.cpu(), coco_spatials.moveaxis(-1, 1).cpu())


            epti_coil_imgs = epti_coil_imgs.permute(0, 1, 4, 2, 3).contiguous()

            if remove_spatial_coco_blips:
                # Higher order coco: Need a different coco phase generated from the blip per repetition. 
                # Doing this in the native epti_interp_to_src_trj...() is not simple. 
                # So, though inefficient, we just will loop outside here.
                blip_dat = torch.load(blip_pth, weights_only=True, map_location="cpu")
                blip_scales = coord_ofs / blip_dat["kmax"][None,]
                blip_grad = blip_dat["grad"][:, None, None] * blip_scales[None, :, :]
                blip_coco_alpha = form_coco_temporals(blip_grad / 100, header, correct_asym_dev=cfg.correct_coco_asym_dev)[:, -1, :] * 2 * torch.pi # (B, R)
                blip_coco_alpha = blip_coco_alpha.cpu()
                coco_temporals_tmp = st_phase_lr[0].clone()
                coco_spatials_tmp = st_phase_lr[1].clone()
                coco_temporals_tmp = coco_temporals_tmp[:, :, None, :] + blip_coco_alpha[:, None, :, None]
                Nrep = trj_src.shape[0]
                coco_temporals_tmp = rearrange(coco_temporals_tmp, "B Nt Nrep Npe -> B Nt (Nrep Npe)")
                trj_src_repflattened = rearrange(trj_src, "Nrep Nt Npe Nsrc d -> 1 Nt (Nrep Npe) Nsrc d")
                valid_mask_repflattened = rearrange(valid_mask, "Nrep Nt Npe -> 1 Nt (Nrep Npe)")
                ksp_src = epti_interp_to_src_trj_interp_img_space(
                    epti_coil_imgs,  # Nt Nc Nz Nx Ny
                    TEs.to(device),
                    trj_src_repflattened.to(device),
                    times[:, 0].to(device),
                    valid_mask = valid_mask_repflattened,
                    st_phase = st_phase,
                    st_phase_lr = (coco_temporals_tmp.clone(), coco_spatials_tmp.clone()),
                    batch_size=src_bs,
                    interp_twidth=interp_twidth,
                    interp_backend="torch",
                    device=device,
                    verbose=True,
                )
                ksp_src = rearrange(ksp_src, "Nc Nslc 1 Nt (Nrep Npe) Nsrc -> Nc Nslc Nrep Nt Npe Nsrc", Nrep=Nrep).contiguous()
            else:
                ksp_src = epti_interp_to_src_trj_interp_img_space(
                    epti_coil_imgs,  # Nt Nc Nz Nx Ny
                    TEs.to(device),
                    trj_src.to(device),
                    times[:, 0].to(device),
                    valid_mask = valid_mask,
                    st_phase = st_phase,
                    st_phase_lr = st_phase_lr,
                    batch_size=src_bs,
                    interp_twidth=interp_twidth,
                    interp_backend="torch",
                    device=device,
                    verbose=True,
                )

            # save
            if cfg.save and cfg.save_src_data:
                logger.info(f"Saving src data to {src_data_pth}...")
                torch.save(ksp_src, src_data_pth)

    cleanup_device(device)

    # ensure we compressed coils to the right limit
    Nc_des = cfg.Ncoil_est
    Nc_act = ksp_src.shape[0]
    assert Nc_act >= Nc_des, f"Actual number of coils {Nc_act} is less than desired {Nc_des}"
    if Nc_act > Nc_des:
        logger.info(f"Trimming from {Nc_act} to {Nc_des} coils...")
        mps = mps[:Nc_des].clone()
        ksp_src = ksp_src[:Nc_des].clone()
        ksp_tar = ksp_tar[:Nc_des].clone()

    # potentially apply RF spiking correction
    rf_spike_mask = None
    trjsum = trj_orig.abs().sum()
    if cfg.rf_spike_correction and trjsum > 1e-5:
        rf_spike_kwargs = dict(
            height_factor = 2.0,
        )
        if cfg.rf_spike_filter_kwargs is not None:
            rf_spike_kwargs.update(cfg.rf_spike_filter_kwargs)
        rf_spike_mask = get_rf_spike_mask(
            ksp_tar, trj_tar, grad.to(device), header.dt, device,
            verbose = cfg.debug_mode, debug = cfg.debug_mode,
            rf_spike_filter_kwargs = rf_spike_kwargs,
        ).cpu()
        cleanup_device(device)
        ksp_tar = ksp_tar * rf_spike_mask.to(ksp_tar.device)[None,]
        logger.info(f"Applied RF spiking correction, {(rf_spike_mask.numel()  - rf_spike_mask.sum()) / rf_spike_mask.numel() * 100:.2f}% of data masked")
    elif cfg.rf_spike_correction:
        logger.warning(f"RF spiking correction requested trj is FID. Skipping...")

    # ksp for recon
    ksp_orig = ksp_tar[:, :, rp_nom_idx].cpu().clone()

    ksp_src[:, :, invalid_mask, :] = 0
    ksp_tar[:, :, invalid_mask] = 0
    Nslc = ksp_src.shape[1]
    Npe = invalid_mask.shape[-1]
    train_weights = (~invalid_mask).to(torch.float32)  # [Nrp Nt Npe]
    train_weights = train_weights[None,].repeat(Nslc, 1, 1, 1)  # [Nslc Nrp Nt Npe]
    if rf_spike_mask is not None:
        train_weights = train_weights * rf_spike_mask.to(train_weights.device)

    """
    Initial Recon
    """
    kmax_est = im_size_est[0] // 2
    if data_not_reconnable:
        lr_recon_inds = []
    else:
        lr_recon_inds = torch.where(trj_tar[rp_nom_idx].norm(p=torch.inf, dim=-1) <= kmax_est)[0].unique().sort()[0]
    if len(lr_recon_inds) > 0:
        logger.info(f"Using {len(lr_recon_inds)}/{trj_tar.shape[1]} timepoints for LR recon...")
        lr_tslc = lr_recon_inds
    else:
        logger.warning(f"No LR timepoints found, using all timepoints for recon...")
        lr_tslc = slice(None)

    trj_rec = trj_tar[rp_nom_idx, lr_tslc, ..., :2].float().clone()
    grad_rec = grad[lr_tslc, ..., :tar_ndim].float().clone()
    ksp_rec_src = ksp_src[:, :, rp_nom_idx, lr_tslc, :, kern_nom_idx].clone()
    ksp_rec_tar = ksp_tar[:, :, rp_nom_idx, lr_tslc, :].clone()
    dcf_rec = dcf[lr_tslc].float().clone()
    times_rec = times[lr_tslc].float().clone()
    init_cfg = ImperfParams(
        encoding_type=EncodingType.HOFFT,
        enable_coco=remove_coco_src_data and cfg.correct_coco,
        correct_coco_asym_dev=cfg.correct_coco_asym_dev,
        enable_b0=True,
        enable_kspha=False,
        kernel_size=3,
        L=min(int(cfg.L_hofft_recon * 0.75), 3),
    )
    init_rec_cfg = ReconParams()
    init_recon_src = torch.zeros((*im_size_est, Nslc), dtype=torch.complex64, device=device)
    init_recon_tar = torch.zeros((*im_size_est, Nslc), dtype=torch.complex64, device=device)
    if data_not_reconnable:
        logger.info(f"Note: skipping initial recon for non-imaging acq data")
    else:
        for i in tqdm(range(Nslc), desc="Initial recon", leave=True):
            init_recon_src[..., i] = imperf_recon_wrapper(
                header,
                ksp_rec_src[:, i].to(device),
                mps[..., i].to(device).clone(),
                trj_rec.to(device).clone(),
                dcf_rec.to(device).clone(),
                coords=coords[:, :, i].to(device).clone(),
                grad=grad_rec.to(device).clone(),
                times=times_rec.to(device).clone(),
                b0=b0[:, :, i].to(device).clone(),
                kspha=None,
                cfg=deepcopy(init_cfg),
                rec_cfg=deepcopy(init_rec_cfg),
                fov_shifts=cfg.fov_shifts,
            )
            init_recon_tar[..., i] = imperf_recon_wrapper(
                header,
                ksp_rec_tar[:, i].to(device),
                mps[..., i].to(device).clone(),
                trj_rec.to(device).clone(),
                dcf_rec.to(device).clone(),
                coords=coords[:, :, i].to(device).clone(),
                grad=grad_rec.to(device).clone(),
                times=times_rec.to(device).clone(),
                b0=b0[:, :, i].to(device).clone(),
                kspha=None,
                cfg=deepcopy(init_cfg),
                rec_cfg=deepcopy(init_rec_cfg),
                fov_shifts=cfg.fov_shifts,
            )
        
        # find scale to normalize src to target, with phase rounding to pi/10
        if cfg.norm_by_init_recon:
            norm_scale = torch.linalg.vecdot(
                init_recon_tar.flatten(),
                init_recon_src.flatten(),
                dim=0,
            ) / (torch.linalg.vector_norm(init_recon_tar.flatten(), dim=0) ** 2 + 1e-8)
            scale_phase_rounded = torch.round(norm_scale.angle() / (np.pi/10)) * (np.pi/10)
            norm_scale = norm_scale.abs() * torch.exp(1j * scale_phase_rounded)
            ksp_tar = ksp_tar * norm_scale.to(ksp_tar.device)
            ksp_orig = ksp_orig * norm_scale.to(ksp_orig.device)
            init_recon_tar = init_recon_tar * norm_scale
            logger.info(f"Normalizing tar to src by init recon scale: mag={norm_scale.abs().item():0.2f}, phase={norm_scale.angle().item()/np.pi:0.1f}pi")

        # view initially
        if cfg.debug_mode:
            cv(
                dict(
                    Src = orient_image_inplane(init_recon_src, header),
                    Tar = orient_image_inplane(init_recon_tar, header),
                ), list('xyz')
            ).launch("Initial recons")

    """
    Festive
    """
    if cfg.feature_names is not None:
        feature_names = cfg.feature_names
    else:
        feature_names = ["zpos", "time"]
        if data_not_reconnable:
            cal_axes = torch.arange(grad_feat.shape[-1], device=grad.device)[(grad_feat.abs().sum(dim=0).sum(dim=0) > 0)]
            cal_axes = cal_axes.int().cpu().numpy().tolist()
            if 0 in cal_axes:
                feature_names.extend(["gx"])
            if 1 in cal_axes:
                feature_names.extend(["gy"])
            if 2 in cal_axes:
                feature_names.extend(["gz"])
        else:
            feature_names.extend(["gx", "gy"])
            if tar_ndim == 3:
                feature_names.append("gz")
        if Npe > 1 and not cfg.fit_mlp_per_pe:
            feature_names.append("pe")

    cfg_est = FestivePipelineConfig(
        device_idx=device_idx,
        save=cfg.save,
        return_st_matrix=True,  # NOTE: generally not necessary if just wanting the coeffs
        feature_normalization=None,  # best to use defaults
        ksp_normalization_method="scale-mag",  # "scale-mag",
        Npe_train_max=None,
        est_max_target_coils=mps.shape[0],  # NOTE: doing <20 made things very bad
        est_kernel_svd_thresh=30,
        est_time_batch_size=50,
        early_temporal_subsample=cfg.early_temporal_subsample,
        loss_weighting=cfg.loss_weighting,
        # best features I could find in sim
        est_base_feature_names=feature_names,
        est_add_shift_grad=False,  # Can help, but not significantly... remove if memory or time is a problem
        est_gradshift_S=100,
        est_gradshift_M=8,
        est_gradshift_rtheta=False,
        fmax=cfg.fmax, # NOTE: might be hurting performance?
        bgnd_phase_removal="first",
        remove_st_magnitude=False,
        estimation_scale=1,
        estimation_rescaling_temporal_undersampling=10,
        estimation_rescaling_unwrap=cfg.estimation_rescaling_unwrap,
        estimation_temporal_unwrap=cfg.estimation_temporal_unwrap,
        remove_singularities=cfg.remove_singularities,  # NOTE: for diffusion mainly
        sh_fit_order=cfg.sh_fit_order, # NOTE: might be hurting performance?
        weight_sh_fit_by_rec_mag=cfg.weight_sh_fit_by_rec_mag,  # NOTE: might be hurting performance?
        sh_smooth_poly_order=cfg.sh_temporal_smooth_poly_order, # NOTE: for diffusion mainly
        sh_smooth_window_size=cfg.sh_temporal_smooth_window_size, # NOTE: for diffusion mainly
        L_sh=cfg.L_sh,
        L_sh_compress=cfg.L_sh_compress,
        sh_lr_compress_inds=cfg.sh_lr_compress_inds,
        sh_lr_med_filt_size=cfg.sh_lr_med_filt_size,
    )

    if cfg.net_params is not None:
        netparms = cfg.net_params
    else:
        logger.info(f"Using default net params...")
        netparms = dict(
            num_layers=3,  # NOTE: adding 3-->4 layers makes things better but takes more memory / longer
            latent_width=48,
            hidden_widths=128,
            input_mapping="gaussian",
            mapping_include_input=True,
            mapping_sigma=0.75,
            mapping_size=64,
        )
    
    cfg_mdl = FestiveModelConfig(
        target=ComplexLatentFestiveMLP,
        params=netparms,
        epochs=cfg.num_epochs,
        num_steps=cfg.num_steps,
        kernel_initialization=cfg.kernel_initialization,
        batch_size=2**16,  # NOTE: too small batch size (<=2**12) bad
        lr=4e-4,
        # criterion=torch_utils.ComplexSmoothL1Loss, # NOTE: ComplexSmoothL1 supresses representable max phase pretty badly
        regularizers={
            "TikonovRegularizer": dict(lamda=5e-10, epoch_start=None)
        },  # NOTE: over-regularizing results in under-estimation, so keep this small.
    )

    # For debugging replicate dimension (fixed as of 20250829)
    Npe = ksp_tar.shape[-1]
    if cfg.center_rep_only:
        rp_slc = slice(rp_nom_idx, rp_nom_idx + 1)
        tslc = lr_tslc
        if skopeCoeffs is not None:
            skopeCoeffs = skopeCoeffs[tslc, :, :]
    else:
        rp_slc = slice(None)
        tslc = slice(None)

    # Rough 0th order correction. NOTE: can do better, but this is just to prevent excessive wrapping in fit
    if cfg.rough_zero_order_correct:
        # Estimate
        zero_order_sigma = cfg.zero_order_sigma
        ksrc_zero = ksp_src[:, :, rp_slc, tslc, ..., kern_nom_idx].clone()
        ktar_zero = ksp_tar[:, :, rp_slc, tslc].clone()
        ksrc_zero = ksrc_zero / rearrange(ksrc_zero, "C Z R T P -> Z R (C T P)").abs().norm(dim=-1)[None, :, :, None, None]
        ktar_zero = ktar_zero / rearrange(ktar_zero, "C Z R T P -> Z R (C T P)").abs().norm(dim=-1)[None, :, :, None, None]
        ksrc_zero = rearrange(ksrc_zero, "Nc Nslc Nrep Nt Npe -> Nt Npe (Nc Nslc Nrep)") # (B, Examples)
        ktar_zero = rearrange(ktar_zero, "Nc Nslc Nrep Nt Npe -> Nt Npe (Nc Nslc Nrep)") # (B, Examples)
        zero_order_rough = torch.sum(ksrc_zero * ktar_zero.conj(), dim=-1) / (torch.sum(torch.abs(ksrc_zero)**2, dim=-1) + 1e-8)
        zero_order_rough = gaussian_filter1d(zero_order_rough.real.cpu().numpy(), sigma=zero_order_sigma, axis=0) + 1j * gaussian_filter1d(zero_order_rough.imag.cpu().numpy(), sigma=zero_order_sigma, axis=0)
        zero_order_rough = torch.tensor(zero_order_rough, device=device)
        zero_order_rough = torch_unwrap_1d(zero_order_rough.angle(), dim=0)
        logger.info(f"Rough zero order phase range: {zero_order_rough.min():0.1f} to {zero_order_rough.max():0.1f} rad")

        # Apply
        ksp_tar[:, :, rp_slc, tslc] = ksp_tar[:, :, rp_slc, tslc] * torch.exp(1j * zero_order_rough[None, None, None, :, :].to(ksp_tar.device))
        
        if cfg.debug_mode:
            fig, ax = plt.subplots(Npe, 1, figsize=(8, 4*Npe))
            if Npe == 1:
                ax = [ax]
            for i in range(Npe):
                ax[i].plot(times[:, i].cpu() * 1000, zero_order_rough[:, i].cpu(), label="rough 0th")
                if skopeCoeffs is not None:
                    ax[i].plot(times[:, i].cpu() * 1000, skopeCoeffs[:, i, 0].cpu(), label="skope")
                ax[i].set_ylabel(f"PE {i} [rad]")
            ax[i].set_xlabel("Time [ms]")
            ax[0].legend()
            fig.suptitle("Rough zero order phase correction")
            fig.tight_layout()
            plt.show()
            plt.close(fig)

    else:
        zero_order_rough = None

    if data_not_reconnable:
        init_recon = spatial_resize(
            epti_rec_mean.moveaxis(-1, 0),
            im_size_est,
            method="poly", order=3,
            mag_phase = True,
            preserve_dc_position=True
        ).moveaxis(0, -1)
        init_recon = init_recon.to(device)
    else:
        init_recon = init_recon_src.to(device)

    # final preparations
    Nt_expect = times[tslc].shape[0]
    Npe_expect = ksp_tar.shape[-1]
    Ncoeff_expect = 16 # (cfg.sh_fit_order + 1) ** 2
    tt_rec = None
    phase = None
    phase_sh = None
    coeffs_festive = None

    if cfg.fit_mlp_per_pe:
        logger.info(f"Fitting MLP per interleave.")
        coeffs_festive = torch.zeros((Nt_expect, Npe_expect, Ncoeff_expect), dtype=torch.float32)
        for i in range(Npe_expect):
            logger.info(f"---------- Fitting MLP for PE {i+1}/{Npe_expect} ------")
            pslc = slice(i, i + 1)
            pipeline = FestivePipeline(
                ksp_src=ksp_src[:, :, rp_slc, tslc, pslc].clone(),
                ksp_tar=ksp_tar[:, :, rp_slc, tslc, pslc].clone(),
                trj_tar=trj_tar[rp_slc, tslc, pslc].clone(),
                times_tar=times[tslc, pslc].clone(),
                grad_tar=grad_feat[tslc, pslc].clone(),
                slew_tar=slew[tslc, pslc].clone(),
                mps=mps.clone().to(device),
                coords=coords.clone().to(device),
                slcpos_train=z_pos_train.clone(),
                festive_kernel=festive_kernel.clone(),
                init_recon=init_recon.clone(),
                train_weights=train_weights[:, rp_slc, tslc, pslc].clone(),
                cfg=deepcopy(cfg_est),
                cfg_mdl=deepcopy(cfg_mdl),
                output_path=save_folder / f"core_shot{i}",
            )
            estimation_output = pipeline.run()
            if i == 0:
                tt_phase = torch.from_numpy(np.linspace(0, estimation_output.t_rs.shape[0] - 1, 1000, dtype=int, endpoint=True)).long()
                tt_rec = estimation_output.t_rs[tt_phase].long()
                phase = estimation_output.phase_ests_img[tt_phase, 0, :, :, :]
                phase_sh = estimation_output.phase_ests_sh[tt_phase, 0, :, :, :]
            coeffs_festive[:, i, :] = estimation_output.coeffs_sh[:, 0, :].cpu().clone()

    else:
        logger.info(f"Fitting MLP for all interleaves together.")
        pipeline = FestivePipeline(
            ksp_src=ksp_src[:, :, rp_slc, tslc],
            ksp_tar=ksp_tar[:, :, rp_slc, tslc],
            trj_tar=trj_tar[rp_slc, tslc],
            times_tar=times[tslc],
            grad_tar=grad_feat[tslc],
            slew_tar=slew[tslc],
            mps=mps.to(device),
            coords=coords.to(device),
            slcpos_train=z_pos_train,
            festive_kernel=festive_kernel,
            init_recon=init_recon,
            train_weights=train_weights[:, rp_slc, tslc],
            cfg=cfg_est,
            cfg_mdl=cfg_mdl,
            output_path=save_folder / "core",
        )
        estimation_output = pipeline.run()
        tt_phase = torch.from_numpy(np.linspace(0, estimation_output.t_rs.shape[0] - 1, 1000, dtype=int, endpoint=True)).long()
        tt_rec = estimation_output.t_rs[tt_phase].long()
        phase = estimation_output.phase_ests_img[tt_phase, 0, :, :, :]
        phase_sh = estimation_output.phase_ests_sh[tt_phase, 0, :, :, :]
        coeffs_festive = estimation_output.coeffs_sh

    """
    Plot phase estimations
    """
    # add zero order 
    if cfg.rough_zero_order_correct:
        # NOTE: will not update spatial/temporal decomp saved in core. if want this, need to adjust accordingly.
        coeffs_festive[:, :, 0] = coeffs_festive[:, :, 0].cpu() + zero_order_rough.cpu()

        phase = phase + zero_order_rough[tt_rec, 0, None, None, None].cpu()
        phase_sh = phase_sh + zero_order_rough[tt_rec, 0, None, None, None].cpu()
        
        # Undo ksp_tar phase corr for consistency with following recon part
        ksp_tar[:, :, rp_slc, tslc] = ksp_tar[:, :, rp_slc, tslc] * torch.exp(-1j * zero_order_rough[None, None, None, :, :].to(ksp_tar.device))

        # save 0th order rough for core 
        (save_folder / "core" / "estimates").mkdir(parents=True, exist_ok=True)
        torch.save(
            zero_order_rough.cpu().float(),
            save_folder / "core" / "estimates" / "zero_order_rough.pt",
        )

    # re-apply initEstCoeffs
    if init_est:
        logger.info(f"Re-combining initial estimate to festive coefficients...")
        if cfg.plot:
            plot_spherical_harmonic_coeffs(
                {"NewIter": coeffs_festive[:, 0]}, coords=coords, t=times[tslc][:, 0], dark_mode=False, same_scale=True
            )
            if cfg.save:
                fig = plt.gcf()
                fig.savefig(fig_dir / "coeffs_diff.png", dpi=300)
                # plt.close(fig)

        coeffs_festive = coeffs_festive + initEstCoeffs[tslc, :, :].to(coeffs_festive.device)

    output = FestiveReconPipelineOutput(coeffs=coeffs_festive.clone(), times=times[tslc].clone())

    if cfg.save:
        logger.info(f"Saving recons...")
        cfg.to_yaml(save_folder / "config.yaml")
        torch.save(dict(coeffs=coeffs_festive, times=times[tslc]), save_folder / "coeffs.pt")
        logger.info(f"Saved sh coeffs to {save_folder / 'coeffs.pt'}")
        logger.remove(logger_sink)

    if cfg.plot:
        phase_dict = {"Festive": phase, "FestiveSH": phase_sh}
        coeff_dict = {"Festive": coeffs_festive[:, 0]}
        if init_est:
            coeff_dict["FestiveInit"] = initEstCoeffs[tslc, 0]
        mask = mps.norm(dim=0).abs() > 1e-5
        
        # View phases in image domain
        if skopeCoeffs is not None:
            logger.info("Comparing to skope.")
            coeffs_ = skopeCoeffs.clone()[tt_rec, 0, :]
            N = coeffs_.shape[0]
            DSHT = DiscreteSphericalHarmonicTransform(
                coords.to(device),
                ndim=3,
                default_mask=mask,
                lambda_reg=1e-15,
                subsample_factor=1,
                sh_order=3,
            )
            phase_gt = torch.zeros((N, *im_size_est, Nslc), dtype=torch.float32)
            iterator, Niterator = batch_iterator(N, 100, return_len=True)
            for iL, iR in tqdm(iterator, total=Niterator, desc="SH fit calculations", leave=False):
                phase_gt[iL:iR] = DSHT.adjoint(coeffs_[iL:iR].to(device).float()).cpu() * mask.cpu()

            def nrmse(x, y):
                return (x - y).norm() / y.norm()

            logger.info(f"NRMSE with gt:      {nrmse(phase, phase_gt)}")
            logger.info(f"NRMSE SH with gt:   {nrmse(phase_sh, phase_gt)}")

            phase_dict["Skope"] = phase_gt
            coeff_dict["Skope"] = skopeCoeffs.clone()[tslc, 0]

        for p in phase_dict.keys():
            # remove first point and mask
            phase_dict[p] = phase_dict[p] - phase_dict[p][0:1]
            phase_dict[p] = phase_dict[p] * mask.cpu()

        viewer_dict["EddyPhase"] = cv(
            phase_dict,
            list("txyz"),
            config_path=PYEYES_DIR / "festgre_festive" / "freal-config.yaml",
        )
        plot_spherical_harmonic_coeffs(
            coeff_dict, coords=coords, t=times[tslc][:, 0], dark_mode=False, same_scale=True
        )
        if cfg.save:
            fig = plt.gcf()
            fig.savefig(fig_dir / "coeffs.png", dpi=300)

        if cfg.save_phase_gif:
            # only save 5 slc
            slc_inds = np.linspace(0, Nslc - 1, min(5, Nslc), dtype=int)
            if skopeCoeffs is not None:
                phase1 = phase_sh.float().cpu().numpy()[..., slc_inds]
                phase2 = phase_gt.float().cpu().numpy()[..., slc_inds]
                title1 = "FESTiVE SH Fit"
                title2 = "Skope SH"
            else:
                phase1 = phase.cpu().numpy()[..., slc_inds]
                phase2 = phase_sh.cpu().numpy()[..., slc_inds]
                title1 = "FESTiVE"
                title2 = "FESTiVE SH Fit"
            plot_contour_phasemaps(
                phase1=phase1,
                phase2=phase2,
                mask=((mps.norm(dim=0).abs() > 0).float()).cpu().numpy()[..., slc_inds],
                trj=trj[:, 0, :2].cpu().numpy(),
                t=times.cpu().numpy(),
                tt_inds=tt_rec.cpu().numpy(),
                title1=title1,
                title2=title2,
                out_path=str(fig_dir / "phase_maps.gif"),
                time_stride=cfg.phase_gif_time_stride,
                contour_levels=64,
                phase_max=np.pi / 2,
                dpi=100,
            )
            logger.info(f"Saved phase gif to {fig_dir / 'phase_maps.gif'}")

        """
        Final Highres recons
        """
        if cfg.recon and (not data_not_reconnable):
            if cfg.Ncoil_recon is not None:
                Nc = cfg.Ncoil_recon
            else:
                Nc = mps.shape[0]

            ksp_rec_tar = ksp_orig[:Nc, :, tslc, :].clone()

            dcf_rec = dcf[tslc].float().clone()
            times_rec = times[tslc].float().clone()
            trj_rec = trj_orig[tslc, :, :2].float().clone()
            grad_rec = grad[tslc, ..., :tar_ndim].float().clone()
            recon_uncorr = torch.zeros((*im_size_rec, Nslc), dtype=torch.complex64, device=device)
            recon_festive = torch.zeros((*im_size_rec, Nslc), dtype=torch.complex64, device=device)
            if skopeCoeffs is not None:
                recon_skope = torch.zeros((*im_size_rec, Nslc), dtype=torch.complex64, device=device)

            imperf_cfg = ImperfParams(
                encoding_type=EncodingType.HOFFT,
                enable_coco=cfg.correct_coco and remove_coco_src_data,
                correct_coco_asym_dev=cfg.correct_coco_asym_dev,
                enable_b0=True,
                enable_kspha=True,
                L=cfg.L_hofft_recon,
            )
            rec_cfg = ReconParams(
                recon_type=ReconType.CG,
                max_iter=12,
                lamda=1e-3,
                max_eigen='rough',
            )
            for i in tqdm(range(Nslc), desc="kspha recons", leave=False):
                mps_ = mps_recon[:Nc, ..., i].to(device)

                # Eddy uncorrected
                imperf_cfg.enable_kspha = False
                recon_uncorr[..., i] = imperf_recon_wrapper(
                    header,
                    ksp_rec_tar[:, i].clone().to(device),
                    mps_.clone(),
                    trj_rec.clone().to(device),
                    dcf_rec.clone().to(device),
                    coords=coords_recon[:, :, i].clone().to(device),
                    grad=grad_rec.clone().to(device),
                    times=times_rec.clone().to(device),
                    b0=b0_recon[:, :, i].clone().to(device),
                    kspha=None,
                    cfg=deepcopy(imperf_cfg),
                    rec_cfg=deepcopy(rec_cfg),
                    fov_shifts=cfg.fov_shifts,
                )
                # Festive
                imperf_cfg.enable_kspha = True
                recon_festive[..., i] = imperf_recon_wrapper(
                    header,
                    ksp_rec_tar[:, i].clone().to(device),
                    mps_.clone(),
                    trj_rec.clone().to(device),
                    dcf_rec.clone().to(device),
                    coords=coords_recon[:, :, i].clone().to(device),
                    grad=grad_rec.clone().to(device),
                    times=times_rec.clone().to(device),
                    b0=b0_recon[:, :, i].clone().to(device),
                    kspha=coeffs_festive.clone().to(device),
                    cfg=deepcopy(imperf_cfg),
                    rec_cfg=deepcopy(rec_cfg),
                    fov_shifts=cfg.fov_shifts,
                )
                # Skope
                if skopeCoeffs is not None:
                    imperf_cfg.enable_kspha = True
                    recon_skope[..., i] = imperf_recon_wrapper(
                        header,
                        ksp_rec_tar[:, i].clone().to(device),
                        mps_.clone(),
                        trj_rec.clone().to(device),
                        dcf_rec.clone().to(device),
                        coords=coords_recon[:, :, i].clone().to(device),
                        grad=grad_rec.clone().to(device),
                        times=times_rec.clone().to(device),
                        b0=b0_recon[:, :, i].clone().to(device),
                        kspha=skopeCoeffs.clone().to(device),
                        cfg=deepcopy(imperf_cfg),
                        rec_cfg=deepcopy(rec_cfg),
                        fov_shifts=cfg.fov_shifts,
                    )

            recon_dict = {}
            recon_dict["Uncorr"] = recon_uncorr / recon_uncorr.abs().max()
            recon_dict["Festive"] = recon_festive / recon_festive.abs().max()
            if skopeCoeffs is not None:
                recon_dict["Skope"] = recon_skope / recon_skope.abs().max()
            img_viewer = cv(recon_dict, list("xyz"))

            # export as html
            if cfg.save:
                img_viewer.html_export_path = str(fig_dir / "recons.html")
                img_viewer.html_export_page_name = "FestiveRecons"
                img_viewer._export_html(None)
            
            viewer_dict["HighResRecons"] = img_viewer

        if cfg.show_plots:
            
            logger.info("Plotting coefficients...")
            plt.show()
            logger.info("Launching Image Viewers...")
            launch_viewers(viewer_dict)

    return output
