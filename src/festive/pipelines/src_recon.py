from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Union, Tuple, List

import torch
import yaml
from jaxtyping import Complex, Float
from loguru import logger
from einops import einsum
from scipy.stats import linregress

from mr_util.utils import spatial_resize
from mr_util.unwrap import torch_unwrap_1d

from .. import PYEYES_DIR
from ..utils import cleanup_device
from ..data_processing.b0 import get_b0_map
from ..data_processing.coco import get_coco_phase_axial, form_coco_spatials, form_coco_temporals
from ..data_processing.epi import setup_epi_timings
from ..dataloader.coordinates import get_imaging_coordinates, orient_image_inplane, orient_image_shifts
from ..data_processing.epti import (
    EPTI_GRAPPA_Params,
    extract_epti_eddy_currents,
    get_coil_sensitivites,
    get_t2s_map,
    reconstruct_epti_2d,
    temporal_denoise_moving_average,
)
from ..recon.field import cleanup_alpha_phis

from ..dataloader.psdconfig import PSDHeaderFestive, ScanPlane, load_header
from ..yaml import yaml_deserialize_object, yaml_serialize_object

@dataclass
class SourceReconPipelineConfig:
    plot: bool = True  # Whether to plot the results
    save: bool = False  # Whether to save the results in the data folder
    verbose: bool = False  # Whether to print verbose output
    return_coil_img_recons: bool = False  # Whether to return the coil images in the output (takes a lot of space)
    save_folder: Optional[Path] = None  # default is "src / recon"
    correct_coco: bool = True  # Correct concomitant fields that might be present (Axial scans only for now)
    correct_coco_asym_dev: bool = True  # Whether to correct for asymmetric deviation from vendor correct
    avg_len: int = 3  # Length of the moving average filter for temporal denoising
    ksp_delay_comp: bool = True  # Whether to use odd/even 0/1st order kspace delay correction
    image_eddy_correct: bool = True  # Whether to correct for odd/even eddy currents in the image reconstruction
    dp_enable: bool = True  # Enable dual polarity averaging if 2 polarities collected
    correct_eddy_residual: bool = True  # Whether to correct for residual eddy currents after the initial reconstruction
    fid_cal_enable: bool = True  # Whether to use the FID calibration data for eddy current correction
    slice_batch_size: int = 10  # for processing many slices
    fov_shifts: Optional[Tuple[int, int]] = None # (x, y) in-plane shifts in mm
    # B0 estimation parameters
    b0_args: dict = field(
        default_factory=lambda: dict(
            use_b0_mag_msk=True,
            b0_mag_msk_thresh=0.1,
            b0_mag_msk_inpaint=True,
            Nte_b0=None,
            b0_median_filter_size=(3, 3, 1),
            b0_gaussian_sigma=0.05,
        )
    )
    b0_fit_offset: int = 0 # Offset in echoes to start fitting B0 from (to avoid early echo eddy effects)
    # Coil estimation args
    mps_fit_3d: bool = False
    mps_fit_3d_pad: int = 0
    mps_crop_thresh: float = 0.95
    mps_time_indices: List[int] = field(default_factory=lambda: [0,])
    mps_fit_at_tar_size: bool = True # For estimating coil sensitivites at full image size for target recon
    mps_tar_size_custom: Optional[Tuple[int, int]] = None # custom target size for mps fitting, if not None, mps_fit_at_tar_size will be ignored
    mps_crop_thresh_tar: Optional[float] = None # default to same as mps_crop_thresh

    # T2* estimation parameters
    t2s_args: dict = field(
        default_factory=lambda: dict(eps=1e-5, mag_thresh=0.02, max_t2s=250)
    )  # ms
    # Eddy current correction parameters
    eddy_odd_even_args: dict = field(
        default_factory=lambda: dict(fit_method="gaussian", mag_thresh=0.1)
    )
    # PI-GRAPPA parameters
    grappa_cfg: dict = field(
        default_factory=lambda: dict(
            enable=True,
            kernel_size=(5, 2),
            lamda_tik=1e-5,
            Nx_calib=35,
            cal_center_only=True,
            denoise_window_len=1,
        )
    )
    # Correct residual eddy currents beyond odd/even phase
    eddy_residual_args: dict = field(
        default_factory=lambda: dict(
            mag_thresh=0.25,
            time_filter_sigma=None,
            remove_mean=False,
            pre_filter_phase=True,
            fit_method="sh",
            sh_fit_order=3,
        )
    )

    def to_yaml(self, file_path: Union[str, Path]) -> None:
        """Convenience method to save this config to a YAML file."""
        config_dict = asdict(self)
        if config_dict.get("save_folder") is not None:
            config_dict["save_folder"] = str(config_dict["save_folder"])
        config_dict = yaml_serialize_object(config_dict)
        with open(file_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, file_path: Union[str, Path]) -> "SourceReconPipelineConfig":
        """Convenience class method to load config from a YAML file."""
        with open(file_path, "r") as f:
            config_dict = yaml.safe_load(f)
        config_dict = yaml_deserialize_object(config_dict)
        if config_dict.get("save_folder") is not None:
            config_dict["save_folder"] = Path(config_dict["save_folder"])
        return SourceReconPipelineConfig(**config_dict)

@dataclass
class SourceReconPipelineOutput:
    recons: Complex[torch.Tensor, "T X Y Z"]
    b0: Float[torch.Tensor, "X Y Z"]
    t2s: Float[torch.Tensor, "X Y Z"]
    mps: Float[torch.Tensor, "C X Y Z"]
    TEs: Float[torch.Tensor, "T"]
    # B0 and sense maps at target image size for target recon
    b0_tar: Float[torch.Tensor, "X Y Z"]
    mps_tar: Float[torch.Tensor, "C X Y Z"]
    # Raw coil images which are used for kernel source data generation
    coil_imgs: Optional[Complex[torch.Tensor, "T C X Y Z"]] = None


def source_recon_pipeline(
    data_folder: Union[str, Path],
    device_idx: int = 0,
    reprocess: bool = False,
    cfg: Union[str, Path, SourceReconPipelineConfig] = SourceReconPipelineConfig(),
) -> SourceReconPipelineOutput:
    """
    Reconstruct multi-slice EPSI source acquisition.
    """

    # Prep
    if isinstance(data_folder, str):
        data_folder = Path(data_folder).resolve()
    if isinstance(cfg, (str, Path)):
        cfg_path = Path(cfg).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file {cfg_path} does not exist.")
        cfg = SourceReconPipelineConfig.from_yaml(cfg_path)
    device = torch.device(device_idx)
    verbose = cfg.verbose
    src_folder = data_folder / "source"
    if not src_folder.exists():
        raise FileNotFoundError(f"Source folder {src_folder} does not exist.")
    if cfg.save_folder is None:
        cfg.save_folder = src_folder / "recon"
    cfg.save_folder = Path(cfg.save_folder).resolve()
    if cfg.save:
        cfg.save_folder.mkdir(parents=True, exist_ok=True)

    # return data if it already exists
    if (not reprocess) and (cfg.save_folder / "recons.pt").exists():
        if cfg.return_coil_img_recons and not (cfg.save_folder / "coil_imgs.pt").exists():
            logger.warning(
                f"Coil images not found in {cfg.save_folder}, but requested to be returned. Re-running reconstruction."
            )
        else:
            if verbose:
                logger.success(f"Found completed EPTI reconstruction, returning...")
            data = torch.load(cfg.save_folder / "recons.pt", weights_only=True, map_location=device)
            if cfg.return_coil_img_recons:
                coil_imgs = torch.load(
                    cfg.save_folder / "coil_imgs.pt", weights_only=True, map_location=device
                )
            else:
                coil_imgs = None
            return SourceReconPipelineOutput(
                recons=data["recons"],
                b0=data["B0"],
                t2s=data["t2s"],
                mps=data["mps"],
                TEs=data["TEs"],
                b0_tar=data["B0_tar"],
                mps_tar=data["mps_tar"],
                coil_imgs=coil_imgs,
            )

    if cfg.plot:
        from pyeyes import ComparativeViewer as cv
        from pyeyes import launch_viewers

        image_viewers = {}

    # logger
    if cfg.save:
        logger_file = cfg.save_folder / "recon.log"
        if logger_file.exists():
            logger_file.unlink()
        logger_sink = logger.add(
            cfg.save_folder / "recon.log",
            level="INFO",
            rotation="10 MB",
            backtrace=True,
            diagnose=True,
        )

    """
    Source EPSI recon pipeline
    """
    header = load_header(data_folder / "header.yaml")
    assert isinstance(header, PSDHeaderFestive), f"Expected header to be of type PSDHeaderFestive, got {type(header)}"

    src_meta = yaml.safe_load((src_folder / "trj_metadata.yaml").read_text())
    Nx = int(src_meta["Nx"])
    Ny = int(src_meta["Ny"])
    Nx_tar = int(src_meta["Nx_tar"])
    Ny_tar = int(src_meta["Ny_tar"])
    dt = src_meta["dt"]
    src_pols = src_meta["src_pols"]
    fov_x = src_meta["fov_x"]
    fov_y = src_meta["fov_y"]

    ksp = torch.load(src_folder / "ksp.pt", weights_only=True, map_location="cpu").cfloat()
    times = torch.load(src_folder / "times.pt", weights_only=True, map_location=device).float()
    trj_data = torch.load(src_folder / "trj.pt", weights_only=True, map_location="cpu")
    ky_inds = torch.load(src_folder / "ky_inds.pt", weights_only=True, map_location=device).int()
    trj = trj_data["trj"].to(device).float()
    grad = trj_data["grad"].to(device).float()
    dcf = trj_data["dcf"].to(device).float()
    del trj_data
    dcf = torch.concatenate([dcf, torch.zeros(trj.shape[0] - dcf.shape[0], device=device)], dim=0)

    # Adjust kspace scaling to max value of 1
    ksp = ksp / ksp.abs().max()

    """
    Trajectory Information
    """
    # trim time down to same length as trj (in case ADC is longer)
    if ksp.shape[2] > trj.shape[0]:
        ksp = ksp[:, :, :trj.shape[0]]
        times = times[:trj.shape[0]]

    ksp = ksp.permute(2, 3, 0, 1, 4)  # Nt Npe Nc Nz Npol

    # add ky
    kymax = (Ny - 1) / 2
    ky_coords = ky_inds.float() - kymax
    def expand_wav(x):
        x = torch.repeat_interleave(x[:, None], len(ky_inds), axis=1)
        x[..., 1] *= (ky_coords / kymax)[None, :]
        return x
    trj = expand_wav(trj)
    grad = expand_wav(grad)
    Ry = int(header.op.src_ry)

    # shift imaging fov for convenience
    if cfg.fov_shifts is not None:
        fov_shifts = orient_image_shifts(cfg.fov_shifts, header)
        if abs(fov_shifts[0]) > 0:
            ksp = ksp * torch.exp(-1j * 2 * torch.pi * fov_shifts[0] / fov_x * trj[:, :, 0])[:, :, None, None, None].to(ksp.device)
        if abs(fov_shifts[1]) > 0:
            ksp = ksp * torch.exp(-1j * 2 * torch.pi * fov_shifts[1] / fov_y * trj[:, :, 1])[:, :, None, None, None].to(ksp.device)

    # correct coco
    correct_coco_general = False
    if cfg.correct_coco:
        if not (header.plane == ScanPlane.AXIAL.value):
            """
            Approximate coco correction by removing a per-slice bias in time/phase-encode dimensions, 
            then fitting a higher-order phase correction term per slice / echo assumed to be the same across phase encodes.
            """
            if verbose:
                logger.info(f"Detected non-axial acq in plane: {header.plane}. Removing coco bias per slice and will apply higher order phase compensation to reconned echoes.")
            correct_coco_general = True

            # expand with logical readout polarity dimension
            grad_dp = grad.clone()[:, :, None, :].repeat_interleave(ksp.shape[-1], dim=2)
            grad_dp[:, :, :, 0] *= torch.tensor(src_pols, device=grad_dp.device, dtype=grad_dp.dtype)[None,None,]

            # only correct on the relevant time slice where we will actually use the acquired kspace
            coco_npad = 4 # add slight padding for delay compensation
            l_bg, l_end, _, _, _ = setup_epi_timings(dcf.cpu().numpy())
            TE_inds = (l_bg + l_end) // 2 
            coco_start = max(0, l_bg[0].item() - coco_npad)
            coco_end   = min(l_end[-1].item() + coco_npad, ksp.shape[0])
            TE_inds_rel = TE_inds - coco_start
            coco_tslc = slice(coco_start, coco_end)

            # get the general up-to quadratic coco phase in phis/alphas representation
            coords = get_imaging_coordinates(header, (Nx, Ny), fov_shifts=cfg.fov_shifts).cpu()
            coco_phi = form_coco_spatials(coords, header=header, correct_asym_dev=cfg.correct_coco_asym_dev).float().cpu()
            coco_alpha = form_coco_temporals(grad_dp / 100, header, times=times, correct_asym_dev=cfg.correct_coco_asym_dev).float().cpu()

            # restrict temporally to time slice we acquire in (to ignore fitting phase mean correction at pre/postwinders)
            coco_alpha = coco_alpha[:, coco_tslc, :, :]
            coco_phs_tes_orig = None
            if cfg.plot:
                coco_phs_tes_orig = 2 * torch.pi * einsum(coco_alpha[:, TE_inds_rel, :].mean(dim=2), coco_phi, "L T P, L X Y Z -> P T X Y Z")

            # Remove zero components and DC term
            coco_phi, coco_alpha, _, coco_amean = cleanup_alpha_phis(coco_phi, coco_alpha, rescale_phis_alphas=False)

            # Fit DC term on a per-slice basis
            cmean_perslc = coco_phi.mean(dim=(1,2))
            coco_phi = coco_phi - cmean_perslc[:, None, None, :]
            coco_amean_perslc = (coco_alpha[:, :, :, None, :] * cmean_perslc[:, None, None, :, None]).sum(dim=0)
            coco_amean = coco_amean[:, :, None, :] * torch.exp(1j * 2 * torch.pi * coco_amean_perslc)

            if verbose:
                phase_acc = (coco_amean[-1].angle() - coco_amean[0].angle()) / (2 * torch.pi * dt * coco_amean.shape[0])
                logger.info(f"Mean coco phase acc per slice: {phase_acc[:, :, 0].mean(dim=(0,)).cpu().numpy().round(1)} Hz")

            # Remove mean temporal phase from kspace now
            ksp[coco_tslc] = ksp[coco_tslc] * coco_amean[:, :, None, :, :]

            # Now save the coco phase per echo to remove from images later
            coco_alpha_tes = coco_alpha[:, TE_inds_rel, :].mean(dim=2)
            coco_phs_tes = 2 * torch.pi * einsum(coco_alpha_tes, coco_phi, "L T P, L X Y Z -> P T X Y Z")
            if cfg.plot:
                image_viewers["Coco_Phase"] = cv(
                    dict(
                        Raw = orient_image_inplane(coco_phs_tes_orig.cpu(), header),
                        Unbiased = orient_image_inplane(coco_phs_tes.cpu(), header),
                    ),
                    list("ptxyz"),
                    list("xy"),
                )
        else:
            # Simple case: Gz = 0 and z is constant in-plane: All coco phase is spatially non-varying and demodulates k-space
            coco_phase = get_coco_phase_axial(
                grad=grad / 100,
                header=header,
                correct_asym_dev=cfg.correct_coco_asym_dev,
            ).cpu()  # (Nz, Nt, Npe)

            if verbose:
                phase_acc = (coco_phase[:, -1, 0].angle() - coco_phase[:, 0, 0].angle()) / (
                    2 * torch.pi * dt * coco_phase.shape[1]
                )
                logger.info(f"Coco phase acc per slice: {phase_acc.cpu().numpy().round(1)} Hz")

            ksp = ksp * coco_phase.moveaxis(0, -1)[:, :, None, :, None]

    # separate pos / neg and put things back on CPU
    ksp_pos = ksp[..., 0]
    if ksp.shape[-1] == 2 and cfg.dp_enable:
        ksp_neg = ksp[..., 1]
    else:
        ksp_neg = None
    times = times.cpu()
    dcf = dcf.cpu()
    trj = trj.cpu()
    grad = grad.cpu()
    ky_inds = ky_inds.cpu()
    cleanup_device(device)

    """
    Reconstructions
    """
    b0_args = cfg.b0_args
    t2s_args = cfg.t2s_args
    eddy_odd_even_args = cfg.eddy_odd_even_args
    grappa_cfg = cfg.grappa_cfg
    eddy_residual_args = cfg.eddy_residual_args
    cmap_args = dict(
        N_acs=header.op.src_nfs,
        esp_crop_thresh=cfg.mps_crop_thresh,
        maps_time_indices=cfg.mps_time_indices,
        device = device,
        sets_of_maps = 1,
        verbose = cfg.mps_fit_3d,
        fill_mask_holes_2d=True,
        kernel_batch_size_2d = 16,
    )

    shared_rec_args = dict(
        im_size=(Nx, Ny),
        fov=(fov_x * 1e-3, fov_y * 1e-3), # [m]
        Ry=Ry,
        use_delay_comp=cfg.ksp_delay_comp,
        slice_batch_size=cfg.slice_batch_size,
        grappa_cfg=EPTI_GRAPPA_Params(**grappa_cfg),
    )

    img_cart, TEs = reconstruct_epti_2d(
        ksp_pos,
        trj=trj.to(device),
        dcf=dcf.to(device),
        times=times.to(device),
        ky_inds=ky_inds.to(device),
        image_eddy_correct=cfg.image_eddy_correct,
        cmap_args=cmap_args,
        eddy_args=eddy_odd_even_args,
        device=device,
        **shared_rec_args,
    )
    if correct_coco_general:
        img_cart = img_cart * torch.exp(1j * coco_phs_tes[0][:,None].to(img_cart.device))
    ksp_pos = ksp_pos.cpu()
    img_cart = temporal_denoise_moving_average(img_cart, window_len=cfg.avg_len, mag=True)
    cleanup_device(device)

    if ksp_neg is not None and cfg.dp_enable:
        assert src_pols[0] > src_pols[1], "Expected positive polarity to be first in src_pols"
        img_cart_neg = reconstruct_epti_2d(
            ksp_neg,
            neg=True,
            trj=trj.to(device),
            dcf=dcf.to(device),
            times=times.to(device),
            ky_inds=ky_inds.to(device),
            image_eddy_correct=cfg.image_eddy_correct,
            cmap_args=cmap_args,
            eddy_args=eddy_odd_even_args,
            device=device,
            **shared_rec_args,
        )[0]
        img_cart_neg = temporal_denoise_moving_average(
            img_cart_neg, window_len=cfg.avg_len, mag=True
        )
        if correct_coco_general:
            img_cart_neg = img_cart_neg * torch.exp(1j * coco_phs_tes[1][:,None].to(img_cart_neg.device))
        img_cart = (img_cart.to(img_cart_neg.device) + img_cart_neg) / 2
        ksp_neg = ksp_neg.cpu()
        img_cart_neg = img_cart_neg.cpu()
        cleanup_device(device)

    # reconstruct_epti_2d returns TEs as numpy; needed as a tensor below
    if not isinstance(TEs, torch.Tensor):
        TEs = torch.from_numpy(TEs).to(device, dtype=torch.float32)

    if cfg.fid_cal_enable and (src_folder / "ksp_fid.pt").exists():

        if verbose:
            logger.info(f"Using FID calibration data for eddy current correction and re-estimation of b0...")
        fid_ksp = torch.load(src_folder / "ksp_fid.pt", weights_only=True, map_location=device).cfloat() # (C, Z, T)
        fid_times = torch.load(src_folder / "times.pt", weights_only=True, map_location=device).float() # (T, )
        fid_inds = [torch.argmin(torch.abs(fid_times - t)) for t in TEs]
        fid_ksp_clean = fid_ksp[:, :, fid_inds].clone().moveaxis(-1, 0) # (T, C, Z)
        fid_ksp_dirty = (img_cart.sum(dim=(2,3)) / (img_cart.shape[2] * img_cart.shape[3])).to(device).cfloat() # (T, C, Z)

        # normalize the magnitudes 
        fid_clean_scale = fid_ksp_clean.abs().mean(dim=(0,1), keepdim=True)
        fid_dirty_scale = fid_ksp_dirty.abs().mean(dim=(0,1), keepdim=True)
        fid_ksp_clean = fid_ksp_clean / fid_clean_scale
        fid_ksp_dirty = fid_ksp_dirty / fid_dirty_scale

        # correct per slice
        fid_phase_diff_perslice = torch_unwrap_1d((fid_ksp_clean * fid_ksp_dirty.conj()).sum(dim=1).angle())  # (T, Z)
        fid_slopes = []
        for z in range(fid_phase_diff_perslice.shape[1]):
            fid_slope_z = linregress(TEs.cpu().numpy(), fid_phase_diff_perslice[:, z].cpu().numpy())[0].item()
            fid_slopes.append(fid_slope_z / (2 * torch.pi))  # rad/s -> Hz
        if verbose:
            logger.info(f"Estimated FID phase offset per slice: {fid_slopes}Hz")

        wlen = min(5, len(fid_phase_diff_perslice) - 2)
        if wlen % 2 == 0:
            wlen -= 1

        # Plot phase corrs over time per slice, with trend lines
        debug_fid = False
        if debug_fid:
            import matplotlib.pyplot as plt
            import matplotlib   
            matplotlib.use('webagg')
            fid_phase_diff_perslice_smooth = temporal_denoise_moving_average(fid_phase_diff_perslice, window_len=wlen, mag=False)
            fig, ax = plt.subplots(2, 1, figsize=(6, 12))
            for z in range(fid_phase_diff_perslice.shape[1]):
                ax[0].plot(TEs.cpu().numpy(), fid_phase_diff_perslice[:, z].cpu().numpy(), label=f"Slice {z}")
                ax[0].plot(TEs.cpu().numpy(), fid_phase_diff_perslice_smooth[:, z].cpu().numpy(), '--', label=f"Slice {z} (smoothed)")
                # plot magnitudes on plot 1
                ax[1].plot(TEs.cpu().numpy(), fid_ksp_clean[:, :, z].abs().sum(dim=1).cpu().numpy(), label=f"Slice {z} (clean)")
                ax[1].plot(TEs.cpu().numpy(), fid_ksp_dirty[:, :, z].abs().sum(dim=1).cpu().numpy(), '--', label=f"Slice {z} (dirty)")
                
            ax[0].set_xlabel("TE (s)")
            ax[0].set_ylabel("FID phase diff (rad)")
            ax[0].set_title("FID phase difference over time per slice")
            ax[0].legend()
            ax[1].set_xlabel("TE (s)")
            ax[1].set_ylabel("FID magnitude")
            ax[1].set_title("FID magnitude over time per slice")
            ax[1].legend()
            plt.tight_layout()
            plt.show()


        fid_phase_diff_perslice = temporal_denoise_moving_average(fid_phase_diff_perslice, window_len=wlen, mag=False)
        phase_corr = torch.exp(1j * fid_phase_diff_perslice)
        img_cart = img_cart * phase_corr.to(img_cart.device)[:, None, None, None, :]


    # Coil combine SENSE recon
    cleanup_device(device)
    mps = get_coil_sensitivites(
        img_cart, 
        im_size=(Nx, Ny),
        fit_3d=False if cfg.mps_fit_at_tar_size else cfg.mps_fit_3d,
        Npad_3d=cfg.mps_fit_3d_pad,
        **cmap_args,
    )
    recons = torch.sum(img_cart * mps.conj()[None,].to(img_cart.device), dim=1).to(device)

    # Fit B0 and T2* maps
    b0_fit_ofs = max(min(cfg.b0_fit_offset, len(recons) - 3), 0) # need at least 2 echoes
    B0, B0_unfilt = get_b0_map(recons[b0_fit_ofs:], TEs[b0_fit_ofs:], mps, **b0_args)
    t2s = get_t2s_map(recons, TEs, **t2s_args)

    eddy_residual_args.pop("debug", None)
    if cfg.plot:
        eddy_phases, eddy_intermediates = extract_epti_eddy_currents(
            recons, TEs, B0, debug=True, **eddy_residual_args
        )
        eddy_intermediates = {k: orient_image_inplane(v, header) for k, v in eddy_intermediates.items()}
        image_viewers["Eddy_Intermediates"] = cv(
            eddy_intermediates,
            list("txyz"),
            list("xy"),
            config_path=str(PYEYES_DIR / "src-eddy-resid.yaml"),
        )
    else:
        eddy_phases = extract_epti_eddy_currents(recons, TEs, B0, **eddy_residual_args)

    if cfg.correct_eddy_residual:
        img_cart = img_cart * torch.exp(-1j * eddy_phases[:, None, ...].to(img_cart.device))
        recons = recons * torch.exp(-1j * eddy_phases.to(recons.device))

    # get coil sensitivites at full image size for target recon
    tar_im_size = (Nx_tar, Ny_tar)
    if cfg.mps_tar_size_custom is not None:
        tar_im_size = cfg.mps_tar_size_custom
    if cfg.mps_fit_at_tar_size:
        if verbose:
            logger.info(f"Regenerating mps at size {tar_im_size} for target recon...")
        if cfg.mps_crop_thresh_tar is None:
            cfg.mps_crop_thresh_tar = cfg.mps_crop_thresh
        
        cleanup_device(device)
        mps_tar = get_coil_sensitivites(
            img_cart = img_cart,
            im_size = tar_im_size,
            N_acs = header.op.src_nfs,
            esp_crop_thresh = cfg.mps_crop_thresh_tar,
            maps_time_indices = cfg.mps_time_indices,
            device = device,
            sets_of_maps = 1,
            fill_mask_holes_2d=True,
            verbose = verbose,
            fit_3d = cfg.mps_fit_3d,
            Npad_3d = cfg.mps_fit_3d_pad,
        )
        cleanup_device(device)
    else:
        if verbose:
            logger.info(f"Resizing mps to size {tar_im_size} for target recon via spline interp...")
        mps_tar = spatial_resize(mps.clone().moveaxis(-1, 0), tar_im_size, method="poly", order=3, preserve_dc_position=True).moveaxis(0, -1)

    # update b0 to recon size as well
    B0_tar = spatial_resize(B0.clone().moveaxis(-1, 0), tar_im_size, method="poly", order=3, preserve_dc_position=True).moveaxis(0, -1)

    if cfg.save:
        # save config using the robust saver
        if verbose:
            logger.info(f"Saving recons...")
        cfg.to_yaml(cfg.save_folder / "config.yaml")
        # recons
        torch.save(
            dict(
                B0=B0.cpu(),
                B0_tar=B0_tar.cpu(),
                t2s=t2s.cpu(),
                mps=mps.cpu(),
                mps_tar=mps_tar.cpu(),
                recons=recons.cpu(),
                TEs=TEs.cpu(),
            ),
            cfg.save_folder / "recons.pt",
        )
        if cfg.return_coil_img_recons:
            torch.save(img_cart.cpu(), cfg.save_folder / "coil_imgs.pt")
        if verbose:
            logger.info(f"Saved recons to {cfg.save_folder / 'recons.pt'}")
        # remove logger
        logger.remove(logger_sink)

    if cfg.plot:
        if verbose:
            logger.info(f"Launching plot viewers...")
        image_viewers["Recons"] = cv(dict(Recons=orient_image_inplane(recons, header)), list("txyz"), list("xy"))
        image_viewers["B0"] = cv(
            dict(
                B0=orient_image_inplane(B0, header), 
                B0_unfilt=orient_image_inplane(B0_unfilt, header),
            ), list("xyz"),
            config_path=str(PYEYES_DIR / "src-b0.yaml"),
        )
        image_viewers["T2Star"] = cv(
            dict(T2s=orient_image_inplane(t2s, header)), list("xyz"), list("xy"), config_path=str(PYEYES_DIR / "src-t2s.yaml")
        )
        image_viewers["Maps"] = cv(dict(SenseMaps=orient_image_inplane(mps, header)), list("cxyz"), list("xy"))
        launch_viewers(image_viewers)

    return SourceReconPipelineOutput(
        recons=recons,
        b0=B0,
        t2s=t2s,
        mps=mps,
        b0_tar=B0_tar,
        mps_tar=mps_tar,
        TEs=TEs,
        coil_imgs=img_cart if cfg.return_coil_img_recons else None,
    )
