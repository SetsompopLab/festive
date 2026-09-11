"""
Recon target from a festive acquisition.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, Any
from math import ceil

import torch
import yaml
from jaxtyping import Complex, Float
from loguru import logger
from tqdm import tqdm

from ..utils import cleanup_device
from ..dataloader.coordinates import orient_image_inplane, orient_image_shifts
from ..data_processing.coco import get_coco_phase_axial
from ..dataloader.coordinates import get_imaging_coordinates
from ..dataloader.psdconfig import PSDHeaderFestive, ScanPlane, load_header, MriVendor
from ..yaml import yaml_deserialize_object, yaml_serialize_object
from ..recon.coils import compress_coils
from ..recon.linops import batching_params
from ..recon.higher_order import ImperfParams, ReconParams, imperf_recon_wrapper

from .src_recon import SourceReconPipelineConfig, source_recon_pipeline
from .rfspike import get_rf_spike_mask
from .festive_recon import FestiveReconPipelineOutput


@dataclass
class TargetReconPipelineConfig:
    save: bool = True
    recon_name: str = "recon"

    # For retrospective undersampling
    Nshot: Optional[int] = None

    # Coil compression
    compress_coils: bool = True
    coil_thresh: Union[int, float] = 0.95
    
    # Rf spike correction
    rf_spike_correction: bool = False
    rf_spike_filter_kwargs: Optional[Dict[str, Any]] = None

    # Apply shifts in image space
    fov_shifts: Optional[Tuple[int, int]] = None # (x, y) shifts in pixels

    # Recon parameters
    imperf_params: ImperfParams = ImperfParams()
    recon_params: ReconParams = ReconParams()

    def to_yaml(self, file_path: Union[str, Path]) -> None:
        """Convenience method to save this config to a YAML file."""
        config_dict = asdict(self)
        config_dict = yaml_serialize_object(config_dict)
        with open(file_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, file_path: Union[str, Path]) -> "TargetReconPipelineConfig":
        """Convenience class method to load config from a YAML file."""
        with open(file_path, "r") as f:
            config_dict = yaml.safe_load(f)
        config_dict = yaml_deserialize_object(config_dict)
        return TargetReconPipelineConfig(**config_dict)


@dataclass
class TargetReconPipelineOutput:
    recon: Complex[torch.Tensor, "X Y Z"]


@dataclass
class ReadoutData:
    ksp: Complex[torch.Tensor, "Coil Z T P"]
    trj: Float[torch.Tensor, "T P d"]
    grad: Float[torch.Tensor, "T P d"]
    times: Float[torch.Tensor, "T P"]
    dcf: Float[torch.Tensor, "T P"]

    def clone(self) -> "ReadoutData":
        return ReadoutData(
            ksp=self.ksp.clone(),
            trj=self.trj.clone(),
            grad=self.grad.clone(),
            times=self.times.clone(),
            dcf=self.dcf.clone(),
        )


def load_target_readout_data(data_folder: Union[str, Path], pslc=None) -> ReadoutData:
    """
    Load target readout data from a festive acquisition.

    Parameters  
    ----------
    data_folder : Union[str, Path]
        Path to the data folder containing the festive acquisition.

    Returns
    -------
    ReadoutData
        All data relevant for data reconstruction.
    """
    if isinstance(data_folder, str):
        data_folder = Path(data_folder)
    ksp = torch.load(data_folder / "target" / "ksp_recon.pt",  weights_only=True, map_location="cpu")
    times = torch.load(data_folder / "target" / "times.pt", weights_only=True, map_location="cpu")
    trjdat = torch.load(data_folder / "target" / "trj.pt", weights_only=True, map_location="cpu")
    out_data = ReadoutData(
        ksp = ksp,
        trj = trjdat["trj"],
        grad = trjdat["grad"],
        times = times,
        dcf = trjdat["dcf"],
    )
    if pslc is not None:
        # index shots
        out_data.ksp = out_data.ksp[..., pslc].clone()
        out_data.trj = out_data.trj[:, pslc, :].clone()
        out_data.grad = out_data.grad[:, pslc, :].clone()
        out_data.dcf = out_data.dcf[:, pslc].clone()
        out_data.times = out_data.times[:, pslc].clone()
    return out_data


def target_recon_pipeline(
    data_folder: Union[str, Path],
    device_idx: int = 1,
    reprocess: bool = False,
    cfg: Union[str, Path, TargetReconPipelineConfig] = TargetReconPipelineConfig(),
    readout_data: Optional[ReadoutData] = None,
    b0: Optional[torch.Tensor] = None,
    mps: Optional[torch.Tensor] = None,
    festive_output: Optional[FestiveReconPipelineOutput] = None,
):
    """
    Recon target from a festive acquisition.

    Parameters
    ----------
    data_folder : Union[str, Path]
        Path to the root scan folder containing the festive acquisition extracted from `extract_festive_archive`.
    device_idx : int
        Device index to use for the reconstruction.
    reprocess : bool
        Whether to re-run the reconstruction, even if it already exists.
    cfg : Union[str, Path, TargetReconPipelineConfig]
        Configuration for the reconstruction. See `TargetReconPipelineConfig` for more details.
    readout_data : Optional[ReadoutData]
        Readout data to use for the reconstruction. If not provided, will be loaded from the data folder.
        Providing can help prevent re-loading the data from disk for comparing different reconstructions on the same data.
    b0 : Optional[torch.Tensor]
        B0 map to use for the reconstruction. If not provided, will be loaded from the source reconstruction, if it exists.
    mps : Optional[torch.Tensor]
        Sensitivity maps to use for the reconstruction. If not provided, will be loaded from the source reconstruction, if it exists.
    
    Returns
    -------
    TargetReconPipelineOutput
        Reconstructed target data.
    """
    device = torch.device(device_idx)

    if isinstance(data_folder, str):
        data_folder = Path(data_folder).resolve()
    if isinstance(cfg, (str, Path)):
        cfg_path = Path(cfg).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file {cfg_path} does not exist.")
        cfg = TargetReconPipelineConfig.from_yaml(cfg_path)

    main_folder = data_folder / "target"
    recon_folder = main_folder / "recon"
    if not recon_folder.exists() and cfg.save:
        recon_folder.mkdir(parents=True)
    recon_name = f"{cfg.recon_name}.pt"

    if (not reprocess) and (recon_folder / recon_name).exists():
        logger.info(f"Found completed recons, returning...")
        rec_data = torch.load(recon_folder / recon_name, weights_only=True, map_location=device)
        out = TargetReconPipelineOutput(recon=rec_data["recon"])
        return out

    # logger
    if cfg.save:
        logger_file = recon_folder / "recon.log"
        if logger_file.exists():
            logger_file.unlink()
        logger_sink = logger.add(
            logger_file, level="INFO", rotation="10 MB", backtrace=True, diagnose=True
        )

    """
    Recon pipeline
    """
    header = load_header(data_folder / "header.yaml")
    assert isinstance(header, PSDHeaderFestive), f"Expected header to be of type PSDHeaderFestive, got {type(header)}"
    with open(data_folder / "target" / "trj_metadata.yaml", "r") as f:
        trj_metadata = yaml.safe_load(f)
    im_size = (trj_metadata["Nx"], trj_metadata["Ny"])
    tar_ndim = trj_metadata["ndim"]
    fov = header.coord.fov # list in [mm]

    """
    Unpack data
    """
    if readout_data is None:
        readout_data = load_target_readout_data(data_folder)
    ksp = readout_data.ksp
    trj = readout_data.trj
    grad = readout_data.grad
    dcf = readout_data.dcf
    times = readout_data.times

    ksp = ksp / ksp.abs().max()
    Nslc = ksp.shape[1]

    # Setup configs
    imperf_params = deepcopy(cfg.imperf_params)
    recon_params = deepcopy(cfg.recon_params)

    # coco compensation if axial, otherwise get spatial/temporals
    if imperf_params.enable_coco and (header.plane == ScanPlane.AXIAL.value) and tar_ndim == 2:
        logger.info(f"Correcting axial coco phase...")
        coco_phase = get_coco_phase_axial(grad / 100, header=header, correct_asym_dev=imperf_params.correct_coco_asym_dev) # [G/cm] -> [T/m]
        ksp = ksp * coco_phase[None, :, :, :]
        imperf_params.enable_coco = False # disable after already completed
    elif imperf_params.enable_coco and (tar_ndim == 3 or not header.plane == ScanPlane.AXIAL.value):
        logger.info(f"Got tar ndim={tar_ndim} and plane={header.plane}, so will use coco compensation as phis/alphas in recon.")


    # For retrospectively reconstructing with reduced number of shots.
    Nshot_curr = dcf.shape[-1]
    if cfg.Nshot is not None:
        Nshot = cfg.Nshot
        assert (Nshot_curr % Nshot == 0), f"Current number of shots {Nshot_curr} is not divisible by {Nshot}."
    else:
        Nshot = Nshot_curr
    pe_slc = slice(0, Nshot_curr, Nshot_curr // Nshot)
    ksp = ksp[..., pe_slc]
    trj = trj[:, pe_slc, :]
    grad = grad[:, pe_slc, :]
    dcf = dcf[:, pe_slc]
    times = times[:, pe_slc]

    # fix z-dimension phase for SMS or otherwise
    if tar_ndim == 3:
        logger.info(f"Removing slice phase for 2D acquisition.")
        slcpos = torch.tensor(header.coord.slcpos).to(trj.device).to(trj.dtype)
        trj_z_phase = torch.exp(1j * 2 * torch.pi * trj[..., 2][None,] / fov[2] * slcpos[:, None, None])
        if header.vendor.lower() == MriVendor.SIEMENS.value.lower():
            trj_z_phase = trj_z_phase.conj()
        ksp = ksp * trj_z_phase[None,]
        trj = trj[..., :2]

    # shift FOV
    if cfg.fov_shifts is not None:
        fov_shifts = orient_image_shifts(cfg.fov_shifts, header)
        if abs(fov_shifts[0]) > 0:
            ksp = ksp * torch.exp(-1j * 2 * torch.pi * fov_shifts[0] / fov[0] * trj[..., 0])[None, None,].to(ksp.device)
        if abs(fov_shifts[1]) > 0:
            ksp = ksp * torch.exp(-1j * 2 * torch.pi * fov_shifts[1] / fov[1] * trj[..., 1])[None, None,].to(ksp.device)

    # to device.
    trj = trj.to(device)
    grad = grad.to(device)
    dcf = dcf.to(device)
    times = times.to(device)

    # image coordinates
    coords = get_imaging_coordinates(header, im_size, fov_shifts=cfg.fov_shifts)

    # B0 and sensitivity maps. Defaults to get from folder, but can also be manually supplied
    if (b0 is None) or (mps is None):
        if (data_folder / "source").exists():
            ref_data = source_recon_pipeline(
                data_folder=data_folder,
                device_idx=device_idx,
                reprocess=False,
                cfg=SourceReconPipelineConfig(return_coil_img_recons=False, plot=False),
            )
            if b0 is None and imperf_params.enable_b0:
                b0 = ref_data.b0_tar
            if mps is None:
                mps = ref_data.mps_tar
        else:
            if mps is None:
                logger.warning("Mps not supplied, setting all to 1 for coil combine recon")
                mps = torch.ones((ksp.shape[0], *im_size, Nslc), dtype=torch.complex64)

    if mps.shape[1:3] != im_size:
        raise ValueError(f"Mps in-plane shape {mps.shape[1:3]} does not match image size {im_size}")
    if b0 is not None and b0.shape != mps.shape[1:]:
        raise ValueError(f"B0 shape {b0.shape} does not match sens mps shape {mps.shape[1:]}")
    elif b0 is None:
        imperf_params.enable_b0 = False

    # compress coils
    if cfg.compress_coils:
        comp_zslc = slice(0, Nslc, int(ceil(Nslc / 10)))
        comp_tslc = slice(0, ksp.shape[2], int(ceil(ksp.shape[2] / 1000)))
        _, ksp, mps = compress_coils(ksp[:, comp_zslc, comp_tslc, :].to(device), cfg.coil_thresh, ksp, mps)

    # RF spike correction
    if cfg.rf_spike_correction:
        rf_spike_kwargs = dict(
            freq_ranges = None,
            height_factor = 1.5,
        )
        if cfg.rf_spike_filter_kwargs is not None:
            rf_spike_kwargs.update(cfg.rf_spike_filter_kwargs)
        rf_spike_mask = get_rf_spike_mask(
            ksp, trj.to(device), grad[..., :2].to(device), header.dt, device,
            verbose = False, debug = False,
            rf_spike_filter_kwargs = rf_spike_kwargs,
        ).cpu()
        cleanup_device(device)
        ksp = ksp * rf_spike_mask.to(ksp.device)[None,]
        rf_spike_pct = (rf_spike_mask.numel()  - rf_spike_mask.sum()) / rf_spike_mask.numel() * 100
        logger.info(f"Applied RF spiking correction, {rf_spike_pct:.2f}% of data masked")

    # Handle Readout coeffs
    if festive_output is not None:
        coeffs_readout = festive_output.coeffs  # (Nt, Npe, S)
        assert (
            coeffs_readout.shape[:-1] == dcf.shape
        ), f"coeffs are shape {coeffs_readout.shape} but trj shape is {dcf.shape}"
        logger.info(f"Using provided readout coefficients.")
    else:
        coeffs_readout = None
        imperf_params.enable_kspha = False

    # check inds to recon (where acquired signal is non-zero)
    rec_inds = torch.where(mps.abs().reshape(-1, mps.shape[-1]).sum(dim=0) > 1e-5)[0]
    Nrec = rec_inds.shape[0]
    
    bparams = batching_params(coil_batch_size=mps.shape[0], field_batch_size=imperf_params.L)
    recon = torch.zeros((*im_size, Nslc), dtype=torch.complex64, device = device)
    for i in tqdm(rec_inds, total=Nrec, desc="Slice recons", leave=True):
        recon[..., i] = imperf_recon_wrapper(
            header,
            ksp=ksp[:, i].clone().to(device),
            mps=mps[..., i],
            trj=trj.clone(),
            dcf=dcf.clone(),
            coords=coords[:, :, i].clone(),
            grad=grad.clone(),
            times=times.clone(),
            b0=b0[:, :, i].clone() if (b0 is not None and imperf_params.enable_b0) else None,
            kspha=coeffs_readout.clone() if coeffs_readout is not None else None,
            cfg=deepcopy(imperf_params),
            rec_cfg=deepcopy(recon_params),
            bparams=bparams,
            fov_shifts=cfg.fov_shifts,
        )
        torch.cuda.synchronize(device)
    recon = recon.cpu()
    cleanup_device(device)

    # orient image inplane
    recon = orient_image_inplane(recon, header)

    # save / show
    if cfg.save:
        # save config using the robust saver
        logger.info(f"Saving recons...")
        cfg.to_yaml(recon_folder / "config.yaml")
        torch.save(dict(recon=recon), recon_folder / recon_name)
        logger.info(f"Saved recons to {recon_folder / recon_name}")
        logger.remove(logger_sink)

    return TargetReconPipelineOutput(recon=recon)
