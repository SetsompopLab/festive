from dataclasses import dataclass
import re
from typing import Optional, Tuple, Union, Sequence, Literal
from math import ceil
from loguru import logger
import numpy as np
import torch
from einops import einsum
from jaxtyping import Complex, Float
from enum import Enum

from mr_util.utils import gen_grd, spatial_resize

from .nufft import NUFFT, sigpy_nufft
from .linops import batching_params, linop, sense_linop, encoding_matrix, naive_matvec
from .prox import L1Wav
from .recons import CG_SENSE_recon, FISTA_recon
from .field import alpha_segementation, alpha_phi_svd, cleanup_alpha_phis

from .hofft.als import lstsq_temporal
from .hofft.apod_init import K_alphas_apod_init
from .hofft.model import hofft_params, multi_apod_kern_linop_nobatch

from ..data_processing.coco import form_coco_spatials, form_coco_temporals
from ..dataloader.psdconfig import PSDHeader, ScanPlane
from ..fit.sh.sh import form_spherical_bases
from ..dataloader.coordinates import physical_to_logical_tensor, get_imaging_coordinates

class EncodingType(Enum):
    NUFFT = "nufft"
    HOFFT = "hofft"
    EXPANDED_ENCODING = "expanded_encoding"

class ReconType(Enum):
    CG = "cg"
    L1_FISTA = "l1_fista"


@dataclass
class ImperfParams:
    # Encoding Matrix Type
    encoding_type: EncodingType = EncodingType.HOFFT
    
    # Enable / Disable different types of encodings
    enable_b0: bool = True
    enable_coco: bool = True
    enable_kspha: bool = True

    # coco settings
    correct_coco_asym_dev: bool = True # includes manual adjustment to z0x and z0y terms that vendor hasn't yet corrected for, if they exist
    coco_order: int = 2 # can do 2, 3, or 4

    # Number of segments. Determined with heuristics depending on encoding type.
    L: Optional[int] = None

    # Matrix oversampling factor and kernel sizes for NUFFT / HOFFT
    os_factor: Union[float, Sequence[float]] = 1.25
    kernel_size: Union[int, Sequence[int]] = 3

    # Matrix resizing for NUFFT / HOFFT for speed.
    rs_max_phis_N: Optional[int] = None
    rs_max_alphas_T: Optional[int] = None
    rs_order: int = 3

    # HOFFT-specific Params
    hofft_apods_init: str = "100_alphas_8"

    # NUFFT-specific Params
    nufft_decomp_type: Literal["lstsq", "zero", "svd"] = "lstsq"

    def __post_init__(self):
        # Heuristic config
        if self.encoding_type == EncodingType.HOFFT:
            assert self.rs_max_alphas_T is None, "Can't downsample alphas when using hofft."
        elif self.encoding_type == EncodingType.NUFFT:
            self.rs_max_alphas_T = self.rs_max_alphas_T or 1000
            self.L = self.L or 25
        elif self.encoding_type == EncodingType.EXPANDED_ENCODING:
            self.L = 1
        else:
            raise ValueError(f"Invalid encoding type: {self.encoding_type}")


@dataclass
class ReconParams:
    # Recon Algorithm
    recon_type: ReconType = ReconType.CG
    max_iter: Optional[int] = None  # default for cg or fista below
    lamda: Optional[float] = None  # default for cg or fista below
    max_eigen: Optional[Union[str, float]] = 'rough' # 'rough' for fast power method, None for full power method, or float for exact max eigenvalue

    def __post_init__(self):
        if self.recon_type == ReconType.CG:
            self.max_iter = self.max_iter or 12
            self.lamda = self.lamda or 1e-3
        elif self.recon_type == ReconType.L1_FISTA:
            self.max_iter = self.max_iter or 25
            self.lamda = self.lamda or 2e-3


def form_alpha_phis(
    header: Optional[PSDHeader],
    coords: torch.Tensor,
    grad: torch.Tensor,
    times: torch.Tensor,
    b0: torch.Tensor,
    kpsha: Optional[torch.Tensor] = None,
    kspha_inds: Optional[torch.Tensor] = None,
    cfg: ImperfParams = ImperfParams(),
    rescale_phis_alphas: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create the spatial and temporal bases functions for MRI higher-order imperfection.

    Recon with all higher-order imperfections enabled:
    - Eddy current in spherical harmonics
    - B0
    - concomitant fields

    Parameters
    ----------
    header : PSDHeader
        Header information
    coords : torch.Tensor
        Imaging coordinates, shape (*im_size, 3)
        Required for coco or kspha correction
    grad: torch.Tensor
        Gradients, shape (*trj_size, d), units G/cm
        Required for coco
    times: torch.Tensor
        Time points, shape *trj_size, in seconds
        Required for B0 correction
    b0: torch.Tensor
        B0 field, shape im_size
    kpsha: torch.Tensor
        Spherical harmonics coefficients, shape (*trj_size, Nsph)
    kspha_inds: torch.Tensor
        Indices of spherical harmonics to use
    cfg: ImperfParams
        Imperfection parameters

    Returns
    -------
    phis : torch.Tensor
        (B, *im_size) float
    alphas : torch.Tensor
        (B, *trj_size), float
    phi_mean : torch.Tensor
        (*im_size) complex phase to apply to sensitivty maps; mean phase
    alpha_mean : torch.Tensor
        (*trj_size) complex phase to apply to kspace; mean phase
    """

    # Input validatation
    trj_size = None

    # Build Imperfection
    if cfg.enable_b0:
        assert b0 is not None, "b0 must be provided if using b0"
        assert times is not None, "times must be provided if using b0"
        trj_size = times.shape
    if cfg.enable_coco:
        assert grad is not None, "grad must be provided if using coco"
        assert coords is not None, "coords must be provided if using coco"
        trj_size = grad.shape[:-1]
    if cfg.enable_kspha:
        assert kpsha is not None, "kpsha must be provided if using spherical harmonics"
        assert kspha_inds is not None, "kspha_inds must be provided if using spherical harmonics"
        assert coords is not None, "coords must be provided if using spherical harmonics"
        trj_size = kpsha.shape[:-1]

    Nt = max(trj_size)
    tdim = torch.argmax(torch.tensor(trj_size))

    # Build Imperfection
    alpha_dtype = torch.float32
    if b0 is not None:
        phi_dtype = b0.dtype
    else:
        phi_dtype = torch.float32

    # get coordinates
    im_size = coords.shape[:-1]

    phis = []
    alphas = []
    if cfg.enable_kspha:
        phis_kspha = form_spherical_bases(
            coords[..., 0], coords[..., 1], coords[..., 2], coeff_inds=kspha_inds
        ).moveaxis(-1, 0)  # Nsph, *trj_shape
        alphas_kspha = (
            (kpsha[..., kspha_inds] / (2 * torch.pi)).moveaxis(-1, 0).to(alpha_dtype)
        )  # Nsph, *trj_shape
        phis.extend([p for p in phis_kspha.to(phi_dtype)])
        alphas.extend([a for a in alphas_kspha])

    if cfg.enable_b0 and (b0 is not None) and (b0.abs().sum() > 1e-4):
        alpha_b0 = times.clone()
        T_scale = alpha_b0.max() / Nt
        alpha_b0 = alpha_b0 / T_scale
        phi_b0 = b0 * T_scale
        phis.append(phi_b0.to(phi_dtype))
        alphas.append(alpha_b0.to(alpha_dtype))

    if cfg.enable_coco:
        assert header is not None, "header must be provided if using coco"
        if len(im_size) == 2 and grad.shape[-1] == 2 and header.plane == ScanPlane.AXIAL.value:
            raise ValueError(
                "Don't use coco in imperf decomp; this should be directly corrected on kspace."
            )
        phi_coco = form_coco_spatials(coords, header=header, order=cfg.coco_order, correct_asym_dev=cfg.correct_coco_asym_dev)
        alphas_coco = form_coco_temporals(grad / 100, header, times=times, order=cfg.coco_order, correct_asym_dev=cfg.correct_coco_asym_dev).to(alpha_dtype)
        phis.extend([p for p in phi_coco.to(phi_dtype)])
        alphas.extend([a for a in alphas_coco])

    # Edge case
    if len(phis) == 0:
        return None, None, None, None

    phis = torch.stack(phis, dim=0)  # Nsph, *trj_shape
    alphas = torch.stack(alphas, dim=0)

    phis, alphas, phis_mean, alphas_mean = cleanup_alpha_phis(phis, alphas, rescale_phis_alphas=rescale_phis_alphas)

    return phis, alphas, phis_mean, alphas_mean


def make_nufft_decomp(
    phis: Optional[torch.Tensor],
    alphas: Optional[torch.Tensor],
    cfg: ImperfParams = ImperfParams(),
    addnl_spatio_temporal_funcs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # (Spatial, Temporal)
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create the imperfection decomposition for spatial/temporal imperfections.

    Parameters
    ----------
    phis : torch.Tensor
        (B, *im_size) float
    alphas : torch.Tensor
        (B, *trj_size), float
    cfg: ImperfParams
        Imperfection parameters
    addnl_spatio_temporal_funcs : Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        Additional spatial and temporal functions to add to the decomposition.
    seed : Optional[int] = None
        Random seed for reproducibility.

    Returns
    -------
    spatial_funcs : torch.Tensor
        (L, *im_size) complex
    temporal_funcs : torch.Tensor
        (L, *trj_size)
    """

    if (phis is None or alphas is None) and (addnl_spatio_temporal_funcs is None):
        return None, None, None, None

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    spatial_funcs = None
    temporal_funcs = None
    if len(phis) > 0:
        B = phis.shape[0]
        im_size = phis.shape[1:]
        trj_size = alphas.shape[1:]
        tdim = torch.argmax(torch.tensor(trj_size))

        # Determine downsampled sizes
        if cfg.rs_max_phis_N is None:
            phis_size = im_size
        else:
            phis_size = tuple([min(im_size[d], cfg.rs_max_phis_N) for d in range(len(im_size))])
        
        alphas_size = trj_size
        if cfg.rs_max_alphas_T is not None:
            alphas_size = list(alphas_size)
            alphas_size[tdim] = cfg.rs_max_alphas_T
            alphas_size = tuple(alphas_size)

        # faster resize for SMS
        rs_args = dict(method="poly", order=cfg.rs_order, preserve_dc_position=True)
        if (phis_size[-1] == phis.shape[-1]) and len(phis_size) == 3:
            phis_ds = spatial_resize(phis.moveaxis(-1, 0), phis_size[:-1], **rs_args).moveaxis(0, -1)
        elif phis.shape[1:] != phis_size:
            phis_ds = spatial_resize(phis, phis_size, **rs_args)
        else:
            phis_ds = phis
        alphas_ds = spatial_resize(alphas, alphas_size, **rs_args)

        # Segmentation
        if cfg.nufft_decomp_type == "svd":
            b_ds, h_ds = alpha_phi_svd(
                phis_ds, alphas_ds, L=cfg.L, verbose=False, use_type3=False,
            )
        else:
            b_ds, h_ds = alpha_segementation(
                phis_ds, alphas_ds, L=cfg.L, interp_type=cfg.nufft_decomp_type, verbose=False
            )

        # Resize back up
        if (phis_size[-1] == phis.shape[-1]) and len(phis_size) == 3:
            spatial_funcs = spatial_resize(b_ds.moveaxis(-1, 0), im_size[:-1], **rs_args).moveaxis(0, -1)
        elif phis.shape[1:] != phis_size:
            spatial_funcs = spatial_resize(b_ds, phis_size, **rs_args)
        else:
            spatial_funcs = b_ds
        temporal_funcs = spatial_resize(h_ds, trj_size, **rs_args)

    # for ST-Festive
    if addnl_spatio_temporal_funcs is not None:
        if len(phis) > 0:
            spatial_funcs = addnl_spatio_temporal_funcs[0]
            temporal_funcs = addnl_spatio_temporal_funcs[1]
        else:
            spatial_funcs = torch.cat([spatial_funcs, addnl_spatio_temporal_funcs[0]], dim=0)
            temporal_funcs = torch.cat([temporal_funcs, addnl_spatio_temporal_funcs[1]], dim=0)

    return spatial_funcs, temporal_funcs


def make_hofft_decomp(
    trj: torch.Tensor,
    im_size: Tuple[int, ...],
    dt: float, # ms
    phis: Optional[torch.Tensor] = None,
    alphas: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    cfg: ImperfParams = ImperfParams(),
    is_sms: bool = False,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create the imperfection decomposition for HOFFT.

    Parameters
    ----------
    trj : torch.Tensor
        (*trj_size, d), float
    im_size : Tuple[int, ...]
        Image size
    dt : float
        Dwell time in ms
    phis : torch.Tensor
        (B, *im_size) float
    alphas : torch.Tensor
        (B, *trj_size), float
    cfg: ImperfParams
        Imperfection parameters
    seed : Optional[int] = None
        Random seed for reproducibility.

    Returns
    -------
    weights : torch.Tensor
        NUFFT kernel weights with shape (L, *kern_size, *trj_size)
    apods : torch.Tensor
        Apodization functions with shape (L, *im_size)
    trj_grid : torch.Tensor
        The gridded trajectory with shape (*trj_size, d), gridded to the nearest point on the oversampled grid
    trj_os : float
        The oversampling factor used for gridding the trajectory
    """

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    trj_size = trj.shape[:-1]
    Nt = max(trj_size)
    ndim = len(im_size)

    N = im_size[0]
    os_act = round(cfg.os_factor * (N / 2)) * (2 / N)

    if is_sms:
        if isinstance(cfg.kernel_size, int):
            kern_size = (cfg.kernel_size, cfg.kernel_size, 2) # tends to work well for SMS=2
        else:
            kern_size = tuple(cfg.kernel_size)
        os_sms = 1.0
        h_os = (os_act, os_act, os_sms)
    else:
        if isinstance(cfg.kernel_size, int):
            kern_size = (cfg.kernel_size,) * ndim
        else:
            kern_size = tuple(cfg.kernel_size)
        h_os = os_act

    # Compute gridded trajectory
    if isinstance(h_os, float):
        trj_grid = (trj * os_act).round() / os_act
    else:
        h_os_tensor = torch.tensor(h_os, device=trj.device)
        trj_grid = (einsum(trj, h_os_tensor, "... d, d -> ... d")).round() / h_os_tensor
    
    # check if trj already gridded
    trj_already_gridded = False
    if torch.allclose(trj, trj_grid):
        trj_already_gridded = True
        if verbose:
            logger.info(f"Detected trj already gridded to os={h_os} grid.")
        rs = None
        kdev = None
    else:
        rs = gen_grd(im_size).to(trj.device).moveaxis(-1, 0)
        kdev = (trj - trj_grid).moveaxis(-1, 0)

    if phis is None:
        # edge case: no imperf
        if trj_already_gridded:
            if verbose:
                logger.info("No imperf decomposition needed. Returing trivial weights/apods.")
            weights = torch.ones((1, 1, 1, *trj_size), device=trj.device, dtype=torch.complex64)
            apods = torch.ones((1, *im_size), device=trj.device, dtype=torch.complex64)
            return weights, apods, trj_grid, h_os

        # No higher order imperf case
        phis = rs
        alphas = kdev
        L = phis.shape[0]
    else:
        if not trj_already_gridded:
            phis = torch.cat([phis, rs], dim=0)
            alphas = torch.cat([alphas, kdev], dim=0)
        # Number of segments
        L = cfg.L
        if L is None:
            # Auto-segmentation
            rad_accr = (alphas.reshape(alphas.shape[0], -1).max(dim=-1).values - alphas.reshape(alphas.shape[0], -1).min(dim=-1).values).sum()
            tms = Nt * dt # readout duration in ms
            L = max(3, min(20, int(ceil(rad_accr / tms * 9))))
            if verbose:
                logger.info(f"Using L={L} segments for HOFFT decomposition based on auto-segmentation.")

    # Set up parameters
    hparams = hofft_params(
        kern_size=kern_size,
        os=h_os,
        L=L,
        apods_init=cfg.hofft_apods_init,
        verbose=verbose,
        check_convergence=False,
        rs_max_phis_N=None,
    )

    # Compute decomposition 
    if mask is not None:
        mask = (mask > 1e-5).bool()
        phis = phis * mask[None,]
    
    # Estimate apods at full size due to smoothness problems
    apods_init = hparams.apods_init
    if re.fullmatch(r"\d+_alphas_\d+", apods_init):
        Kh = int(apods_init.split('_')[0])
        num_iter = int(apods_init.split('_')[-1])
    if re.fullmatch(r"\d+_alphas+", apods_init):
        Kh = int(apods_init.split('_')[0])
        num_iter = 20
    apods = K_alphas_apod_init(
        phis, alphas, hparams,
        method = 'minmax',
        apod_init_method = 'seg',
        check_convergence=hparams.check_convergence,
        verbose = hparams.verbose,
        mask = mask,
        num_als_iter = num_iter,
        K = Kh,
    )

    # down-size apods for weight calc
    apods4w = apods.clone()
    if cfg.rs_max_phis_N is not None:
        phis_size = tuple([min(im_size[d], cfg.rs_max_phis_N) for d in range(len(im_size))])
        rs_args = dict(method="poly", order=cfg.rs_order, preserve_dc_position=True)
    
        if (phis_size[-1] == phis.shape[-1]) and len(phis_size) == 3:
            phis = spatial_resize(phis.moveaxis(-1, 0), phis_size[:-1], **rs_args).moveaxis(0, -1)
            apods4w = spatial_resize(apods4w.moveaxis(-1, 0), phis_size[:-1], **rs_args).moveaxis(0, -1)
            if mask is not None:
                mask = spatial_resize(mask.moveaxis(-1, 0), phis_size[:-1], **rs_args).moveaxis(0, -1)

        elif phis.shape[1:] != phis_size:
            phis = spatial_resize(phis, phis_size, **rs_args)
            apods4w = spatial_resize(apods4w, phis_size, **rs_args)
            if mask is not None:
                mask = spatial_resize(mask, phis_size, **rs_args)
    else:
        phis_size = phis.shape[1:]

    if mask is not None:
        apods4w = apods4w * mask[None,]
        phis = phis * mask[None,]

    # Make kernel bases
    rs = gen_grd(phis.shape[1:], device=trj.device)
    kern = gen_grd(kern_size, kern_size, device=trj.device).reshape((-1, phis.ndim - 1)) 
    if isinstance(h_os, float):
        kern = kern / h_os
    else:
        os_tensor = torch.tensor(h_os, device=trj.device)
        kern = kern / os_tensor[None,]
    kern_bases = torch.exp(-2j * np.pi * einsum(kern, rs, 'K D, ... D -> K ...'))

    # Compute weights
    weights = lstsq_temporal(naive_matvec(phis, alphas, mask=mask), kern_bases, apods4w, mask=mask)
    weights = weights.reshape((L, *kern_size, *trj_size))

    return weights, apods, trj_grid, h_os


class linop_st_wrapper(linop):
    def __init__(self, A: linop, tphase: torch.Tensor):
        """
        Adds static kspace phase to a linop A.
        """
        super().__init__(A.ishape, A.oshape)
        self.A = A
        self.tphase = tphase

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.A.forward(img) * self.tphase.conj()
    
    def adjoint(self, ksp: torch.Tensor) -> torch.Tensor:
        return self.A.adjoint(ksp * self.tphase)
    
    def normal(self, img: torch.Tensor) -> torch.Tensor:
        return self.A.normal(img)


def _kspha_linear_fold_correction(
    kspha: Float[torch.Tensor, "Nt Npe S"],
    header: PSDHeader,
    fov_shifts: Optional[Tuple[float, float]],
    ndd: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Float[torch.Tensor, "Nt Npe"]:
    """
    Folding the order-1 (linear) kspha terms directly into `trj` (see callers below)
    implicitly assumes that phase is referenced to physical coordinate r=0, since the
    NUFFT always reconstructs on that unshifted grid. Every other imperfection order
    (B0, coco, order>=2 kspha) instead uses `coords`, which is offset from r=0 by
    fov_shifts (see `get_imaging_coordinates`). Folding into trj without correcting
    for that offset silently drops a spatially-uniform (0th-order) phase term
    `-kspha_lin(t) . shift`, where `shift` is that same fov_shifts-induced offset.

    Returns that missing term, in radians, to be added to kspha_0.

    Note: uses a tiny fixed-size (2, 2) probe grid rather than the caller's actual
    `coords`, because callers may pass a single-slice/already-indexed `coords` whose
    shape can't be matched back up with a fresh `get_imaging_coordinates` call. This
    is valid because the fov_shifts contribution to the coordinate offset is uniform
    across slices (isopos/slcpos are unaffected by fov_shifts and cancel out here).
    """
    if fov_shifts is None or (abs(fov_shifts[0]) < 1e-3 and abs(fov_shifts[1]) < 1e-3):
        return torch.zeros(kspha.shape[:-1], device=device, dtype=dtype)
    shifted = get_imaging_coordinates(header, (2, 2), fov_shifts=fov_shifts)[0, 0, 0]
    unshifted = get_imaging_coordinates(header, (2, 2), fov_shifts=None)[0, 0, 0]
    shift = (unshifted - shifted).to(device=device, dtype=dtype)  # (3,) meters, physical axes
    return -(kspha[..., 1 : 1 + ndd] * shift[None, None, :ndd]).sum(dim=-1)


def imperf_linop(
    header: PSDHeader,
    mps: Complex[torch.Tensor, "C ..."],
    trj: Float[torch.Tensor, "Nt Npe d"],
    dcf: Float[torch.Tensor, "Nt Npe"],
    coords: Optional[Float[torch.Tensor, "... 3"]] = None,
    grad: Optional[Float[torch.Tensor, "Nt Npe 2"]] = None,
    times: Optional[Float[torch.Tensor, "Nt Npe"]] = None,
    b0: Optional[Float[torch.Tensor, "..."]] = None,
    kspha: Optional[Float[torch.Tensor, "Nt Npe S"]] = None,
    cfg: ImperfParams = ImperfParams(),
    bparams: Optional[batching_params] = None,
    nufft: Optional[NUFFT] = None,
    fov_shifts: Optional[Tuple[float, float]] = None,
) -> linop:
    """
    Returns the linop to simulate kspace desired.

    Parameters
    ----------
    header : PSDHeader
        The header information for the acquisition.
    mps : Complex[torch.Tensor, "C X Y [Z]"]
        The coil sensitivity maps
    trj : Float[torch.Tensor, "Nt Npe 2"]
        The trajectory information.
    dcf : Float[torch.Tensor, "Nt Npe"]
        The density compensation function.
    coords : Optional[Float[torch.Tensor, "X Y [Z] 3"]] = None
        The spatial coordinates for the image.
    grad : Optional[Float[torch.Tensor, "Nt Npe 2"]] = None
        The gradient information.
    times : Optional[Float[torch.Tensor, "Nt Npe"]] = None
        The timing information.
    b0 : Optional[Float[torch.Tensor, "X Y [Z]"]] = None
        The b0 image.
    kspha : Optional[Float[torch.Tensor, "Nt Npe S"]] = None
        The spherical harmonics coefficients.
    cfg : ImperfParams = ImperfParams()
        The configuration parameters for the reconstruction.
    rec_cfg : ReconParams = ReconParams()
        The reconstruction parameters.
    bparams : Optional[batching_params] = None
        The batching parameters.
    nufft : Optional[NUFFT] = None
        The NUFFT operator.
    fov_shifts : Optional[Tuple[float, float]] = None
        The same (x, y) fov_shifts in mm used to build `coords` (via
        `get_imaging_coordinates`). Required to correctly fold order-1 kspha into
        `trj` when `coords` is not built at r=0 -- see `_kspha_linear_fold_correction`.
    verbose : bool = False
        Whether to print verbose output.

    Returns
    -------
    linop
        The mr_recon.linops.linop to simulate kspace.
    """

    im_size = mps.shape[1:]
    device = mps.device

    assert cfg.encoding_type in [EncodingType.NUFFT, EncodingType.EXPANDED_ENCODING], "Invalid encoding type for simulated linop."
    
    if nufft is None and cfg.encoding_type == EncodingType.NUFFT:
        assert isinstance(cfg.kernel_size, int), "Kernel size must be an integer for NUFFT."
        assert isinstance(cfg.os_factor, float), "Oversampling factor must be a float for NUFFT."
        nufft = sigpy_nufft(im_size, width=cfg.kernel_size, oversamp=cfg.os_factor)
        nufft.beta = nufft.optimal_beta(torch_dev=device)
    
    if bparams is None:
        bparams = batching_params(
            coil_batch_size=mps.shape[0],
            field_batch_size=cfg.L,
            img_batch_size=1,
        )

    # Device
    mps = mps.to(device)
    trj = trj.to(device)
    dcf = dcf.to(device)
    if coords is not None:
        coords = coords.to(device)
    if times is not None:
        times = times.to(device)
    if grad is not None:
        grad = grad.to(device)
    if b0 is not None:
        b0 = b0.to(device)
    else:
        cfg.enable_b0 = False

    # coeffs details
    if kspha is not None and cfg.enable_kspha:
        kspha = kspha.to(device)
        kspha_0 = kspha[..., 0]
        ndd = trj.shape[-1]

        # NOTE: trj and kspha may not be logically in the same dimensions, so we can't always meaningfully combine kspha to trj.
        if (((ndd == 2) and header.plane == ScanPlane.AXIAL.value) or (ndd == 3)):
            # acq dimension are same as trj dimension
            kspha_trj = kspha[..., 1:1+ndd].clone()
            # folding into trj drops the 0th-order term implied by coords' fov_shifts offset
            kspha_0 = kspha_0 + _kspha_linear_fold_correction(
                kspha, header, fov_shifts, ndd, device, kspha_0.dtype
            )
            # physical --> logical
            kspha_trj = physical_to_logical_tensor(kspha_trj, header)[..., :ndd]
            for d in range(ndd):
                kspha_trj[..., d] *= (header.coord.fov[d] * 1e-3 / (2 * torch.pi))
            trj = trj + kspha_trj
            kspha_inds = torch.arange(1 + ndd, kspha.shape[-1]).long().to(device)
        else:
            kspha_inds = torch.arange(1, kspha.shape[-1]).long().to(device)

    else:
        kspha_0 = None
        kspha_inds = None
        cfg.enable_kspha = False
    
    tphase = torch.ones(trj.shape[:-1], dtype=torch.complex64, device=device)

    # Imperfection preparations
    if cfg.enable_b0 or cfg.enable_coco or cfg.enable_kspha:
        # Get imperfection bases
        phis, alphas, sp, tp = form_alpha_phis(
            header,
            coords=coords,
            grad=grad,
            times=times,
            b0=b0,
            kpsha=kspha,
            kspha_inds=kspha_inds,
            cfg=cfg,
            rescale_phis_alphas = False,
        )
        # 0th order phases
        if cfg.enable_kspha:
            tphase = tphase * torch.exp(1j * kspha_0)
        if (tp is not None):
            tphase = tphase * tp
            
        if (sp is not None):
            raise NotImplementedError("should keep rescale phis alphas off.")

    if cfg.encoding_type == EncodingType.EXPANDED_ENCODING:
        trj_phi = gen_grd(im_size).to(device).moveaxis(-1, 0)
        trj_alpha = trj.moveaxis(-1, 0)
        if (phis is None) or (alphas is None):
            phis = trj_phi
            alphas = trj_alpha
        else:
            alphas = torch.cat([alphas, trj_alpha], dim=0)
            phis = torch.cat([phis, trj_phi], dim=0)
        
        A_raw = encoding_matrix(
            mps,
            phis,
            alphas,
            dcf,
            temporal_batch_size=6000,
            bparams=bparams,
        )
    else:
        # Imperfection decomp
        if (phis is not None) and (alphas is not None):
            b, h = make_nufft_decomp(phis, alphas, cfg=cfg, seed=None)
        
        A_raw = sense_linop(
            trj,
            mps,
            dcf,
            spatial_funcs=b,
            temporal_funcs=h,
            nufft=nufft,
            bparams=bparams,
        )
    # add linop wrapper for spatial/temporal phases
    A = linop_st_wrapper(
        A = A_raw,
        tphase = tphase[None,],
    )

    return A


def imperf_recon_wrapper(
    header: PSDHeader,
    ksp: Complex[torch.Tensor, "C Nt Npe"],
    mps: Complex[torch.Tensor, "C ..."],
    trj: Float[torch.Tensor, "Nt Npe d"],
    dcf: Float[torch.Tensor, "Nt Npe"],
    coords: Optional[Float[torch.Tensor, "... 3"]] = None,
    grad: Optional[Float[torch.Tensor, "Nt Npe 2"]] = None,
    times: Optional[Float[torch.Tensor, "Nt Npe"]] = None,
    b0: Optional[Float[torch.Tensor, "..."]] = None,
    kspha: Optional[Float[torch.Tensor, "Nt Npe S"]] = None,
    cfg: ImperfParams = ImperfParams(),
    rec_cfg: ReconParams = ReconParams(),
    bparams: Optional[batching_params] = None,
    nufft: Optional[NUFFT] = None,
    verbose: bool = False,
    return_intermediates: bool = False,
    return_hofft_intermediates: bool = False,
    return_expanded_encoding_intermediates: bool = False,
    fov_shifts: Optional[Tuple[float, float]] = None,
) -> Complex[torch.Tensor, "X Y"]:
    """
    Wrapper to do 2D or 3D (SMS) reconstruction with imperfections.
    Can run with classical NUFFT or HOFFT. See `ImperfParams`.

    Parameters
    ----------
    header : PSDHeader
        The header information for the acquisition.
    ksp : Complex[torch.Tensor, "C Nt Npe"]
        The k-space data.
    mps : Complex[torch.Tensor, "C X Y [Z]"]
        The coil sensitivity maps
    trj : Float[torch.Tensor, "Nt Npe d"]
        The trajectory information.
    dcf : Float[torch.Tensor, "Nt Npe"]
        The density compensation function.
    coords : Optional[Float[torch.Tensor, "X Y [Z] 3"]] = None
        The spatial coordinates for the image.
    grad : Optional[Float[torch.Tensor, "Nt Npe d"]] = None
        The gradient information.
    times : Optional[Float[torch.Tensor, "Nt Npe"]] = None
        The timing information.
    b0 : Optional[Float[torch.Tensor, "X Y [Z]"]] = None
        The b0 image.
    kspha : Optional[Float[torch.Tensor, "Nt Npe S"]] = None
        The spherical harmonics coefficients.
    cfg : ImperfParams = ImperfParams()
        The configuration parameters for the reconstruction.
    rec_cfg : ReconParams = ReconParams()
        The reconstruction parameters.
    bparams : Optional[batching_params] = None
        The batching parameters.
    nufft : Optional[NUFFT] = None
        The NUFFT operator.
    fov_shifts : Optional[Tuple[float, float]] = None
        The same (x, y) fov_shifts in mm used to build `coords` (via
        `get_imaging_coordinates`). Required to correctly fold order-1 kspha into
        `trj` when `coords` is not built at r=0 -- see `_kspha_linear_fold_correction`.
    verbose : bool = False
        Whether to print verbose output.

    Returns
    -------
    Complex[torch.Tensor, "X Y [Z]"]
        The reconstructed image.
    """

    im_size = mps.shape[1:]
    device = ksp.device
    use_hofft = (cfg.encoding_type == EncodingType.HOFFT)
    use_expanded_encoding = (cfg.encoding_type == EncodingType.EXPANDED_ENCODING)
    use_nufft = (cfg.encoding_type == EncodingType.NUFFT)

    # NOTE: heuristic for SMS cases
    is_sms = len(im_size) == 3 and im_size[-1] < 16
    Nvox = np.prod(mps.shape[1:]).item()

    if use_hofft:
        assert all([im_size[i] % 2 == 0 for i in range(len(im_size))]), "Image size must be even when using hofft."
    if return_hofft_intermediates:
        assert use_hofft, "Can only return hofft intermediates when using hofft."
    
    if nufft is None and use_nufft:
        nufft = sigpy_nufft(im_size, width=3)
        nufft.beta = nufft.optimal_beta(torch_dev=device)
    
    if bparams is None:
        bparams = batching_params(
            coil_batch_size=mps.shape[0],
            field_batch_size=cfg.L,
            img_batch_size=1,
        )
        if use_hofft and (Nvox > 275**2):
            bparams.coil_batch_size = min(bparams.coil_batch_size, 12)

    # Device
    mps = mps.to(device)
    trj = trj.to(device)
    dcf = dcf.to(device)
    if coords is not None:
        coords = coords.to(device)
    if times is not None:
        times = times.to(device)
    if grad is not None:
        grad = grad.to(device)
    if b0 is not None:
        b0 = b0.to(device)
    else:
        cfg.enable_b0 = False

    # check mps - if no signal, return 0
    if mps.abs().sum() < 1e-5:
        return torch.zeros(im_size, dtype=torch.complex64, device=device)

    # sensitivity masking
    mps_mask = (mps.norm(dim=(0,)) > 0).to(mps.dtype)

    # coeffs details
    if kspha is not None and cfg.enable_kspha:
        kspha = kspha.to(device)
        kspha_0 = kspha[..., 0]
        ndd = trj.shape[-1]

        # NOTE: trj and kspha may not be logically in the same dimensions, so we can't always meaningfully combine kspha to trj.
        if (((ndd == 2) and header.plane == ScanPlane.AXIAL.value) or (ndd == 3)):
            # for speed in requiring fewer imperfection bases
            if verbose:
                logger.info("Adding kspha linear bases to trj since acq logical ndim = physical ndim.")
            # acq dimension are same as trj dimension
            kspha_trj = kspha[..., 1:1+ndd].clone()
            # folding into trj drops the 0th-order term implied by coords' fov_shifts offset
            kspha_0 = kspha_0 + _kspha_linear_fold_correction(
                kspha, header, fov_shifts, ndd, device, kspha_0.dtype
            )
            # physical --> logical
            kspha_trj = physical_to_logical_tensor(kspha_trj, header)[..., :ndd]
            for d in range(ndd):
                kspha_trj[..., d] *= (header.coord.fov[d] * 1e-3 / (2 * torch.pi))
            trj = trj + kspha_trj
            kspha_inds = torch.arange(1 + ndd, kspha.shape[-1]).long().to(device)
        else:
            if verbose:
                logger.info("Kspha linear bases not included in trj since logical trj dimensions < physical trj dimensions.")
            kspha_inds = torch.arange(1, kspha.shape[-1]).long().to(device)
    else:
        kspha_0 = None
        kspha_inds = None
        cfg.enable_kspha = False

    # Imperfection preparations
    phis = None
    alphas = None
    if cfg.enable_b0 or cfg.enable_coco or cfg.enable_kspha:
        # Get imperfection bases
        phis, alphas, sp, tp = form_alpha_phis(
            header,
            coords=coords,
            grad=grad,
            times=times,
            b0=b0,
            kpsha=kspha,
            kspha_inds=kspha_inds,
            cfg=cfg,
            rescale_phis_alphas = True,
        )
        # 0th order spherical harmonics
        if cfg.enable_kspha:
            ksp = ksp * torch.exp(1j * kspha_0[None,])
        # directly correct phase extracted from rescale_phis_alphas normalization
        if (sp is not None):
            mps = mps * sp[None,]
        if (tp is not None):
            ksp = ksp * tp[None,]

    """
    Set up Imperfection Recon Type
    """
    if use_hofft:
        # Decomposition of higher order FFT
        weights, apods, trj_grid, trj_os = make_hofft_decomp(
            trj,
            im_size,
            dt = header.dt * 1e3, # ms
            phis = phis,
            alphas = alphas,
            mask = mps_mask.abs().float(),
            cfg = cfg,
            verbose = verbose,
            is_sms = is_sms,
        )

        # for multi-shot DWI case
        if return_hofft_intermediates:
            return trj_grid, mps, weights, apods, dcf, trj_os, bparams, ksp
        
        # Number of segments
        bparams.field_batch_size = weights.shape[0]
        
        A = multi_apod_kern_linop_nobatch(
            trj_grid, 
            mps, 
            weights, 
            apods, 
            dcf=dcf, 
            os_grid=trj_os,
            bparams=bparams,
        )
    elif use_expanded_encoding:
        # add trj
        trj_phi = gen_grd(im_size).to(device).moveaxis(-1, 0)
        trj_alpha = trj.moveaxis(-1, 0)
        if (phis is None) or (alphas is None):
            phis = trj_phi
            alphas = trj_alpha
        else:
            alphas = torch.cat([alphas, trj_alpha], dim=0)
            phis = torch.cat([phis, trj_phi], dim=0)

        if return_expanded_encoding_intermediates:
            return mps, phis, alphas, dcf, ksp

        # expanded encoding model
        tbs = 5000
        if Nvox > 275**2: 
            tbs = max(int(round(6000 * (300**2 / Nvox))), 10)
        A = encoding_matrix(
            mps,
            phis,
            alphas,
            dcf,
            spatial_mask = mps_mask,
            temporal_batch_size=tbs,
            bparams=bparams,
        )
    elif use_nufft:
        if (phis is not None) and (alphas is not None):
            b, h = make_nufft_decomp(phis, alphas, cfg=cfg, seed=None)
        else:
            b, h = None, None
        A = sense_linop(
            trj,
            mps,
            dcf,
            spatial_funcs=b,
            temporal_funcs=h,
            nufft=nufft,
            bparams=bparams,
        )
    else: 
        raise ValueError(f"Invalid encoding type: {cfg.encoding_type}")

    if return_intermediates:
        return A, ksp

    """
    Recon Algorithm
    """
    if rec_cfg.recon_type == ReconType.CG:
        rec = CG_SENSE_recon(
            A,
            ksp,
            max_iter=rec_cfg.max_iter,
            lamda_l2=rec_cfg.lamda,
            max_eigen=rec_cfg.max_eigen,
            clear_gpu_mem=is_sms,
            verbose=False,
        )
    elif rec_cfg.recon_type == ReconType.L1_FISTA:
        rec = FISTA_recon(
            A,
            ksp,
            proxg=L1Wav(A.ishape, lamda=rec_cfg.lamda) if rec_cfg.lamda != 0 else lambda x: x,
            max_eigen=rec_cfg.max_eigen,
            max_iter=rec_cfg.max_iter,
            clear_gpu_mem=is_sms,
            verbose=False,
        )
    else:
        raise ValueError(f"Invalid reconstruction type: {rec_cfg.recon_type}")

    rec = rec * mps_mask

    return rec
