from typing import Optional, Sequence, Union, Literal
from pathlib import Path
import numpy as np
from loguru import logger
from scipy.io import loadmat
import torch

from festive.data_processing.waveforms import shift
from mr_util.consts import GAMMABAR_HZ_TESLA

SKOPE_ROOT = Path(__file__).parent.parent.parent.parent / "data" / "fig8-9" / "skope"
MATLAB_PATH = "/not/listed/here/"

SKOPE_TRUNC_POINT = 13000

SKOPE_TYPES = {
    "raw": "skope_kspha_0p3mm_raw.npy",
    "rescale": "skope_kspha_0p3mm_pred.npy",
    "rescale_after_truncated": "skope_kspha_0p3mm_pred_after_truncated.npy",
    "stitch": "skope_kspha_stitched.npy",
}
SKOPE_DELAYS = {
    "raw": 0.0,
    "rescale": 0.0,
    "rescale_after_truncated": 0.0,
    "stitch": 5.2,
}

def fit_kspace_shift(trj_nom: torch.Tensor, phase: torch.Tensor, fit_tslc: slice = slice(None)) -> torch.Tensor:
    """Fit the phase from an in-plane probe offset over fit_tslc and evaluate it over the full readout."""
    trj = trj_nom.double()
    A = trj[fit_tslc].reshape(-1, 2)
    b = phase[fit_tslc].double().reshape(-1)
    fit = torch.linalg.lstsq(A, b, driver="gelsd")
    if fit.rank.item() != 2:
        raise ValueError("Cannot estimate both kx and ky shifts from this trajectory")
    return (trj @ fit.solution).to(phase.dtype)


def load_skope_0p3mm(
    skope_type: Literal["raw", "rescale", "rescale_after_truncated", "stitch"] = "raw",
    normalize_kspace_shifts: bool = True,
    skope_delay: Optional[float] = None, # [us], fine-tuned delay default per case
    custom_skope_path: Optional[Path] = None,
    skope_root = SKOPE_ROOT,
    flip_z: bool = False,
    flip_all_but_z: bool = True,
    COCO_Z_ISOCENTER_X: float = 0.098, # [m], from daniel P
    COCO_Z_ISOCENTER_Y: float = 0.093, # [m], from daniel P
    B0: float = 6.98, # [T]
    dt: float = 1e-6, # [s]
) -> torch.Tensor:

    trjd = torch.load(skope_root / "proc" / "trj_nom.pt")
    trj_nom = trjd["trj"]
    grad_nom = trjd["grad"]

    if skope_type in ["raw", "rescale", "rescale_after_truncated"]:
        skope_data = torch.from_numpy(np.load(str(skope_root / "proc" / SKOPE_TYPES[skope_type])))
    else:
        assert not (flip_z and flip_all_but_z), "Cannot flip z and all but z at the same time"

        if custom_skope_path is not None:
            skope_pth = custom_skope_path
            skope_delay = 0 if skope_delay is None else skope_delay
        else:
            skope_pth = skope_root / "proc" / SKOPE_TYPES[skope_type]
            skope_delay = SKOPE_DELAYS[skope_type]
            
        skope_data = torch.from_numpy(np.load(str(skope_pth)))
        Nshot = skope_data.shape[1]

        # Remove nominal trj / gradient as needed
        trjd = torch.load(skope_root / "proc" / "trj_nom.pt")
        trj_nom = trjd["trj"]
        grad_nom = trjd["grad"]
        Nt = trj_nom.shape[0]

        # skope delay 
        if skope_delay > 0:
            skope_data = shift(skope_data, skope_delay, axis=0)
        elif skope_delay < 0:
            raise ValueError("Skope delay cannot be negative")
        skope_data = skope_data[:Nt]

        # remove trj
        skope_data[:, :, 1:3] = skope_data[:, :, 1:3] * 1.00  - (trj_nom * 2 * torch.pi / (220 * 1e-3)) # fov in m

        # remove coco correction. Note, for this, we use siemens' model:
        # dB = 1 / 2 (B0) (Gx^2 (z - phi_zx) ^ 2 + Gy^2 (z - phi_zy) ^ 2)
        # so the b0 term is assumed to be: 1 / 2 B0 [ (Gx * phi_xz) ** 2 + (Gy * phi_yz) ** 2 ]
        # the z term is already corrected with pre-emphasis so only have to worry about the b0 term
        grad_coco = grad_nom[:Nt] / 100 # T / m
        gx_coco = grad_coco[..., 0]
        gy_coco = grad_coco[..., 1]
        coco_term = (gx_coco**2 * (COCO_Z_ISOCENTER_X**2) + gy_coco**2 * (COCO_Z_ISOCENTER_Y**2)) / (2 * B0)
        coco_term = torch.cumulative_trapezoid(coco_term, dx=dt, dim=0) * GAMMABAR_HZ_TESLA
        coco_term = 2 * torch.pi * torch.cat([coco_term[:1] * 0, coco_term], dim=0)
        skope_data[..., 0] = skope_data[..., 0] - coco_term

        # remove ECC correction
        undo_eddy_pth = skope_root / "proc" / "ID6_eddy_phase.mat"
        eddy_data = loadmat(undo_eddy_pth)
        RXSamples = eddy_data['RXSamples'].squeeze()
        tshift = 50 # [us], grad delay for this reaodut
        ts = RXSamples[2]
        ttot = RXSamples[5]
        tslc_ecc = slice(ts+tshift,ttot+tshift)
        ecc_phase = eddy_data['ecc_phase'].squeeze()
        ecc_phase = ecc_phase.reshape(Nshot, -1).T[tslc_ecc]
        pred_0 = torch.from_numpy(ecc_phase[:Nt])
        pred_0 = pred_0 - pred_0[0:1] # relative
        skope_data[..., 0] = skope_data[..., 0] + pred_0

        # make temporally relative to start
        skope_data = skope_data - skope_data[0:1]

        # flip skope coordinates to be consistent with my RAS system defined for FESTiVE
        if flip_z:
            flip_inds = [3, 5, 7, 10, 12, 14]
            skope_data[..., flip_inds] = skope_data[..., flip_inds] * -1
        elif flip_all_but_z:
            # flips 0, x, y
            flip_inds = [0, 3, 4, 6, 8, 10, 12, 14] # only flips 0th and 2nd order terms
            skope_data[..., flip_inds] = skope_data[..., flip_inds] * -1

    if normalize_kspace_shifts:
        skope_data[..., 0] -= fit_kspace_shift(trj_nom, skope_data[..., 0])

    return skope_data


def fit_skope_multiprobe_wrapper(
    dataFolder: str,
    scanIds: Union[int, Sequence[int]],
    Ntr: int,
    Navg_per_tr_sequential: int,
    verbose: bool = False,
    fitOrder: int = 3,
    cropIdx: Optional[int] = -1,
    calibIds: Optional[Union[int, Sequence[int]]] = None,
    fitDoSteps: Optional[bool] = True,
    eng=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Wrapper for the MATLAB function 'fitSkopeMultiprobe'

    Parameters
    ----------
    dataFolder : str
        Path to the folder containing the data files (.raw files)
    scanIds : Union[int, Sequence[int]]
        List of scan IDs to process. Files usually saved <scan_id>_<date_time>_<name>.raw, so these
        are inds at beginning of saved .raw filenames. All ids should belong to the same exact scan,
        just repeated measurements with different skope rotations
    Ntr : int
        Number of TRs in acquisition
    Navg_per_tr_sequential : int
        If TRs acquired with averages at inner loop, setting this >1 applies averages over these repeated
        measurements
    verbose : bool
        If True, prints out progress messages
    fitOrder : int
        Order of skope fit (3rd default, can be up to 5)
    cropIdx : Optional[int]
        Number of samples in us from beginning of acquired skope data to do fit over.
        May want to crop if, for example, there is a large dephasing crusher at the end of the TR.
    calibInds: Optional[list]
        If supplied, these are the skope scan IDS for calibration of each measurement. Will be used
        to compute the decoupling matrix to help better the fit.
    fitDoSteps: Optional[bool]
        If true, runs skope fit sequentially per order. Else fits all simultaneously.

    Returns
    -------
    kspha: np.ndarray
        Skope coeffs in shape [Nt, Ncoeff, 1, Ntr]
    kcoco: np.ndarray
        Concomitant coeffs in shape [Nt, 4, 1, Ntr]
    """
    import matlab.engine

    eng_supplied =True
    if eng is None:
        eng_supplied = False
        if verbose:
            logger.info(f"Staring Engine...")
        eng = matlab.engine.start_matlab()
    eng.addpath(MATLAB_PATH)

    # data conversions
    if isinstance(scanIds, np.ndarray):
        scanIds = scanIds.tolist()
    if isinstance(scanIds, int):
        scanIds = [scanIds]
    # to mat
    scanIds = matlab.double(scanIds)

    if calibIds is not None:
        if isinstance(calibIds, np.ndarray):
            calibIds = calibIds.tolist()
        if isinstance(calibIds, int):
            calibIds = [calibIds]
        # to mat
        calibIds = matlab.double(calibIds)
    else:
        # empty in mat
        calibIds = []

    logger.info(f"Computing skope fit...")
    VF = 1 if verbose else 0
    FDS = 1 if fitDoSteps else 0
    kspha, kcoco = eng.fitSkopeMultiprobe(
        dataFolder,
        scanIds,
        Ntr,
        Navg_per_tr_sequential,
        VF,
        fitOrder,
        cropIdx,
        calibIds,
        FDS,
        nargout=2,
    )

    # Restore dimensions
    kspha = np.array(kspha._data).reshape(kspha.size, order="F")
    kcoco = np.array(kcoco._data).reshape(kcoco.size, order="F")

    if not eng_supplied:
        logger.info(f"Quitting Engine...")
        eng.quit()

    logger.info(f"Done with Skope Fit Call!")

    return kspha, kcoco

def load_raw_skope_data(
    dataFolder: str, scanId: int, eng=None, quit_eng=True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Wrapper for the MATLAB function 'loadSkope'

    Parameters
    ----------
    dataFolder : str
        Path to the folder containing the data files (.raw files)
    scanId : Union[int, Sequence[int]]
        Scan IDs to process. Files usually saved <scan_id>_<date_time>_<name>.raw, so these
        are inds at beginning of saved .raw filenames. All ids should belong to the same exact scan,
        just repeated measurements with different skope rotations

    TODO: process list of scan IDs for speed?

    Returns
    -------
    kspha: np.ndarray
        Skope coeffs in shape [Nt, Ncoeff, 1, Ntr]
    kcoco: np.ndarray
        Concomitant coeffs in shape [Nt, 4, 1, Ntr]
    """
    if eng is None:
        import matlab.engine

        eng = matlab.engine.start_matlab()
    eng.addpath(MATLAB_PATH)
    kspha, kcoco = eng.loadSkope(dataFolder, scanId, nargout=2)
    kspha = np.array(kspha._data).reshape(kspha.size, order="F")
    kcoco = np.array(kcoco._data).reshape(kcoco.size, order="F")
    if quit_eng:
        eng.quit()
    return kspha, kcoco
