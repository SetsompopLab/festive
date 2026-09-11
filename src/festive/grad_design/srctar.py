from typing import Optional, Union, Sequence
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from math import ceil
from loguru import logger

from ..utils import compute_im_size, tonp
from ..data_processing.waveforms import derive_gradient_waveforms, upsample_waveform

from .dcf import compute_dcf
from .utils import ensure_modulo_us, GAMMABAR, min_time_trap_grad
from .epsi import EPSIConfig, gen_epsi_waveform
from .gradspec import save_gradspec, validate_gradspec_name

MAX_SCANNER_GMAX_PROBABLY = 35 # G/cm 
# Minimum in-plane matrix size for target reconstruction. anything below this might fail image post-processing steps.
NTAR_MIN_SIZE = 25 
# Mapping of target matrix size to source matrix size for up to 0.85mm. higher than this has different default behavior.
NSRC_MAPPING_RANGES = {
    (25, 70): 23,
    (71, 138): 69,
    (139, 264): 137,
}

@dataclass
class SourceConfig:
    Nx: Optional[int] = None # Matrix size in x. Defaults to NSRC_DEFAULT_LOWRES if target is below NTAR_LOWRES_CUTOFF, otherwise computed to fit exactly a 5x5 offset grid if higher res.
    Ny: Optional[int] = None # Matrix size in y. Defaults to NSRC_DEFAULT_LOWRES if target is below NTAR_LOWRES_CUTOFF, otherwise computed to fit exactly a 5x5 offset grid if higher res.
    beta_read: float = 1.0  # Generates trj at to res (Nx * beta_read) to mitigate turnaround artifacts
    gmax: int = 4  # Maximum gradient amplitude in G/cm
    smax: int = 12 # Maximum slew rate in G/cm/ms
    gmax_y: Optional[float] = None  # G/cm, Max gradient amplitude for phase encode gradients. if None, use gmax
    smax_y: Optional[float] = None  # G/cm/ms, Max slew rate for phase encode gradients. if None, use smax
    gmax_blip: Optional[float] = None  # G/cm, Max gradient amplitude for offset gradients. if None, use gmax
    smax_blip: Optional[float] = None  # G/cm/ms, Max slew rate for offset gradients. if None, use smax
    npad_ofs: int = 1  # Number of cycles/image to pad for offset gradients.
    start_echo_trim: int = 0  # for echoes we will throw away from denoising / etc.
    end_echo_trim: int = 0  # for echoes we will throw away from denoising / etc.
    save_epsi_outputs: bool = False # save additional detail showing the EPSI waveform generation
    verbose: bool = False # print progress

@dataclass
class TargetSMSConfig:
    # For if target is SMS, these are useful to know
    tar_is_sms: bool = False # True if target is an SMS acquisition
    tar_sms_slcgap: float = 0   # [cm], gap between slices in SMS
    tar_sms_factor: int = 0   # [number in SMS group]

def get_default_src_dim(x:int) -> int:
    if x < NTAR_MIN_SIZE:
        raise ValueError(f"Target matrix size {x} is too small for source reconstruction. Minimum target resolution is 11x11.")
    Nx_src = None
    for (min_x, max_x), Nx_src_def in NSRC_MAPPING_RANGES.items():
        # heuristic ranges that seem to work nicely, keeping roughly a 3x3 offset coverage minimum as what is required.
        if min_x <= x <= max_x:
            Nx_src = Nx_src_def
            break
    if Nx_src is None:
        # default to a src size that requires 5x5 offset coverage
        Nx_src = ceil(ceil(x/2)/6)*4 + 1
    if Nx_src % 2 == 0:
        Nx_src += 1
    return Nx_src


def save_source_target_gradspec(
    output_folder: Union[str, Path],
    ID: int,
    tar_grad: np.ndarray,
    fov: Union[float, Sequence[float]],
    res: Union[float, Sequence[float]],
    dt_grad_us: int,
    dt_adc_us: int,
    name: Optional[str] = None,
    im_size: Optional[Sequence[int]] = None,
    src_config: SourceConfig = SourceConfig(),
    tar_sms_config: Optional[TargetSMSConfig] = TargetSMSConfig(),
    tar_grad_nt_prewinder: Optional[Union[int, Sequence[int]]] = None,
    tar_grad_nt_postwinder: Optional[Union[int, Sequence[int]]] = None,
    tar_grad_nt_recon: Optional[int] = None,
    recon_tar_grad: Optional[np.ndarray] = None,
    recon_tar_trj: Optional[np.ndarray] = None,
    recon_tar_dcf: Optional[np.ndarray] = None,
    for_ge_systems: bool = False,
    for_siemens_systems: bool = False,
) -> Path:
    """
    Generate the GRADSPEC.dat file containing the source and target information for the desired target gradient waveform.
    Saves waveforms to output_folder/GRADSPEC{ID:02d}.dat.
    
    NOTE: Must flag true at least one of `for_ge_systems` or `for_siemens_systems`, otherwise will raise an error. 
    The current sequence implementation limits are specified in the `gradspec.py` file, describing max waveform durations and supported raster times per vendor system.

    Parameters  
    ----------
    output_folder: Union[str, Path]
        Folder in which to save the GRADSPEC.dat file.
    ID: int
        ID of the GRADSPEC.dat file, which will save as GRADSPEC{ID:02d}.dat.
    target_grad: np.ndarray
        Target gradient waveform computed at the scanner's gradient sampling rate. 
        Shape: (read, shot, ndim)
        Unit: G/cm
    fov: Union[float, Sequence[float]]
        Field of view of the target gradient waveform in [cm].
        Either provide a single value for isotropic FOV, or a sequence of values of length ndim for anisotropic FOV.
    res: Union[float, Sequence[float]]
        Resolution of the target gradient waveform in [cm].
        Either provide a single value for isotropic resolution, or a sequence of values of length ndim for anisotropic resolution.
    dt_grad_us: int
        Gradient waveform sampling rate in [us].
    dt_adc_us: int
        ADC sampling rate in [us].
    name: Optional[str]
        Optional short ASCII identifier (<= 64 printable ASCII characters)
        written into the gradspec. If None, defaults to ``grad_{ID:02d}``.
    im_size: Optional[Sequence[int]] = None
        If provided, is the image matrix size for the target gradient waveform.
        If not provided, is computed from fov and res.
    src_config: SourceConfig
        Configuration for the source gradient waveform.
    tar_sms_config: TargetSMSConfig
        Configuration for the target if the target is an SMS acquisition.
    tar_grad_nt_prewinder: Optional[Union[int, Sequence[int]]] = None
        If provided, is the number of samples (at dt_grad sampling rate) that are not included for imaging in the target gradient waveform.
        This is for things like gradient prewinders (EPI).
        If a list, is the number of samples (at dt_grad sampling rate) to trim from the start of each interleave (i.e. EPI gradient with different starting times)
    tar_grad_nt_postwinder: Optional[Union[int, Sequence[int]]] = None
        If provided, is the number of samples (at dt_grad sampling rate) that are not included for imaging in the target gradient waveform.
        This is for things like gradient postwinders (EPI, Spiral, etc)
        If a sequence, is the number of samples (at dt_grad sampling rate) to trim from the end of each interleave.
    tar_grad_nt_recon: Optional[int] = None
        If provided, is the final length of samples (at dt_grad sampling rate) to use for recon.
        This is to take into account dead time from pre/postwinders.
        Default is to use the full length of the target gradient waveform.
    recon_tar_grad: Optional[np.ndarray] = None
        If provided, is the pre-upsampled gradient waveform for the target to be used in recon.
        By default, is derived from target_grad.
        Shape: (read * M, shot, ndim) for M = dt_grad_us / dt_adc_us
        Unit: G/cm
    recon_tar_trj: Optional[np.ndarray] = None
        If provided, is the pre-upsampled trajectory for the target to be used in recon.
        By default, is derived from target_grad.
        Shape: (read * M, shot, ndim)
        Unit: cycles/image (from [-N/2 to N/2] in each dimension, where N is the matrix dimension for that dimension)
    recon_tar_dcf: Optional[np.ndarray] = None
        If provided, is the pre-upsampled density compensation function for the target to be used in recon.
        If not provided, will be estimated using pipe-menon.
        Shape: (read * M, shot)
        Unit: None
    for_ge_systems: bool = False
        If True, will perform additional validation checks to ensure the sequence will run on GE systems.
    for_siemens_systems: bool = False
        If True, will perform additional validation checks to ensure the sequence will run on Siemens systems.

    Returns
    -------
    path: Path
        Path to the saved GRADSPEC.dat file, which should be supplied to both the scanner sequence and recon code.
    """

    # Validation
    assert 0 <= ID <= 99, "ID must be between 0 and 99"
    assert tar_grad.ndim == 3, "target_grad should be 3-dimensional: (read, shot, ndim)"
    tar_nt_full, tar_nshot, ndim = tar_grad.shape 
    verbose = src_config.verbose
    if tar_sms_config is None:
        tar_sms_config = TargetSMSConfig()
    is_sms = tar_sms_config.tar_is_sms

    if name is None:
        name = f"grad_{ID:02d}"
    name = validate_gradspec_name(name)

    if not (for_ge_systems or for_siemens_systems):
        raise ValueError("Specify if gradspec will be for GE and/or Siemens systems. This affects the validation checks to ensure the sequence will run on the target vendor.")

    # fov / res stuff
    if isinstance(fov, (int,  float)):
        fov = np.array([float(fov)] * ndim)
    else:
        assert len(fov) == ndim, "fov must be a sequence of length ndim"
        fov = np.array(fov)
    if isinstance(res, (int,  float)):
        res = np.array([float(res)] * ndim)
    else:
        assert len(res) == ndim, "res must be a sequence of length ndim"
        res = np.array(res)

    assert ndim in [2, 3], f"imaging ndim must be 2D or 3D, but got {ndim}"
    is_isotropic = np.all(fov == fov[0]) and np.all(res == res[0])

    if is_sms:
        assert ndim == 3, "SMS acquisitions must supply 3D inputs."
        assert tar_sms_config.tar_sms_slcgap > 0, "SMS slcgap must be > 0"
        assert tar_sms_config.tar_sms_factor > 1, "SMS factor must be > 1"
        is_isotropic = (fov[0] == fov[1]) and (res[0] == res[1])

    if not is_isotropic:
        logger.warning(f"Detected anisotropic input, but this has not been rigorously tested yet.")

    if ndim == 3 and not is_sms:
        logger.warning(f"3D Characterization has not been rigorously tested yet. Characterization may fail for higher resolutions.")

    if im_size is None:
        im_size = list(compute_im_size(fov, res, ndim, ensure_even = True))
        if is_sms:
            im_size[2] = tar_sms_config.tar_sms_factor
        im_size = tuple(im_size)
    else:
        assert len(im_size) == ndim, "im_size must be a sequence of length ndim"
        assert all([n > 0 for n in im_size]), "im_size must be positive"

    if is_sms:
        expected_fov_z = tar_sms_config.tar_sms_slcgap * tar_sms_config.tar_sms_factor
        assert np.isclose(fov[2], expected_fov_z), (
            f"SMS fov_z must equal sms_slcgap * sms_factor = {expected_fov_z} cm, "
            f"got {fov[2]} cm"
        )
        assert np.isclose(res[2], tar_sms_config.tar_sms_slcgap), (
            f"SMS res_z must equal sms_slcgap = {tar_sms_config.tar_sms_slcgap} cm, "
            f"got {res[2]} cm"
        )
        assert im_size[2] == tar_sms_config.tar_sms_factor, (
            f"SMS im_size_z must equal sms_factor = {tar_sms_config.tar_sms_factor}, "
            f"got {im_size[2]}"
        )
    
    if verbose:
        print(f"Image matrix size: {im_size}, ndim: {ndim}")

    if np.max(np.abs(tar_grad)) > MAX_SCANNER_GMAX_PROBABLY:
        logger.warning(f"Got target gmax = {np.max(np.abs(tar_grad)):.2f}. Are you sure gradient amplitudes are in G/cm?")

    M = ensure_modulo_us(dt_grad_us, dt_adc_us)
    if verbose:
        logger.info(f"Upsampling factor: M = {M}")

    # prewin / postwin stuff
    if tar_grad_nt_prewinder is None:
        tar_grad_nt_prewinder = np.zeros(tar_nshot, dtype=int)
    else:
        if isinstance(tar_grad_nt_prewinder, int):
            tar_grad_nt_prewinder = np.array([tar_grad_nt_prewinder] * tar_nshot)
        else:
            tar_grad_nt_prewinder = np.array(tar_grad_nt_prewinder)
        assert len(tar_grad_nt_prewinder) == tar_nshot, f"tar_grad_nt_prewinder should be a sequence of length tar_nshot={tar_nshot}"
        assert tar_grad_nt_prewinder.min() >= 0, f"tar_grad_nt_prewinder should be non-negative"
        assert tar_grad_nt_prewinder.max() <= tar_nt_full, f"tar_grad_nt_prewinder should be less than or equal to target nt_full={tar_nt_full}"

    if tar_grad_nt_postwinder is None:
        tar_grad_nt_postwinder = np.zeros(tar_nshot, dtype=int)
    else:
        if isinstance(tar_grad_nt_postwinder, int):
            tar_grad_nt_postwinder = np.array([tar_grad_nt_postwinder] * tar_nshot)
        else:
            tar_grad_nt_postwinder = np.array(tar_grad_nt_postwinder)
        assert len(tar_grad_nt_postwinder) == tar_nshot, f"tar_grad_nt_postwinder should be a sequence of length tar_nshot={tar_nshot}"
        assert tar_grad_nt_postwinder.min() >= 0, f"tar_grad_nt_postwinder should be non-negative"
        assert tar_grad_nt_postwinder.max() <= tar_nt_full, f"tar_grad_nt_postwinder should be less than or equal to target nt_full={tar_nt_full}"

    Nt_postwinder_recon = tar_grad_nt_postwinder * M
    Nt_prewinder_recon = tar_grad_nt_prewinder * M

    # The max / min of the pre / postwinders are what are relevant for the scanner sequence in determining placement of the calibration epsi waveform
    Nt_prewinder_scanner = np.min(tar_grad_nt_prewinder).item()
    Nt_postwinder_scanner = np.min(tar_grad_nt_postwinder).item()

    # the max valid length over shots for recon is the maximum length we will expect to use for recon.
    tar_grad_nt_recon_max = np.min(tar_nt_full - tar_grad_nt_prewinder - tar_grad_nt_postwinder).item()
    if tar_grad_nt_recon is None:
        tar_grad_nt_recon = tar_grad_nt_recon_max
    else:
        assert tar_grad_nt_recon <= tar_grad_nt_recon_max, f"tar_grad_nt_recon should be <= number of grad samples without pre/postwinders = {tar_grad_nt_recon_max}"
    Nt_recon = tar_grad_nt_recon * M # length for recon

    # recon stuff
    tar_nt_recon_full = tar_nt_full * M
    if recon_tar_grad is None:
        recon_tar_grad = upsample_waveform(tar_grad, M)
    else:
        assert recon_tar_grad.shape == (tar_nt_recon_full, tar_nshot, ndim), f"Recon target gradient should be shape (tar_nt_recon_full, tar_nshot, ndim) = ({tar_nt_recon_full}, {tar_nshot}, {ndim})"
    if np.max(np.abs(recon_tar_grad)) > MAX_SCANNER_GMAX_PROBABLY:
        logger.warning(f"Got recon target gmax = {np.max(np.abs(recon_tar_grad)):.2f}. Are you sure gradient amplitudes are in G/cm?")
    
    if recon_tar_trj is None:
        recon_tar_trj = derive_gradient_waveforms(recon_tar_grad, 'grad', dt_adc_us * 1e-3)[0]
        recon_tar_trj = recon_tar_trj * fov[None, None,]
    else:
        assert recon_tar_trj.shape == recon_tar_grad.shape, f"Supplied recon target trajectory should be shape (tar_nt_recon_full, tar_nshot, ndim) = ({tar_nt_recon_full}, {tar_nshot}, {ndim})"

    if recon_tar_dcf is None:
        try:
            if verbose:
                logger.info(f"Computing DCF for target trajectory...")
            recon_tar_dcf = tonp(compute_dcf(
                recon_tar_trj,
                im_size,
                max_iter=50,
                width=4,
                grid_oversamp=1.75,
                verbose = verbose,
            ))
        except Exception as e:
            logger.warning(f"Failed to compute DCF for target trajectory: {e}. Assuming uniform DCF = 1.")
            recon_tar_dcf = np.ones((tar_nt_recon_full, tar_nshot), dtype=np.float32)
    else:
        assert recon_tar_dcf.shape == (tar_nt_recon_full, tar_nshot), f"Recon target dcf should be shape (tar_nt_recon_full, tar_nshot) = ({tar_nt_recon_full}, {tar_nshot})"

    # Create source matrix dimensions
    Nx_src = src_config.Nx
    Ny_src = src_config.Ny
    if Nx_src is None:
        Nx_src = get_default_src_dim(im_size[0])
        if Ny_src is None:
            Ny_src = get_default_src_dim(im_size[1])
        if verbose:
            logger.info(f"Using heuristic computation for source dimensions: Nx = {Nx_src}, Ny = {Ny_src}")
    elif Ny_src is None:
        # Default to Nx_src if Ny_src not provided
        Ny_src = Nx_src
        if verbose:
            logger.info(f"Using Nx_src = Ny_src = {Nx_src}")
    else:
        if verbose:
            logger.info(f"Using provided source dimensions: Nx = {Nx_src}, Ny = {Ny_src}")
    
    # ensure src config is valid
    assert 0 < Nx_src < im_size[0], f"Source Nx should be between 0 and target Nx={im_size[0]}"
    assert 0 < Ny_src < im_size[1], f"Source Ny should be between 0 and target Ny={im_size[1]}"
    assert src_config.beta_read >= 1.0, f"Source beta_read should be >= 1.0"
    assert src_config.start_echo_trim >= 0, f"Source start_echo_trim should be >= 0"
    assert src_config.end_echo_trim >= 0, f"Source end_echo_trim should be >= 0"
    assert Nx_src % 2 == 1, f"Source Nx should be odd, got {Nx_src}"
    assert Ny_src % 2 == 1, f"Source Ny should be odd, got {Ny_src}"

    # assess min required widths in each dimension
    if verbose:
        nofs_x_min = int(ceil(im_size[0] / Nx_src))
        nofs_x_min = nofs_x_min + 1 if nofs_x_min % 2 == 0 else nofs_x_min
        nofs_y_min = int(ceil(im_size[1] / Ny_src))
        nofs_y_min = nofs_y_min + 1 if nofs_y_min % 2 == 0 else nofs_y_min
        logger.info(f"Minimum required offset widths in each dimension: nofs_x_min = {nofs_x_min}, nofs_y_min = {nofs_y_min}")

    # calculate samp duration for the target to be characterized
    samp_dur = (tar_nt_full - Nt_postwinder_scanner) * float(dt_grad_us) * 1e-3 # [ms]
    if verbose:
        logger.info(f"Target sampling duration for EPSI calib: {samp_dur:.1f} ms")

    output_folder.mkdir(parents=True, exist_ok=True)

    samp_dur_str = f"{samp_dur:.1f}".replace(".", "p")
    args = EPSIConfig(
        output_dir = output_folder / f"EPSI_{src_config.Nx}x{src_config.Ny}_{samp_dur_str}ms",
        use_webagg = False,
        save = src_config.save_epsi_outputs,
        plot = src_config.save_epsi_outputs,
        verbose = src_config.verbose,
        gmax = src_config.gmax,
        smax = src_config.smax,
        gmax_y = src_config.gmax_y,
        smax_y = src_config.smax_y,
        dt     = float(dt_grad_us) * 1e-3, # [ms]
        dt_adc = float(dt_adc_us) * 1e-3,  # [ms]
        samp_dur = samp_dur, # [ms]
        fov_x = fov[0],
        fov_y = fov[1],
        Nx = Nx_src,
        Ny = Ny_src,
        beta_read = src_config.beta_read,
        start_echo_trim = src_config.start_echo_trim,
        end_echo_trim = src_config.end_echo_trim,
    )
    epsi_out = gen_epsi_waveform(args)
    scanner_src_grad = epsi_out[0]
    nsamp_ofs = epsi_out[1]
    nsamp_calib = epsi_out[2]
    src_recon_trj = epsi_out[3] 
    src_recon_grad = epsi_out[4]
    src_recon_dcf = epsi_out[7]

    # compute kmax per axis based on trajectory
    trj_data = []
    for i in range(tar_nshot):
        trj_data.append(recon_tar_trj[Nt_prewinder_recon[i]:Nt_prewinder_recon[i] + Nt_recon, i])
    trj_data = np.concatenate(trj_data, axis=0)
    kmax_in_trj = np.ceil(np.max(np.abs(trj_data), axis=0))
    tar_kmax_x = np.ceil(im_size[0] / 2)
    if kmax_in_trj[0] > tar_kmax_x:
        logger.warning(f"Target kmax in x {kmax_in_trj[0]} is larger than computed from desired matrix size {tar_kmax_x}. Using this for blip design.")
        tar_kmax_x = kmax_in_trj[0]
    tar_kmax_y = np.ceil(im_size[1] / 2)
    if kmax_in_trj[1] > tar_kmax_y:
        logger.warning(f"Target kmax in y {kmax_in_trj[1]} is larger than computed from desired matrix size {tar_kmax_y}. Using this for blip design.")
        tar_kmax_y = kmax_in_trj[1]
    if ndim == 3:
        tar_kmax_z = np.ceil(im_size[2] / 2)
        if kmax_in_trj[2] > tar_kmax_z:
            logger.warning(f"Target kmax in z {kmax_in_trj[2]} is larger than computed from desired matrix size {tar_kmax_z}. Using this for blip design.")
            tar_kmax_z = kmax_in_trj[2]
        if not is_sms:
            zres_req = min(res[2], fov[2] / (tar_kmax_z * 2))
            logger.warning(f"3D Acquisition: Ensure slice thickness is less than max z res: {zres_req*10:0.2f} mm.")
    else:
        tar_kmax_z = 0

    if ndim == 3:
        tar_kmax = np.array([tar_kmax_x, tar_kmax_y, tar_kmax_z])
    else:
        tar_kmax = np.array([tar_kmax_x, tar_kmax_y])

    # design blip
    BLIP_PAD_FACTOR = 1.05
    gmax_blip = src_config.gmax_blip or src_config.gmax
    smax_blip = src_config.smax_blip or src_config.smax
    kmax_x = (np.abs(tar_kmax_x - ((Nx_src - 1) / 2))).item() + src_config.npad_ofs # [cycles/image]
    kmax_x = float(kmax_x / fov[0]) # [cycles/cm]
    kmax_y = (np.abs(tar_kmax_y - ((Ny_src - 1) / 2))).item() + src_config.npad_ofs # [cycles/image]
    kmax_y = float(kmax_y / fov[1]) # [cycles/cm]
    kmax_blip = max(kmax_x, kmax_y) * BLIP_PAD_FACTOR # pad factor to ensure gradient scale doesn't surpass limit
    grad_blip_offset = min_time_trap_grad(
        kmax_blip / GAMMABAR, gmax_blip, smax_blip, float(dt_grad_us) * 1e-3, trim_end_zero = False,
    )
    grad_blip_gmax_Gcm = max(np.max(grad_blip_offset).item(), 0.05)
    grad_blip_offset = grad_blip_offset / grad_blip_gmax_Gcm
    if verbose:
        logger.info(f"Blip duration: {grad_blip_offset.shape[0] * float(dt_grad_us) * 1e-3:.2f} ms")
        logger.info(f"Blip gmax: {grad_blip_gmax_Gcm:.2f} G/cm")
        logger.info(f"Blip kmax: {kmax_blip:.2f} cycles/cm")

    # save gradspec file with ID filled to 2 digits
    gradspec_file = output_folder / f"GRADSPEC{ID:02d}.dat"

    save_gradspec(
        gradspec_file,
        validate_ge = for_ge_systems,
        validate_siemens = for_siemens_systems,
        # --- general scan info ---
        name = name,
        fov = fov * 1.0,   # [cm]
        res = res * 1.0,   # [cm]
        im_size = im_size,
        dt_grad_us = dt_grad_us,
        dt_adc_us  = dt_adc_us,
        tar_grad = tar_grad,
        src_grad = scanner_src_grad,
        # --- source metadata ----
        src_nsamp_ofs = int(nsamp_ofs),
        src_nsamp_calib = int(nsamp_calib),
        src_npad_ofs = src_config.npad_ofs,
        src_start_echo_trim = src_config.start_echo_trim,
        src_end_echo_trim = src_config.end_echo_trim,
        src_nx = Nx_src,
        src_ny = Ny_src,
        recon_src_grad = src_recon_grad,
        recon_src_trj = src_recon_trj,
        recon_src_dcf = src_recon_dcf,
        # --- target metadata ----
        tar_kmax = tar_kmax,
        tar_nsamp_prewin = int(Nt_prewinder_scanner),
        tar_nsamp_postwin = int(Nt_postwinder_scanner),
        recon_tar_nt = Nt_recon,
        recon_tar_nt_prewin = Nt_prewinder_recon,
        recon_tar_nt_postwin = Nt_postwinder_recon,
        recon_tar_trj = recon_tar_trj,
        recon_tar_grad = recon_tar_grad,
        recon_tar_dcf = recon_tar_dcf,
        # --- blip offset metadata ----
        tar_ofs_grad = grad_blip_offset,
        tar_ofs_gmax = grad_blip_gmax_Gcm,
        tar_ofs_kmax = kmax_blip,
        # --- SMS metadata ----
        tar_is_sms = is_sms,
        tar_sms_slcgap = tar_sms_config.tar_sms_slcgap,
        tar_sms_factor = tar_sms_config.tar_sms_factor,
    )
    print(f"Saved gradspec file to {gradspec_file}")

    return gradspec_file

            

    
