"""
Gradspec file format I/O.

Defines a lightweight, self-describing binary container ("gradspec.dat") that
stores everything needed to characterize a gradient waveform with a FESTiVE
calibration acquisition:

1) the scanner target gradient + metadata (read on the scanner in C / C++),
2) the scanner source EPSI gradient + metadata (read on the scanner in C / C++),
3) the recon-rate target / source waveforms + metadata (read in python).

The container is a simple TLV (tag-length-value) format with a table of
contents (TOC) so that every entry is addressable by a string key from both
python and C. The scanner-side C loader can read only the scanner records
(skipping the large ``recon_*`` arrays) so that loading stays fast.

Container layout (all little-endian)::

    magic       : 8 bytes = b"GRADSPEC"
    version     : uint32
    n_entries   : uint32
    TOC[n_entries]:
        name_len : uint16
        name     : name_len bytes (ascii)
        dtype    : uint8   (0 = int32, 1 = float32)
        ndim     : uint8
        shape    : int64[ndim]
        offset   : int64   (byte offset from start of file to the data block)
        nbytes   : int64   (size of the data block in bytes)
    data        : raw contiguous arrays referenced by the TOC offsets
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union
from jaxtyping import Float, Int
from scipy import integrate
import numpy as np
import torch

from ..consts import GAMMABAR
from ..data_processing.waveforms import derive_gradient_waveforms, upsample_waveform

MAGIC = b"GRADSPEC"
# Bump VERSION on ANY change to the on-disk schema (added/removed/renamed TOC
# entries, dtype or shape changes, layout changes). The reader rejects files
# whose version does not match exactly (see _read_container), so old readers
# fail loudly rather than silently misinterpreting a newer file. v1 is a strict
# schema: load_gradspec expects every documented entry to be present.
VERSION = 1

# dtype codes stored on disk
DTYPE_INT32 = 0
DTYPE_FLOAT32 = 1

_CODE_TO_NP = {DTYPE_INT32: np.int32, DTYPE_FLOAT32: np.float32}

# Current implementation limits.
@dataclass
class SysConstraints:
    sys_name: str
    max_shots: int
    max_waveform_samples: int
    max_waveform_duration_us: int
    adc_dwell_us: Sequence[int]
    grad_dwell_us: Sequence[int]
    adc_pad_us: int
    max_adc_samples: Optional[int] = None
    """Max samples in a single ADC window, or None if the sequence splits the
    readout across several ADCs (and so has no total-sample limit)."""

CONSTRAINTS_GE = SysConstraints(
    sys_name = "GE",
    max_shots = 13, # Current KSFoundation implementation limit. May be increased in the future.
    max_waveform_samples = 9_992, # KSFoundation limit
    max_waveform_duration_us = 63_000, # 63 ms
    adc_dwell_us = [1, 2, 4], # 1 us requires a MAGNUS-capable receiver (COMPILE_FOR_MAGNUS=1 in the PSD)
    grad_dwell_us = [4, 8],
    adc_pad_us = 40, # FESTIVE_ADC_PAD_US, applied at both ends of the readout
    max_adc_samples = 32_767, # FESTIVE_MAX_ADC_SAMPLES: not sure what this should be?
)
CONSTRAINTS_SIEMENS = SysConstraints(
    sys_name = "Siemens",
    max_shots = 500,
    max_waveform_samples = 8_000,
    max_waveform_duration_us = 80_000, # 80 ms
    adc_dwell_us = [1, 2],
    grad_dwell_us = [10],
    adc_pad_us = 40, # ADC_PAD_SAMPLES (4) * 10 us gradient dwell
    max_adc_samples = None, # readout is split into ceil(dur / (4096 * dwell)) ADCs
)

# Human-readable identifier stored as a 1-D int32 array of ASCII code points.
GRADSPEC_NAME_MAX = 64


def validate_gradspec_name(name: str) -> str:
    """
    Validate a gradspec name.

    Required: non-empty, at most ``GRADSPEC_NAME_MAX`` characters, and
    printable ASCII only (code points 32-126). Returns the validated string.
    """
    if not isinstance(name, str):
        raise TypeError(f"gradspec name must be a str, got {type(name).__name__}")
    if len(name) == 0:
        raise ValueError("gradspec name must be non-empty")
    if len(name) > GRADSPEC_NAME_MAX:
        raise ValueError(
            f"gradspec name must be <= {GRADSPEC_NAME_MAX} characters, "
            f"got {len(name)} ({name!r})"
        )
    if not name.isascii() or not name.isprintable():
        raise ValueError(
            f"gradspec name must be printable ASCII only, got {name!r}"
        )
    return name


def _encode_name(name: str) -> np.ndarray:
    """Validate and encode a name as a 1-D int32 array of ASCII code points."""
    name = validate_gradspec_name(name)
    return np.asarray([ord(c) for c in name], dtype=np.int32)


def _decode_name(arr: np.ndarray) -> str:
    """Decode a 1-D int32 ASCII-code array back to a Python str."""
    arr = np.asarray(arr).reshape(-1)
    if arr.size == 0 or arr.size > GRADSPEC_NAME_MAX:
        raise ValueError(
            f"gradspec name array length must be in [1, {GRADSPEC_NAME_MAX}], "
            f"got {arr.size}"
        )
    chars = []
    for code in arr.tolist():
        code = int(code)
        if code < 32 or code > 126:
            raise ValueError(
                f"gradspec name contains non-printable ASCII code {code}"
            )
        chars.append(chr(code))
    return "".join(chars)


# ---------------------------------------------------------------------------
# Low-level container read / write
# ---------------------------------------------------------------------------
def _coerce(value) -> np.ndarray:
    """Coerce a python/numpy value to a contiguous int32 or float32 array."""
    arr = np.asarray(value)
    if np.issubdtype(arr.dtype, np.bool_) or np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.int32)
    elif np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    else:
        raise TypeError(f"Unsupported dtype {arr.dtype} for gradspec entry")
    return np.ascontiguousarray(arr)


def _write_container(path: Union[str, Path], entries: dict) -> None:
    """
    Write a dict of named arrays / scalars to a gradspec container file.

    Parameters
    ----------
    path : str or Path
        Output file path.
    entries : dict[str, array-like]
        Mapping from entry name to a scalar or numpy array. Integers are
        stored as int32, floats as float32.
    """
    # coerce everything up front so we know dtypes and sizes
    arrays = {name: _coerce(val) for name, val in entries.items()}

    # size of header + TOC so we can compute data offsets
    header_size = len(MAGIC) + 4 + 4
    toc_size = 0
    for name, arr in arrays.items():
        name_bytes = name.encode("ascii")
        toc_size += 2 + len(name_bytes) + 1 + 1 + 8 * arr.ndim + 8 + 8

    # assign a byte offset to each data block
    offset = header_size + toc_size
    offsets = {}
    for name, arr in arrays.items():
        offsets[name] = offset
        offset += arr.nbytes

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, len(arrays)))

        # table of contents
        for name, arr in arrays.items():
            name_bytes = name.encode("ascii")
            dtype_code = DTYPE_INT32 if arr.dtype == np.int32 else DTYPE_FLOAT32
            f.write(struct.pack("<H", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<BB", dtype_code, arr.ndim))
            for dim in arr.shape:
                f.write(struct.pack("<q", int(dim)))
            f.write(struct.pack("<qq", offsets[name], arr.nbytes))

        # data section
        for name, arr in arrays.items():
            f.write(arr.tobytes(order="C"))


def _read_container(path: Union[str, Path]) -> dict:
    """
    Read a gradspec container file into a dict of numpy arrays.

    Scalars are returned as 0-dimensional arrays.
    """
    with open(path, "rb") as f:
        magic = f.read(len(MAGIC))
        if magic != MAGIC:
            raise ValueError(f"Not a gradspec file (bad magic {magic!r})")
        version, n_entries = struct.unpack("<II", f.read(8))
        if version != VERSION:
            raise ValueError(f"Unsupported gradspec version {version}")

        toc = []
        for _ in range(n_entries):
            (name_len,) = struct.unpack("<H", f.read(2))
            name = f.read(name_len).decode("ascii")
            dtype_code, ndim = struct.unpack("<BB", f.read(2))
            shape = tuple(struct.unpack("<q", f.read(8))[0] for _ in range(ndim))
            offset, nbytes = struct.unpack("<qq", f.read(16))
            toc.append((name, dtype_code, shape, offset, nbytes))

        out = {}
        for name, dtype_code, shape, offset, nbytes in toc:
            f.seek(offset)
            buf = f.read(nbytes)
            arr = np.frombuffer(buf, dtype=_CODE_TO_NP[dtype_code]).reshape(shape)
            out[name] = arr

    return out


# ---------------------------------------------------------------------------
# gmax / smax helpers
# ---------------------------------------------------------------------------
def _grad_stats(grad: np.ndarray, dt_ms: float):
    """
    Compute (gmax, smax, gmax_axis, smax_axis) for a gradient waveform.

    Parameters
    ----------
    grad : np.ndarray
        Gradient in G/cm with the last axis being the spatial axis. The time
        axis must be axis 0.
    dt_ms : float
        Dwell time in ms.

    Returns
    -------
    gmax : float
        Max gradient as an L2 norm over axes, in G/cm.
    smax : float
        Max slew as an L2 norm over axes, in G/cm/ms.
    gmax_axis : float
        Max absolute gradient on a single axis, in G/cm.
    smax_axis : float
        Max absolute slew on a single axis, in G/cm/ms.
    """
    _, g, s = derive_gradient_waveforms(grad, "grad", dt=dt_ms, time_axis=0)
    gmax = float(np.linalg.norm(g, axis=-1).max())
    smax = float(np.linalg.norm(s, axis=-1).max())
    gmax_axis = float(np.abs(g).max())
    smax_axis = float(np.abs(s).max())
    return gmax, smax, gmax_axis, smax_axis


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
def save_gradspec(
    path: Union[str, Path],
    validate_ge: bool,
    validate_siemens: bool,
    *,
    # --- general scan info ---
    name: str,
    fov: Sequence[float],
    res: Sequence[float],
    im_size: Sequence[int],
    dt_grad_us: int,
    dt_adc_us: int,
    tar_grad: np.ndarray,
    src_grad: np.ndarray,
    # --- source metadata ----
    src_nsamp_ofs: int,
    src_nsamp_calib: int,
    src_npad_ofs: int,
    src_start_echo_trim: int,
    src_end_echo_trim: int,
    src_nx: int,
    src_ny: int,
    recon_src_grad: np.ndarray,
    recon_src_trj: np.ndarray,
    recon_src_dcf: np.ndarray,
    # --- target metadata ----
    tar_kmax: np.ndarray,
    tar_nsamp_prewin: int,
    tar_nsamp_postwin: int,
    recon_tar_nt: int,
    recon_tar_nt_prewin: np.ndarray,
    recon_tar_nt_postwin: np.ndarray,
    recon_tar_trj: np.ndarray,
    recon_tar_grad: np.ndarray,
    recon_tar_dcf: np.ndarray,
    # --- blip offset ----
    tar_ofs_grad: np.ndarray,
    tar_ofs_gmax: float,
    tar_ofs_kmax: float,
    # --- SMS metadata ----
    tar_is_sms: bool,
    tar_sms_slcgap: float,
    tar_sms_factor: int,
) -> Path:
    """
    Save a gradspec container file.

    Parameters
    ----------
    path : str or Path
        Output ``.dat`` path.
    name : str
        Short ASCII identifier for this gradspec (``<= 64`` printable ASCII
        characters). Stored as a 1-D int32 array of character code points.
    fov : sequence of float
        FOV in cm per axis.
    res : sequence of float
        Resolution in cm per axis.
    im_size : sequence of int
        Matrix size, length ndim. Used to fill ``tar_nx/ny/nz``.
    dt_grad_us : int
        Scanner gradient dwell time, in microseconds.
    dt_adc_us : int
        Desired ADC dwell time, in microseconds.
    tar_grad : np.ndarray
        Target gradient for the scanner, shape ``(tar_nsamp, tar_num_shots, ndim)``,
        in G/cm, sampled at ``dt_grad_us``.
    src_grad : np.ndarray
        Source (EPSI) gradient for the scanner, shape ``(src_nsamp, 2)``, in G/cm,
        sampled at ``dt_grad_us``.
    src_nsamp_ofs: int
        Number of samples to offset the source gradient by before starting target acq.
    src_nsamp_calib: int
        Max number of target samples that could be calibrated by this source gradient.
    src_npad_ofs: int
        Number of cycles/image to pad for offset gradients.
    src_start_echo_trim: int
        Number of EPSI echoes to discard from the start of the time series in recon.
    src_end_echo_trim: int
        Number of EPSI echoes to discard from the end of the time series in recon.
    src_nx, src_ny: int
        Source matrix size in x and y.
    recon_src_grad : np.ndarray
        Source gradient at the ADC rate, shape ``(recon_src_nt, 2)``, in G/cm.
    recon_src_trj : np.ndarray
        Source trajectory at the ADC rate, shape ``(recon_src_nt, 2)``, in cycles/image.
    recon_src_dcf : np.ndarray
        Source density compensation, shape ``(recon_src_nt,)``.
    tar_kmax: np.ndarray,
        Target kmax in cycles/image per axis.
    tar_nsamp_prewin: int
        Max prewinder samples for the target at dt_grad_us
    tar_nsamp_postwin: int
        Max postwinder samples over shot for the target at dt_grad_us
    recon_tar_nt: int
        Total number of target samples to use in recon (at dt_adc_us)
    recon_tar_nt_prewin: np.ndarray
        Num samples to cut from start of each shot at dt_adc_us
    recon_tar_nt_postwin: np.ndarray
        Num samples to cut from end of each shot at dt_adc_us
    recon_tar_trj: np.ndarray
        Target trajectory at the ADC rate, shape ``(recon_tar_nt_full, tar_num_shots, ndim)``, in cycles/image.
    recon_tar_grad: np.ndarray
        Target gradient at the ADC rate, shape ``(recon_tar_nt_full, tar_num_shots, ndim)``, in G/cm.
    recon_tar_dcf: np.ndarray
        Target density compensation, shape ``(recon_tar_nt_full, tar_num_shots)``.
    tar_ofs_grad: np.ndarray, # (tar_ofs_nsamp,)
        Blip offset gradient waveform, sampled at dt_grad_us, scaled [0,1]. just describes the shape
        which is needed for the siemens sequence at the moment
    tar_ofs_gmax: float, # [G/cm]
        Gmax in G/cm
    tar_ofs_kmax: float, # [cycles/cm]
        Kmax in cycles/cm when scaled to gmax for the offset blip
    tar_is_sms: bool 
        True if the target is an SMS acquisition
    tar_sms_slcgap: float
        Gap between slices in SMS in [cm]
    tar_sms_factor: int
        Number of slices in SMS group

    Returns
    -------
    Path
        The path that was written.
    """
    path = Path(path)
    name_codes = _encode_name(name)
    tar_grad = np.asarray(tar_grad, dtype=np.float32)
    src_grad = np.asarray(src_grad, dtype=np.float32)

    if tar_grad.ndim != 3:
        raise ValueError(
            f"tar_grad must be (nsamp, num_shots, ndim), got shape {tar_grad.shape}"
        )
    tar_nsamp, tar_num_shots, ndim = tar_grad.shape
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")

    # timing
    dt_grad_us = int(round(dt_grad_us))
    dt_adc_us = int(round(dt_adc_us))
    if dt_grad_us % dt_adc_us != 0:
        raise ValueError(
            f"dt_grad_us ({dt_grad_us}) must be an integer multiple of "
            f"dt_adc_us ({dt_adc_us})"
        )

    if src_nsamp_calib < (tar_nsamp - tar_nsamp_postwin):
        raise ValueError(
            f"src_nsamp_calib ({src_nsamp_calib}) must be >= tar_nsamp - tar_nsamp_postwin ({tar_nsamp - tar_nsamp_postwin})"
        )
    if src_start_echo_trim < 0 or src_end_echo_trim < 0:
        raise ValueError(
            f"src_start_echo_trim ({src_start_echo_trim}) and src_end_echo_trim "
            f"({src_end_echo_trim}) must be >= 0"
        )

    # current limitation: source must be lower res than target
    src_kmax_x = ((src_nx - 1) / 2) - src_npad_ofs
    src_kmax_y = ((src_ny - 1) / 2) - src_npad_ofs
    if src_kmax_x > tar_kmax[0] or src_kmax_y > tar_kmax[1]:
        raise ValueError(
            f"Source kmax ({src_kmax_x}, {src_kmax_y}) must be less than target kmax ({tar_kmax[0]}, {tar_kmax[1]}) in cycles/image"
        )

    sys_vals = []
    if validate_ge:
        sys_vals.append(CONSTRAINTS_GE)
    if validate_siemens:
        sys_vals.append(CONSTRAINTS_SIEMENS)
    
    # check sequence implementation limits
    validation_errors = []
    nraster_max = max(tar_nsamp + src_nsamp_ofs, src_grad.shape[0])

    for sys_val in sys_vals:
        assert isinstance(sys_val, SysConstraints)
        if tar_num_shots > sys_val.max_shots:
            validation_errors.append(
                f"System: {sys_val.sys_name}: Target Number of shots ({tar_num_shots}) exceeds max interleaves ({sys_val.max_shots})"
            )
        if src_grad.shape[0] > sys_val.max_waveform_samples:
            validation_errors.append(
                f"System: {sys_val.sys_name}: Source waveform num readout points ({src_grad.shape[0]}) exceeds max number of samples allowed: ({sys_val.max_waveform_samples})"
            )
        if (tar_nsamp + src_nsamp_ofs) > sys_val.max_waveform_samples:
            validation_errors.append(
                f"System: {sys_val.sys_name}: Target waveform num readout points + Source offset ({tar_nsamp} + {src_nsamp_ofs}) exceeds max number of samples allowed: ({sys_val.max_waveform_samples})"
            )
        if nraster_max * dt_grad_us > sys_val.max_waveform_duration_us:
            validation_errors.append(
                f"System: {sys_val.sys_name}: Max expected read duration ({nraster_max * dt_grad_us} us) will exceed max cal duration ({sys_val.max_waveform_duration_us} us)"
            )
        if dt_adc_us not in sys_val.adc_dwell_us:
            validation_errors.append(
                f"System: {sys_val.sys_name}: ADC dwell time ({dt_adc_us} us) is not supported. Supported dwell times: {sys_val.adc_dwell_us}"
            )
        # the sequence opens the ADC over the whole (padded) readout, so the
        # sample count scales with 1 / dt_adc_us -- binding at fine dwells
        if sys_val.max_adc_samples is not None:
            n_adc_samp = (nraster_max * dt_grad_us + 2 * sys_val.adc_pad_us) // dt_adc_us
            if n_adc_samp > sys_val.max_adc_samples:
                validation_errors.append(
                    f"System: {sys_val.sys_name}: Readout needs {n_adc_samp} ADC samples at a {dt_adc_us} us dwell "
                    f"(({nraster_max} raster x {dt_grad_us} us + 2 x {sys_val.adc_pad_us} us pad) / {dt_adc_us} us), "
                    f"exceeding max ADC samples allowed: ({sys_val.max_adc_samples})"
                )
        if dt_grad_us not in sys_val.grad_dwell_us:
            validation_errors.append(
                f"System: {sys_val.sys_name}: Gradient dwell time ({dt_grad_us} us) is not supported. Supported dwell times: {sys_val.grad_dwell_us}"
            )

    if len(validation_errors) > 0:
        # print in red
        print(f"\033[91mGradspec validation failed. Error messages::\033[0m")
        for error in validation_errors:
            print(f"\033[91m{error}\033[0m")
        raise ValueError(f"Gradspec validation failed.")
    else:
        # print green
        print(f"\033[92mGradspec validation passed.\033[0m")

    # field of view (cm) per axis
    if np.isscalar(fov):
        fov = [float(fov)] * ndim
    else:
        fov = [float(v) for v in fov]
        if len(fov) != ndim:
            raise ValueError(f"fov must have length {ndim}, got {len(fov)}")
    fov = np.asarray(fov, dtype=np.float32)    
    fov_x = fov[0]
    fov_y = fov[1]
    fov_z = fov[2] if ndim == 3 else 0

    # resolution (cm per axis)
    if np.isscalar(res):
        res = [float(res)] * ndim
    else:
        res = [float(v) for v in res]
        if len(res) != ndim:
            raise ValueError(f"res must have length {ndim}, got {len(res)}")
    res = np.asarray(res, dtype=np.float32)
    res_x = float(res[0])
    res_y = float(res[1])
    res_z = float(res[2]) if ndim == 3 else 0

    # kmax
    tar_kmax = np.asarray(tar_kmax, dtype=np.float32)
    tar_kmax_x = tar_kmax[0]
    tar_kmax_y = tar_kmax[1]
    tar_kmax_z = tar_kmax[2] if ndim == 3 else 0

    im_size = [int(v) for v in im_size]
    if len(im_size) != ndim:
        raise ValueError(f"im_size must have length {ndim}, got {len(im_size)}")
    tar_nx = im_size[0]
    tar_ny = im_size[1]
    tar_nz = im_size[2] if ndim == 3 else 0

    if tar_is_sms:
        if ndim != 3:
            raise ValueError(f"SMS target gradients must have ndim=3, got {ndim}")
        if tar_sms_slcgap <= 0:
            raise ValueError(f"tar_sms_slcgap must be positive, got {tar_sms_slcgap}")
        if tar_sms_factor <= 1:
            raise ValueError(f"tar_sms_factor must be greater than 1, got {tar_sms_factor}")
        expected_fov_z = tar_sms_slcgap * tar_sms_factor
        if not np.isclose(fov_z, expected_fov_z):
            raise ValueError(
                f"SMS fov_z must equal tar_sms_slcgap * tar_sms_factor = "
                f"{expected_fov_z} cm, got {fov_z} cm"
            )
        if not np.isclose(res_z, tar_sms_slcgap):
            raise ValueError(
                f"SMS res_z must equal tar_sms_slcgap = {tar_sms_slcgap} cm, "
                f"got {res_z} cm"
            )
        if tar_nz != tar_sms_factor:
            raise ValueError(
                f"SMS tar_nz must equal tar_sms_factor = {tar_sms_factor}, "
                f"got {tar_nz}"
            )

    # gradient / slew stats (scanner rate, ms dwell)
    tar_gmax, tar_smax, tar_gmax_axis, tar_smax_axis = _grad_stats(tar_grad, float(dt_grad_us) * 1e-3)
    src_gmax, src_smax, src_gmax_axis, src_smax_axis = _grad_stats(src_grad, float(dt_grad_us) * 1e-3)

    # scanner gradients stored axis-major (ndim, num_shots, nsamp) so that each
    # shot / axis is a contiguous float* for the scanner C loader.
    tar_nsamp_tot = tar_grad.shape[0]
    src_nsamp_tot = src_grad.shape[0]
    tar_grad_scanner = np.ascontiguousarray(np.transpose(tar_grad, (2, 1, 0)))
    src_grad_scanner = np.ascontiguousarray(np.transpose(src_grad, (1, 0)))  # (2, src_nsamp)

    # make sure we save 0's for waveform Gz portion
    if tar_grad_scanner.shape[0] == 2:
        tar_grad_scanner = np.concatenate([tar_grad_scanner, tar_grad_scanner[0:1] * 0.0], axis=0)
    if src_grad_scanner.shape[0] == 2:
        src_grad_scanner = np.concatenate([src_grad_scanner, src_grad_scanner[0:1] * 0.0], axis=0)

    # recon trim counts (samples at the ADC rate)
    recon_tar_nt_prewin = np.asarray(recon_tar_nt_prewin, dtype=np.int32)
    recon_tar_nt_postwin = np.asarray(recon_tar_nt_postwin, dtype=np.int32)

    # derive the recon-rate target waveforms if not supplied
    recon_tar_grad = np.asarray(recon_tar_grad, dtype=np.float32)
    recon_tar_trj = np.asarray(recon_tar_trj, dtype=np.float32)
    recon_tar_nt_full = recon_tar_grad.shape[0]

    # trim to the characterization window (uniform across shots)
    recon_tar_nt = int(recon_tar_nt)
    recon_tar_dcf = np.asarray(recon_tar_dcf, dtype=np.float32)
    recon_src_grad = np.asarray(recon_src_grad, dtype=np.float32)
    recon_src_trj = np.asarray(recon_src_trj, dtype=np.float32)
    recon_src_dcf = np.asarray(recon_src_dcf, dtype=np.float32)

    # blip stuff
    tar_ofs_grad = np.asarray(tar_ofs_grad, dtype=np.float32)

    entries = {
        # --- general ---
        "name": name_codes,
        "dt_grad_us": int(dt_grad_us),
        "dt_adc_us":  int(dt_adc_us),
        "fov_x": float(fov_x),
        "fov_y": float(fov_y),
        "fov_z": float(fov_z),
        "res_x": float(res_x),
        "res_y": float(res_y),
        "res_z": float(res_z),
        "ndim": int(ndim),
        # --- general (target) ---
        "tar_num_shots": int(tar_num_shots),
        "tar_gmax": float(tar_gmax),
        "tar_smax": float(tar_smax),
        "tar_gmax_axis": float(tar_gmax_axis),
        "tar_smax_axis": float(tar_smax_axis),
        "tar_nx": int(tar_nx),
        "tar_ny": int(tar_ny),
        "tar_nz": int(tar_nz),
        "tar_kmax_x": int(tar_kmax_x),
        "tar_kmax_y": int(tar_kmax_y),
        "tar_kmax_z": int(tar_kmax_z),
        # --- for scanner (target) ---
        "tar_grad": tar_grad_scanner,
        "tar_nsamp": int(tar_nsamp_tot),
        "tar_nsamp_prewin": int(tar_nsamp_prewin),
        "tar_nsamp_postwin": int(tar_nsamp_postwin),
        # --- for scanner (source) ---
        "src_grad": src_grad_scanner,
        "src_nsamp": int(src_nsamp_tot),
        "src_nsamp_ofs": int(src_nsamp_ofs),
        "src_nsamp_calib": int(src_nsamp_calib),
        "src_npad_ofs": int(src_npad_ofs),
        "src_start_echo_trim": int(src_start_echo_trim),
        "src_end_echo_trim": int(src_end_echo_trim),
        "src_gmax": float(src_gmax),
        "src_smax": float(src_smax),
        "src_gmax_axis": float(src_gmax_axis),
        "src_smax_axis": float(src_smax_axis),
        "src_nx": int(src_nx),
        "src_ny": int(src_ny),
        # -- for scanner (target blip offset) --
        "tar_ofs_grad": tar_ofs_grad,
        "tar_ofs_gmax": float(tar_ofs_gmax),
        "tar_ofs_kmax": float(tar_ofs_kmax),
        "tar_ofs_nsamp": int(tar_ofs_grad.shape[0]),
        # --- target SMS metadata ----
        "tar_is_sms": 1 if tar_is_sms else 0,
        "tar_sms_slcgap": float(tar_sms_slcgap),
        "tar_sms_factor": int(tar_sms_factor),
        # --- for recon (target) ---
        "recon_tar_nt_full": int(recon_tar_nt_full),
        "recon_tar_nt": int(recon_tar_nt),
        "recon_tar_nt_prewin": recon_tar_nt_prewin,
        "recon_tar_nt_postwin": recon_tar_nt_postwin,
        "recon_tar_trj": recon_tar_trj,
        "recon_tar_grad": recon_tar_grad,
        "recon_tar_dcf": recon_tar_dcf,
        # --- for recon (source) ---
        "recon_src_nt_full": int(recon_src_grad.shape[0]),
        "recon_src_nt": int(recon_src_grad.shape[0]),
        "recon_src_grad": recon_src_grad,
        "recon_src_trj": recon_src_trj,
        "recon_src_dcf": recon_src_dcf,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    _write_container(path, entries)
    return path


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
@dataclass
class GradSpec:
    """Loaded gradspec contents as a struct for recon."""

    # general
    name: str
    dt_grad_us: int
    dt_adc_us: int
    fov_x: float
    fov_y: float
    fov_z: float
    res_x: float
    res_y: float
    res_z: float
    ndim: int
    # general (target)
    tar_num_shots: int
    tar_gmax: float
    tar_smax: float
    tar_gmax_axis: float
    tar_smax_axis: float
    tar_nx: int
    tar_ny: int
    tar_nz: int
    tar_kmax_x: int
    tar_kmax_y: int
    tar_kmax_z: int
    # scanner (target)
    tar_grad: Float[np.ndarray, "three nshot nsamp"]
    tar_nsamp: int
    tar_nsamp_prewin: int
    tar_nsamp_postwin: int
    # scanner (source)
    src_grad: Float[np.ndarray, "three nsamp"]
    src_nsamp: int
    src_nsamp_ofs: int
    src_nsamp_calib: int
    src_npad_ofs: int
    src_start_echo_trim: int
    src_end_echo_trim: int
    src_gmax: float
    src_smax: float
    src_gmax_axis: float
    src_smax_axis: float
    src_nx: int
    src_ny: int
    # scanner (target blip offset)
    tar_ofs_grad: Float[np.ndarray, "nsamp"]
    tar_ofs_gmax: float
    tar_ofs_kmax: float
    tar_ofs_nsamp: int
    # target SMS metadata
    tar_is_sms: int # 1 if True, 0 if False
    tar_sms_slcgap: float
    tar_sms_factor: int
    # recon (target)
    recon_tar_nt_full: int
    recon_tar_nt: int
    recon_tar_nt_prewin: Int[np.ndarray, "nshot"]
    recon_tar_nt_postwin: Int[np.ndarray, "nshot"]
    recon_tar_trj: Float[np.ndarray, "nt_full nshot ndim"]
    recon_tar_grad: Float[np.ndarray, "nt_full nshot ndim"]
    recon_tar_dcf: Float[np.ndarray, "nt_full nshot"]
    # recon (source)
    recon_src_nt_full: int
    recon_src_nt: int
    recon_src_grad: Float[np.ndarray, "nt two"]
    recon_src_trj: Float[np.ndarray, "nt two"]
    recon_src_dcf: Float[np.ndarray, "nt"]
    # raw dict of every entry, for anything not surfaced above
    raw: dict = field(default_factory=dict, repr=False)

    def __str__(self):
        pstr = "Gradspec Contents:"
        pstr += "\n- General:"
        pstr += f"\n\tname: {self.name}"
        pstr += f"\n\tdt_grad_us: {self.dt_grad_us} us"
        pstr += f"\n\tdt_adc_us: {self.dt_adc_us} us"
        pstr += f"\n\tfov_x: {self.fov_x} cm"
        pstr += f"\n\tfov_y: {self.fov_y} cm"
        pstr += f"\n\tfov_z: {self.fov_z} cm"
        pstr += f"\n\tres_x: {self.res_x} cm"
        pstr += f"\n\tres_y: {self.res_y} cm"
        pstr += f"\n\tres_z: {self.res_z} cm"
        pstr += f"\n\tndim: {self.ndim}"
        pstr += f"\n- General (target):"
        pstr += f"\n\ttar_num_shots: {self.tar_num_shots}"
        pstr += f"\n\ttar_gmax: {self.tar_gmax} G/cm"
        pstr += f"\n\ttar_smax: {self.tar_smax} G/cm/ms"
        pstr += f"\n\ttar_gmax_axis: {self.tar_gmax_axis} G/cm"
        pstr += f"\n\ttar_smax_axis: {self.tar_smax_axis} G/cm/ms"
        pstr += f"\n\ttar_nx: {self.tar_nx}"
        pstr += f"\n\ttar_ny: {self.tar_ny}"
        pstr += f"\n\ttar_nz: {self.tar_nz}"
        pstr += f"\n\ttar_kmax_x: {self.tar_kmax_x}"
        pstr += f"\n\ttar_kmax_y: {self.tar_kmax_y}"
        pstr += f"\n\ttar_kmax_z: {self.tar_kmax_z}"
        pstr += f"\n- Scanner Target:"
        pstr += f"\n\ttar_grad: {self.tar_grad.shape}, Max = {np.max(self.tar_grad)} G/cm"
        pstr += f"\n\ttar_nsamp: {self.tar_nsamp}"
        pstr += f"\n\ttar_nsamp_prewin: {self.tar_nsamp_prewin}"
        pstr += f"\n\ttar_nsamp_postwin: {self.tar_nsamp_postwin}"
        if self.tar_is_sms == 1:
            pstr += f"\n\ttar_is_sms: True"
            pstr += f"\n\t  tar_sms_slcgap: {self.tar_sms_slcgap} cm"
            pstr += f"\n\t  tar_sms_factor: {self.tar_sms_factor}"
        else:
            pstr += f"\n\ttar_is_sms: False"
        pstr += f"\n- Scanner Source:"
        pstr += f"\n\tsrc_grad: {self.src_grad.shape}, Max = {np.max(self.src_grad)} G/cm"
        pstr += f"\n\tsrc_nsamp: {self.src_nsamp}"
        pstr += f"\n\tsrc_nsamp_ofs: {self.src_nsamp_ofs}"
        pstr += f"\n\tsrc_nsamp_calib: {self.src_nsamp_calib}"
        pstr += f"\n\tsrc_npad_ofs: {self.src_npad_ofs}"
        pstr += f"\n\tsrc_start_echo_trim: {self.src_start_echo_trim}"
        pstr += f"\n\tsrc_end_echo_trim: {self.src_end_echo_trim}"
        pstr += f"\n\tsrc_gmax: {self.src_gmax} G/cm"
        pstr += f"\n\tsrc_smax: {self.src_smax} G/cm/ms"
        pstr += f"\n\tsrc_gmax_axis: {self.src_gmax_axis} G/cm"
        pstr += f"\n\tsrc_smax_axis: {self.src_smax_axis} G/cm/ms"
        pstr += f"\n\tsrc_nx: {self.src_nx}"
        pstr += f"\n\tsrc_ny: {self.src_ny}"
        pstr += f"\n- Scanner Blip Offset:"
        pstr += f"\n\ttar_ofs_grad: {self.tar_ofs_grad.shape}, Max = {np.max(self.tar_ofs_grad)}"
        pstr += f"\n\ttar_ofs_gmax: {self.tar_ofs_gmax} G/cm"
        pstr += f"\n\ttar_ofs_kmax: {self.tar_ofs_kmax} cycles/cm"
        pstr += f"\n\ttar_ofs_nsamp: {self.tar_ofs_nsamp}"
        pstr += f"\n- Recon Target:"
        pstr += f"\n\trecon_tar_nt_full: {self.recon_tar_nt_full}"
        pstr += f"\n\trecon_tar_nt: {self.recon_tar_nt}"
        pstr += f"\n\trecon_tar_nt_prewin: {self.recon_tar_nt_prewin}"
        pstr += f"\n\trecon_tar_nt_postwin: {self.recon_tar_nt_postwin}"
        pstr += f"\n\trecon_tar_trj: {self.recon_tar_trj.shape}"
        pstr += f"\n\trecon_tar_grad: {self.recon_tar_grad.shape}, Max = {np.max(self.recon_tar_grad)} G/cm"
        pstr += f"\n\trecon_tar_dcf: {self.recon_tar_dcf.shape}"
        pstr += f"\n- Recon Source:"
        pstr += f"\n\trecon_src_nt_full: {self.recon_src_nt_full}"
        pstr += f"\n\trecon_src_nt: {self.recon_src_nt}"
        pstr += f"\n\trecon_src_grad: {self.recon_src_grad.shape}, Max = {np.max(self.recon_src_grad)} G/cm"
        pstr += f"\n\trecon_src_trj: {self.recon_src_trj.shape}"
        pstr += f"\n\trecon_src_dcf: {self.recon_src_dcf.shape}"
        return pstr

    def plot(self, port: int = 0, show: bool = True):
        """
        Interactive Bokeh/Panel view of the calibration waveforms.

        Three stacked panels (Gx / Gy / Gz) show the scanner-rate source
        (green) and target (red) gradients laid out on a shared time axis,
        together with the target blip offset (orange, on Gx and Gy) and a
        reference RF sinc (black) for temporal context. TE is fixed at
        ``min(5 ms, te_min)`` where ``te_min`` places the source right after
        the RF + blip. Three sliders control the view:

        - ``Shot``: which target interleaf to display.
        - ``kx offset`` / ``ky offset`` [cycles/image]: integer k-space offset
          the blip imparts on Gx / Gy. The blip amplitude is scaled as
          ``tar_ofs_gmax * (k_offset / fov / tar_ofs_kmax)`` (fov in cm,
          ``tar_ofs_kmax`` in cycles/cm), with the slider range spanning the
          full achievable offset ``+/- round(tar_ofs_kmax * fov)``.

        Vertical dashed lines mark the source / target waveform starts and the
        source / target characterization-window boundaries.

        Parameters
        ----------
        port : int
            Port for ``pn.serve`` (0 picks a free port).
        show : bool
            If True, serve the app (blocking) and open a browser. If False,
            just return the Panel layout (useful for embedding/testing).

        Returns
        -------
        panel.viewable.Viewable
            The Panel layout.
        """
        import panel as pn
        from bokeh.layouts import column as bk_column, row as bk_row
        from bokeh.models import Span
        from bokeh.plotting import figure

        pn.extension()

        dt_ms = self.dt_grad_us / 1000.0
        T_RF_US = 2000
        T_RF_CENTER_US = T_RF_US // 2
        AXES = ["Gx", "Gy", "Gz"]
        FIG_H = 220  # per-panel gradient height; trajectory uses 3x this (square)
        FIG_W = 900

        # reference RF sinc (isocenter at T_RF_CENTER), plotted on Gx only
        nsamp_rf = int(T_RF_US / self.dt_grad_us)
        t_rf = np.arange(nsamp_rf) * dt_ms
        rf = np.sinc(np.linspace(-2, 2, nsamp_rf))

        # target blip offset shape (normalized [0,1]), sits right after RF.
        # per-axis amplitude is set by the kx/ky sliders below.
        t_blip = (T_RF_US / 1000.0) + np.arange(self.tar_ofs_nsamp) * dt_ms

        # sample time bases (ms), relative to each waveform's own start
        t_src_rel = np.arange(self.src_nsamp) * dt_ms
        t_tar_rel = np.arange(self.tar_nsamp) * dt_ms

        # TE is fixed (no slider): source must start after RF + blip.
        te_min_ms = (T_RF_CENTER_US + self.tar_ofs_nsamp * self.dt_grad_us) / 1000.0
        te_ms = max(5.0, te_min_ms)

        # absolute waveform start times (ms) and characterization windows
        src_start = (T_RF_US - T_RF_CENTER_US) / 1000.0 + te_ms
        tar_start = src_start + self.src_nsamp_ofs * dt_ms
        src_win0 = src_start + self.src_nsamp_ofs * dt_ms
        src_win1 = src_win0 + self.src_nsamp_calib * dt_ms
        tar_win0 = tar_start + self.tar_nsamp_prewin * dt_ms
        tar_win1 = tar_start + (self.tar_nsamp - self.tar_nsamp_postwin) * dt_ms

        # blip offset slider range: max achievable k-offset in cycles/image
        # (tar_ofs_kmax is cycles/cm; fov is cm -> cycles/image = kmax * fov)
        fov = (self.fov_x, self.fov_y)
        kx_max = int(round(self.tar_ofs_kmax * self.fov_x))
        ky_max = int(round(self.tar_ofs_kmax * self.fov_y))

        # expected blip kmaxes
        kx_max_expect = (np.abs(self.tar_kmax_x - ((self.src_nx - 1) // 2))).item() + self.src_npad_ofs 
        ky_max_expect = (np.abs(self.tar_kmax_y - ((self.src_ny - 1) // 2))).item() + self.src_npad_ofs 
        assert kx_max_expect <= kx_max, f"Expected kx_max {kx_max_expect} is greater than actual kx_max {kx_max}"
        assert ky_max_expect <= ky_max, f"Expected ky_max {ky_max_expect} is greater than actual ky_max {ky_max}"

        shot = pn.widgets.IntSlider(
            name="Shot", start=0, end=max(self.tar_num_shots - 1, 0), value=0
        )
        kx = pn.widgets.IntSlider(
            name="kx offset [cycles/image]", start=-kx_max_expect, end=kx_max_expect, value=0
        )
        ky = pn.widgets.IntSlider(
            name="ky offset [cycles/image]", start=-ky_max_expect, end=ky_max_expect, value=0
        )

        t_max = max(t_src_rel.max() + src_start, t_tar_rel.max() + tar_start)

        # pre-allocate the concatenated [blip | target] gradient (2 axes, time-major)
        # used to integrate the target k-space trajectory including the blip offset
        blip_pad = np.zeros((2, self.tar_ofs_nsamp), dtype=float)
        grad_tar_cat = np.concatenate([blip_pad, self.tar_grad[:2, 0].copy(), blip_pad], axis=1)

        # trj for src grad as 2D scatter mesh
        src_kxmax = (self.src_nx - 1) // 2
        src_kymax = (self.src_ny - 1) // 2
        trj_src_xx, trj_src_yy = np.meshgrid(
            np.arange(self.src_nx) - src_kxmax,
            np.arange(self.src_ny) - src_kymax,
        )
        trj_src = np.stack((trj_src_xx.flatten(), trj_src_yy.flatten()), axis=1)

        # gmax on plot
        gmax = max(self.src_gmax_axis, self.tar_gmax_axis) * 1.08

        def _vline(fig, x, color):
            fig.add_layout(
                Span(
                    location=x,
                    dimension="height",
                    line_color=color,
                    line_dash="dashed",
                    line_alpha=0.6,
                )
            )

        def _blip_scale(k_cycles_image, dim):
            # gradient amplitude that yields k_cycles_image of offset on this axis
            if self.tar_ofs_kmax == 0:
                return 0.0
            return self.tar_ofs_gmax * (k_cycles_image / fov[dim] / self.tar_ofs_kmax)

        @pn.depends(shot.param.value, kx.param.value, ky.param.value)
        def _view(shot_idx, kx_off, ky_off):
            blip_amp = (_blip_scale(kx_off, 0), _blip_scale(ky_off, 1))

            # --- 3x1 stacked gradient panels (Gx / Gy / Gz) ---
            figs = []
            shared_x = None
            for ax in range(3):
                p = figure(
                    height=FIG_H,
                    width=FIG_W,
                    title=AXES[ax],
                    x_axis_label="time [ms]" if ax == 2 else None,
                    y_axis_label=f"{AXES[ax]} [G/cm]",
                    y_range=(-gmax, gmax),
                )
                if shared_x is None:
                    shared_x = p.x_range
                else:
                    p.x_range = shared_x

                p.line(src_start + t_src_rel, self.src_grad[ax], color="green", legend_label="source")
                p.line(tar_start + t_tar_rel, self.tar_grad[ax, shot_idx], color="red", legend_label="target")
                if ax == 0:
                    p.line(t_rf, rf, color="black", alpha=0.5, legend_label="RF (ref)")
                # blip offset on Gx and Gy, scaled by the requested k-offset
                if ax in (0, 1):
                    p.line(t_blip, self.tar_ofs_grad * blip_amp[ax], color="orange", legend_label="blip offset")
                    p.line(t_blip - t_blip.min() + t_max, self.tar_ofs_grad * blip_amp[ax] * -1, color="orange")

                for x, c in ((src_start, "green"), (src_win0, "green"), (src_win1, "green")):
                    _vline(p, x, c)
                for x, c in ((tar_start, "red"), (tar_win0, "red"), (tar_win1, "red")):
                    _vline(p, x, c)

                p.legend.location = "top_right"
                p.legend.click_policy = "hide"
                p.x_range.start = -1.0
                p.x_range.end = t_max * 1.25
                figs.append(p)

            # --- target k-space trajectory (blip + target) + source grid ---
            this_grad_tar = np.copy(grad_tar_cat)
            this_grad_tar[0, :self.tar_ofs_nsamp] = self.tar_ofs_grad * blip_amp[0]
            this_grad_tar[1, :self.tar_ofs_nsamp] = self.tar_ofs_grad * blip_amp[1]
            this_grad_tar[0, -self.tar_ofs_nsamp:] = self.tar_ofs_grad * blip_amp[0] * -1
            this_grad_tar[1, -self.tar_ofs_nsamp:] = self.tar_ofs_grad * blip_amp[1] * -1
            this_grad_tar[:, self.tar_ofs_nsamp:-self.tar_ofs_nsamp] = self.tar_grad[:2, shot_idx]
            trj_tar = integrate.cumulative_trapezoid(this_grad_tar, dx=dt_ms, axis=1, initial=0) * GAMMABAR
            trj_tar[0] = trj_tar[0] * self.fov_x
            trj_tar[1] = trj_tar[1] * self.fov_y

            ptraj = figure(
                height=FIG_H * 3,
                width=FIG_H * 3,  # square box, full height of the gradient stack
                title="k-space trajectory [cycles/image]",
                x_axis_label="kx [cycles/image]",
                y_axis_label="ky [cycles/image]",
                x_range=(-src_kxmax * 1.4, src_kxmax * 1.4),
                y_range=(-src_kymax * 1.4, src_kymax * 1.4),
            )
            ptraj.scatter(trj_src[:, 0], trj_src[:, 1], size=2, color="green", alpha=0.3, legend_label="source")
            ptraj.line(trj_tar[0], trj_tar[1], color="red", legend_label="target", line_width=1.5)
            ptraj.legend.location = "top_right"
            ptraj.legend.click_policy = "hide"

            # gradient 3x1 stack on the left, trajectory (full height) on the right
            return bk_row(bk_column(*figs), ptraj)

        layout = pn.Column("## Gradspec calibration waveforms", pn.Row(shot, kx, ky), _view)
        if show:
            pn.serve(layout, port=port, show=True)
        return layout

def load_gradspec(path: Union[str, Path]) -> GradSpec:
    """
    Load a gradspec container file into a :class:`GradSpec` struct.

    Parameters
    ----------
    path : str or Path
        Path to a ``.dat`` file written by :func:`save_gradspec`.

    Returns
    -------
    GradSpec
        The loaded contents.
    """
    raw = _read_container(path)

    def _require(name):
        try:
            return raw[name]
        except KeyError:
            raise KeyError(
                f"gradspec entry '{name}' is missing from {path}. The file may be "
                f"an incompatible or outdated gradspec (expected version {VERSION})."
            ) from None

    def scalar(name):
        return _require(name).item()

    def array(name):
        return np.array(_require(name))

    return GradSpec(
        name=_decode_name(_require("name")),
        dt_grad_us=scalar("dt_grad_us"),
        dt_adc_us=scalar("dt_adc_us"),
        fov_x=scalar("fov_x"),
        fov_y=scalar("fov_y"),
        fov_z=scalar("fov_z"),
        res_x=scalar("res_x"),
        res_y=scalar("res_y"),
        res_z=scalar("res_z"),
        ndim=scalar("ndim"),
        tar_num_shots=scalar("tar_num_shots"),
        tar_gmax=scalar("tar_gmax"),
        tar_smax=scalar("tar_smax"),
        tar_gmax_axis=scalar("tar_gmax_axis"),
        tar_smax_axis=scalar("tar_smax_axis"),
        tar_nx=scalar("tar_nx"),
        tar_ny=scalar("tar_ny"),
        tar_nz=scalar("tar_nz"),
        tar_kmax_x=scalar("tar_kmax_x"),
        tar_kmax_y=scalar("tar_kmax_y"),
        tar_kmax_z=scalar("tar_kmax_z"),
        tar_grad=array("tar_grad"),
        tar_nsamp=scalar("tar_nsamp"),
        tar_nsamp_prewin=scalar("tar_nsamp_prewin"),
        tar_nsamp_postwin=scalar("tar_nsamp_postwin"),
        src_grad=array("src_grad"),
        src_nsamp=scalar("src_nsamp"),
        src_nsamp_ofs=scalar("src_nsamp_ofs"),
        src_nsamp_calib=scalar("src_nsamp_calib"),
        src_npad_ofs=scalar("src_npad_ofs"),
        src_start_echo_trim=scalar("src_start_echo_trim"),
        src_end_echo_trim=scalar("src_end_echo_trim"),
        src_gmax=scalar("src_gmax"),
        src_smax=scalar("src_smax"),
        src_gmax_axis=scalar("src_gmax_axis"),
        src_smax_axis=scalar("src_smax_axis"),
        src_nx=scalar("src_nx"),
        src_ny=scalar("src_ny"),
        tar_ofs_grad=array("tar_ofs_grad"),
        tar_ofs_gmax=scalar("tar_ofs_gmax"),
        tar_ofs_kmax=scalar("tar_ofs_kmax"),
        tar_ofs_nsamp=scalar("tar_ofs_nsamp"),
        tar_is_sms=scalar("tar_is_sms"),
        tar_sms_slcgap=scalar("tar_sms_slcgap"),
        tar_sms_factor=scalar("tar_sms_factor"),
        recon_tar_nt_full=scalar("recon_tar_nt_full"),
        recon_tar_nt=scalar("recon_tar_nt"),
        recon_tar_nt_prewin=array("recon_tar_nt_prewin"),
        recon_tar_nt_postwin=array("recon_tar_nt_postwin"),
        recon_tar_trj=array("recon_tar_trj"),
        recon_tar_grad=array("recon_tar_grad"),
        recon_tar_dcf=array("recon_tar_dcf"),
        recon_src_nt_full=scalar("recon_src_nt_full"),
        recon_src_nt=scalar("recon_src_nt"),
        recon_src_grad=array("recon_src_grad"),
        recon_src_trj=array("recon_src_trj"),
        recon_src_dcf=array("recon_src_dcf"),
        raw=raw,
    )


def trim_reads_gradspec_array(x: torch.Tensor, gs: GradSpec, time_axis: int = 0, shot_axis: int = 1, shot_slc: slice = slice(None)):
    """
    Trim pre/postwinders from an array along readout dimension, which may vary per shot.
    Do this in-place.
    """
    
    dataslc = [slice(None,)] * x.ndim
    nt = gs.recon_tar_nt
    nt_pre = gs.recon_tar_nt_prewin
    nshot = gs.tar_num_shots
    no_shot_var = np.all(nt_pre == nt_pre[0])

    if no_shot_var:
        dataslc[time_axis] = slice(nt_pre[0].item(), nt_pre[0].item() + nt)
    else:
        # remove per-shot pre/postwinders
        outslc = [slice(None,)] * x.ndim
        outslc[time_axis] = slice(0, nt)
        shots = np.arange(nshot)[shot_slc]
        for i, shot in enumerate(shots):
            dataslc[shot_axis] = slice(i, i+1)
            dataslc[time_axis] = slice(nt_pre[shot].item(), nt_pre[shot].item() + nt)
            outslc[shot_axis] = slice(i, i+1)
            tmp = x[tuple(dataslc)].clone()
            x[tuple(outslc)] = tmp
        # final slice
        dataslc = [slice(None,)] * x.ndim
        dataslc[time_axis] = slice(0, nt)
    
    return x[tuple(dataslc)].contiguous()
