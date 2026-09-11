"""
GE FESTIVE header extraction: scanner identity, geometry/orientation, and the
opuser0..21 -> PSDOpFestive mapping.

GRADSPEC-derived fields (coord.fov, coord.res, coord.ndim, dt/bw cross-check)
are populated by the caller in ``ge/extract.py``, once the GRADSPEC has been
loaded -- same division of labor as the Siemens loader.
"""

import numpy as np
from loguru import logger

from ..psdconfig import PSDHeaderFestive, PSDType, ScanDir, ScanPlane, MriVendor


def _getop(archive_header: dict, opint: int) -> int:
    """Read `rdb_hdr_image.user{opint}`, requiring a finite, integral value."""
    key = f"user{opint}"
    if key not in archive_header["rdb_hdr_image"]:
        raise ValueError(f"Archive header is missing rdb_hdr_image.{key}")
    raw = archive_header["rdb_hdr_image"][key]
    val = float(raw)
    if not np.isfinite(val):
        raise ValueError(f"opuser{opint} is not finite: {raw}")
    if not val.is_integer():
        raise ValueError(f"opuser{opint} is not integral: {raw}")
    return int(val)


def extract_header_ge(archive_header: dict, verbose: bool = False) -> PSDHeaderFestive:
    """
    Extract a PSDHeaderFestive from a GE archive's raw header dict
    (``GERecon.Archive.Header()``).
    """

    header = PSDHeaderFestive()

    header.psd = archive_header["rdb_hdr_image"]["psdname"].split("/")[-1]
    if header.psd.lower() != PSDType.FESTIVE.value.lower():
        raise ValueError(f"Archive has unknown PSD type for GE FESTIVE loader: {header.psd}")
    header.psd = PSDType.FESTIVE.value.lower()

    header.desc = archive_header["rdb_hdr_series"]["se_desc"]
    header.vendor = MriVendor.GE.value
    header.system = archive_header["rdb_hdr_exam"]["uniq_sys_id"]
    header.te = float(archive_header["rdb_hdr_image"]["te"]) * 1e-6  # us -> s
    header.fa = archive_header["rdb_hdr_image"]["mr_flip"]  # deg
    header.B0 = archive_header["rdb_hdr_tool"]["toolsdataInfo"]["mrCfg"]["fieldStrength"] * 1e-4  # G -> T
    header.bw = archive_header["rdb_hdr_image"]["vbw"]  # kHz
    header.Nslc = int(archive_header["rdb_hdr_image"]["slquant"])
    header.dslc = archive_header["rdb_hdr_image"]["slthick"]  # mm
    header.dslc_spacing = archive_header["rdb_hdr_image"]["scanspacing"]  # mm
    header.scan_time = archive_header["rdb_hdr_image"]["sctime"] * 1e-6  # us -> s
    nshot = max(header.Nslc * archive_header["rdb_hdr_image"]["imgrx"], 1)
    header.tr = header.scan_time / nshot  # s, informational only

    # z0x / z0y
    if header.system == "00BWHMAGNUS007MR":
        header.z0x = 0.133
        header.z0y = 0.130
        header.z0x_dev = 0.000
        header.z0y_dev = 0.000
        logger.info(f"Detected BWH MAGNUS, setting z0x={header.z0x}, z0y={header.z0y}, z0x_dev={header.z0x_dev}, z0y_dev={header.z0y_dev}")

    # --- scan plane / orientation (ported from the legacy GE loader) ---
    plane = archive_header["rdb_hdr_image"]["plane"]
    if plane == 2:
        header.plane = ScanPlane.AXIAL.value
    elif plane == 4:
        header.plane = ScanPlane.SAGITTAL.value
    elif plane == 8:
        header.plane = ScanPlane.CORONAL.value
    elif plane == 16:
        header.plane = ScanPlane.OBLIQUE.value
    elif plane == 32:
        header.plane = ScanPlane.THREEPLANE.value
    else:
        header.plane = ScanPlane.UNKNOWN.value
        logger.warning(f"Unknown scan plane value {plane}, defaulting to UNKNOWN")
    header.base_plane = header.plane

    slstart = archive_header["rdb_hdr_series"]["start_loc"]  # mm
    slend = archive_header["rdb_hdr_series"]["end_loc"]  # mm
    slcenter = (slstart + slend) / 2
    slcpos = slstart + np.arange(header.Nslc) * (header.dslc + header.dslc_spacing)
    slcpos = np.round(slcpos, 3)

    ctr_A = archive_header["rdb_hdr_image"]["ctr_A"]  # mm
    ctr_R = archive_header["rdb_hdr_image"]["ctr_R"]  # mm
    ctr_S = archive_header["rdb_hdr_image"]["ctr_S"]  # mm
    freq_dir = archive_header["rdb_hdr_image"]["freq_dir"]

    if header.plane == ScanPlane.AXIAL.value:
        isopos = np.array([ctr_R, ctr_A, slcenter])
        header.coord.slice_dir = ScanDir.S.value
        if freq_dir == 1:
            header.coord.freq_dir = ScanDir.R.value
            header.coord.phase_dir = ScanDir.A.value
        elif freq_dir == 2:
            header.coord.freq_dir = ScanDir.P.value
            header.coord.phase_dir = ScanDir.R.value
        else:
            logger.error(f"Unexpected frequency direction {freq_dir} for axial plane. Expected 1 or 2.")
            header.coord.freq_dir = ScanDir.UNKNOWN.value
            header.coord.phase_dir = ScanDir.UNKNOWN.value
    elif header.plane == ScanPlane.SAGITTAL.value:
        isopos = np.array([slcenter, ctr_A, ctr_S])
        header.coord.slice_dir = ScanDir.R.value
        if freq_dir == 1:
            header.coord.freq_dir = ScanDir.A.value
            header.coord.phase_dir = ScanDir.S.value
        elif freq_dir == 2:
            header.coord.freq_dir = ScanDir.I.value
            header.coord.phase_dir = ScanDir.A.value
        else:
            logger.error(f"Unexpected frequency direction {freq_dir} for sagittal plane. Expected 1 or 2.")
            header.coord.freq_dir = ScanDir.UNKNOWN.value
            header.coord.phase_dir = ScanDir.UNKNOWN.value
    elif header.plane == ScanPlane.CORONAL.value:
        isopos = np.array([ctr_R, slcenter, ctr_S])
        header.coord.slice_dir = ScanDir.A.value
        if freq_dir == 1:
            header.coord.freq_dir = ScanDir.L.value
            header.coord.phase_dir = ScanDir.S.value
        elif freq_dir == 2:
            header.coord.freq_dir = ScanDir.S.value
            header.coord.phase_dir = ScanDir.R.value
        else:
            logger.error(f"Unexpected frequency direction {freq_dir} for coronal plane. Expected 1 or 2.")
            header.coord.freq_dir = ScanDir.UNKNOWN.value
            header.coord.phase_dir = ScanDir.UNKNOWN.value
    else:
        # Oblique/threeplane/unknown: the legacy GE loader never resolved
        # freq/phase/slice dir for these either -- carried over, not a new gap.
        logger.error(f"Unsupported scan plane for orientation: {header.plane}. Coordinates undefined.")
        isopos = np.array([0.0, 0.0, 0.0])
        header.coord.freq_dir = ScanDir.UNKNOWN.value
        header.coord.phase_dir = ScanDir.UNKNOWN.value
        header.coord.slice_dir = ScanDir.UNKNOWN.value

    if abs(slcpos[-1] - slend) > 0.1:
        logger.error(f"calculated slcpos[-1] = {slcpos[-1]} != slc end = {slend}")
    header.coord.slcpos = slcpos.tolist()
    header.coord.isopos = isopos.tolist()

    x_axis_rot = archive_header["rdb_hdr_image"]["x_axis_rot"]
    y_axis_rot = archive_header["rdb_hdr_image"]["y_axis_rot"]
    z_axis_rot = archive_header["rdb_hdr_image"]["z_axis_rot"]
    header.coord.rotations = [x_axis_rot, y_axis_rot, z_axis_rot]

    # --- opuser0..21 -> PSDOpFestive ---
    header.op.rfspoil_enable = _getop(archive_header, 0)
    header.op.gradspoil_enable = _getop(archive_header, 1)
    header.op.skopetrig_enable = _getop(archive_header, 2)
    header.op.skopetrig_delay = _getop(archive_header, 3)
    header.op.ndummy_tr = _getop(archive_header, 4)
    header.op.gradspec_id = _getop(archive_header, 5)
    header.op.enable_src = _getop(archive_header, 6)
    header.op.enable_src_dp = _getop(archive_header, 7)
    header.op.src_ry = _getop(archive_header, 8)
    header.op.src_nfs = _getop(archive_header, 9)
    header.op.enable_tar = _getop(archive_header, 10)
    header.op.tar_first_shot_only = _getop(archive_header, 11)
    header.op.enable_tar_caipi_offsets = _getop(archive_header, 12)
    header.op.tar_navg = _getop(archive_header, 13)
    header.op.tar_nofs_x = _getop(archive_header, 14)
    header.op.tar_nofs_y = _getop(archive_header, 15)
    header.op.tar_gx_scale_pct = _getop(archive_header, 16)
    header.op.tar_gy_scale_pct = _getop(archive_header, 17)
    header.op.tar_gz_scale_pct = _getop(archive_header, 18)
    # NOTE: unused params
    # header.op.tar_extragap_us = _getop(archive_header, 19)
    # header.op.fatsat_every_n = _getop(archive_header, 20)
    # opuser21 was appended after the GE-only block, so archives predating the
    # source FID calibration simply carry an unset (0) field here.
    header.op.enable_fid_cal = _getop(archive_header, 21)

    if verbose:
        logger.info(f"Extracted GE FESTIVE header:")
        for key, value in header.__dict__.items():
            if isinstance(value, list):
                value = ", ".join(map(str, value))
            logger.info(f"{key}: {value}")

    return header
