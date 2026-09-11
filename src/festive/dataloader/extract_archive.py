"""
Wrapper to extract archives using module depending on vendor.
"""

import os
from pathlib import Path
from typing import Optional, Tuple, Union
from torch import Tensor

from .psdconfig import MriVendor


def get_latest_archive(series_folder: Union[str, Path]) -> Tuple[MriVendor, bool, Path]:
    """
    Find the path to the latest archive in the series folder.
    The archive is expected to be in the format ScanArchive_650723PSYMR_YYYYMMDD_HHMMSS.h5.

    Parameters
    ----------
    series_folder : str
        Path to the series folder containing the archive files.

    Returns
    -------
    str
        Path to the latest archive file.
    """

    if isinstance(series_folder, Path):
        series_folder = str(series_folder)

    # if ends in .h5, return as is
    input_is_file = (os.path.isfile(series_folder))
    if input_is_file:
        if series_folder.endswith(".h5"):
            return MriVendor.GE, input_is_file, Path(series_folder).expanduser().resolve()
        elif series_folder.endswith(".dat") and os.path.isfile(series_folder):
            return MriVendor.SIEMENS, input_is_file, Path(series_folder).expanduser().resolve()
        else:
            raise ValueError(f"Expected .h5 or .dat type for supplied file but got: {series_folder}")

    h5_files = [
        os.path.join(series_folder, f) for f in os.listdir(series_folder) if f.endswith(".h5")
    ]
    dat_files = [
        os.path.join(series_folder, f) for f in os.listdir(series_folder) if f.endswith(".dat")
    ]
    if len(h5_files) > 0:
        time_strs = ["".join(f.split("_")[-2:]).split(".")[0] for f in h5_files]
        latest_time_idx = time_strs.index(max(time_strs))
        latest_h5 = h5_files[latest_time_idx]
        return MriVendor.GE, input_is_file, Path(latest_h5).expanduser().resolve()
    if len(dat_files) > 0:
        assert len(dat_files) == 1, "Expected only one .dat file for siemens"
        return MriVendor.SIEMENS, input_is_file, Path(dat_files[0]).expanduser().resolve()


def setup_paths(
    series_or_folder: Union[str, Path],
    gradspec_file: Union[str, Path],
    out_folder: Optional[str] = None,
    reprocess: bool = False,
    verbose: bool = True,
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], MriVendor]:
    """
    Default path preferences.
    """

    vendor, input_is_file, arch = get_latest_archive(series_or_folder)

    if out_folder is None:
        if input_is_file and vendor == MriVendor.SIEMENS:
            # convention for siemens dat files
            out_folder = arch.parent / arch.name.split(".")[0].split("meas_")[-1]
        else:
            out_folder = arch.parent
    else:
        out_folder = Path(out_folder).expanduser().resolve()

    if (not reprocess) and (out_folder / "header.yaml").exists():
        if verbose:
            print(f"Data already exists in {out_folder}. Skipping extraction.")
        return None, None, str(out_folder), None, vendor

    log_path = out_folder / "extract.log"
    if log_path.exists():
        log_path.unlink()

    return str(arch), str(gradspec_file), str(out_folder), str(log_path), vendor

def extract_festive_archive(
    series_or_folder: Union[str, Path],
    gradspec_file: Union[str, Path],
    out_folder: Optional[Union[str, Path]] = None,
    reprocess: bool = False,
    verbose: bool = True,
    compress_coil_thresh: Optional[Union[int, float]] = None,
    coil_comp_mat: Optional[Tensor] = None,
    noise_whiten_data: bool = False,
) -> str:
    """
    Wrapper to extract festive data from archive, regardless of vendor.

    Parameters
    ----------
    series_or_folder : str
        Path to the series or folder containing the archive files.
    gradspec_file : str
        Path to the gradspec file for the festive scan.
    out_folder : str
        Path to the output folder where the extracted data will be saved.
    reprocess : bool, optional
        If True, reprocess the data even if it already exists, by default False.
    verbose : bool, optional
        If True, print verbose output, by default True.
    compress_coil_thresh : int, optional
        Threshold for compressing coils, by default None.
        Int: number of coils to keep.
        Float: percentage of SVD energy of coils to preserve.
    coil_comp_mat : torch.Tensor, optional
        If provided, use this matrix to compress the coils. Default is None.
    noise_whiten_data : bool, optional
        If True, noise whiten the data, by default False.
    """

    arch, gs_path, out_folder, log_path, vendor = setup_paths(series_or_folder, gradspec_file, out_folder, reprocess, verbose)

    if arch is None:
        return out_folder

    if vendor == MriVendor.SIEMENS:
        from .siemens import extract_ksp_festive_siemens
        extract_ksp_festive_siemens(
            Path(arch), Path(gs_path), Path(out_folder),
            verbose=verbose,
            compress_coil_thresh=compress_coil_thresh,
            coil_comp_mat=coil_comp_mat,
            noise_whiten_data=noise_whiten_data,
        )
        return out_folder

    if vendor == MriVendor.GE:
        from .ge import extract_ksp_festive_ge
        extract_ksp_festive_ge(
            Path(arch), Path(gs_path), Path(out_folder),
            verbose=verbose,
            compress_coil_thresh=compress_coil_thresh,
            coil_comp_mat=coil_comp_mat,
            noise_whiten_data=noise_whiten_data,
        )
        return out_folder

    raise NotImplementedError(f"Festive extraction not implemented for vendor: {vendor}")
