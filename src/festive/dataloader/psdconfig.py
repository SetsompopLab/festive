import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from warnings import warn

import yaml

class MriVendor(Enum):
    SIEMENS = "siemens"
    GE = "ge"

class PSDType(Enum):
    FESTIVE = "festive"
    GRE = "gre"

class ScanPlane(Enum):
    AXIAL = "axial"
    CORONAL = "coronal"
    SAGITTAL = "sagittal"
    OBLIQUE = "oblique"
    THREEPLANE = "threeplane"
    UNKNOWN = "unknown"


class ScanDir(Enum):
    # Uses the RAS coordinate system convention
    R = "+x"
    L = "-x"
    A = "+y"
    P = "-y"
    S = "+z"
    I = "-z"  # noqa : E741
    UNKNOWN = "unknown"


class PSDBlockType(Enum):
    DUMMY = 0
    SOURCE = 1
    TARGET = 2
    FID = 3  # leading source FID calibration shot (zero gradients)


@dataclass
class PSDCoords:
    ndim: int = 2 # [2 or 3], dimensionality of the target acquisition
    fov: list = field(default_factory=lambda: []) # [mm]
    res: list = field(default_factory=lambda: []) # [mm]
    slcpos: list = field(default_factory=lambda: []) # [mm]
    isopos: list = field(default_factory=lambda: []) # [mm]
    rotations: list = field(default_factory=lambda: []) # [deg]
    freq_dir: str = ""
    phase_dir: str = ""
    slice_dir: str = ""
    inplane_rot: float = 0.0 # [degrees], from logical to physical
    slcnormal: list = field(default_factory=lambda: [0.0, 0.0, 1.0]) # [norm vec]
    rot_order: str = "xyz" # order of rotations, string ordering of x, y, z


@dataclass
class PSDHeader:
    """
    Shared attributes of all PSDs
    """
    psd: str = ""  # base PSD
    desc: str = ""  # what sequence is called on scanner UI
    archive_path: str = ""  # path to the archive file
    plane: str = ""  # scan plane
    base_plane: str = ""  # base plane, for oblique scans
    vendor: str = MriVendor.GE.value
    system: str = ""  # system name
    B0: float = 0.0  # B0 field strength in T
    te: float = 0.0  # echo time, seconds
    tr: float = 0.0 # [s]
    fa: float = 0.0  # degrees
    bw: float = 0.0  # kHz
    dt: float = 0.0  # sampling rate, in seconds
    scan_time: float = 0.0 # [s]
    Nslc: int = 0  # number of slices
    dslc: float = 0  # slice thickness in mm
    dslc_spacing: float = 0  # slice spacing in mm
    z0x: float = 0.0 # [m], for system coco offset
    z0y: float = 0.0 # [m], for system coco offset
    z0x_dev: float = 0.0 # [m], for system coco offset, deviation from vendor correct
    z0y_dev: float = 0.0 # [m], for system coco offset, deviation from vendor correct
    coord: PSDCoords = field(default_factory=lambda: PSDCoords())
    op: dict = field(default_factory=lambda: {})

@dataclass
class PSDOpFestive:
    """
    UI parameters for the festive sequence
    """
    # Raw
    gradspec_id: int = 0
    rfspoil_enable: int = 0
    gradspoil_enable: int = 0
    skopetrig_enable: int = 0
    skopetrig_delay: int = 0 
    ndummy_tr: int = 0
    enable_src: int = 0
    enable_fid_cal: int = 0
    enable_src_dp: int = 0
    src_ry: int = 0
    src_nfs: int = 0
    enable_tar: int = 0
    tar_first_shot_only: int = 0
    enable_tar_caipi_offsets: int = 0
    tar_navg: int = 0 
    tar_nofs_x: int = 0
    tar_nofs_y: int = 0
    tar_gx_scale_pct: int = 100
    tar_gy_scale_pct: int = 100
    tar_gz_scale_pct: int = 100

@dataclass
class PSDHeaderFestive(PSDHeader):
    op: PSDOpFestive = field(default_factory=lambda: PSDOpFestive())


def load_header(data_path: str) -> PSDHeader:
    """
    Load a PSD header from a JSON or YAML file.

    Args:
        data_class (PSDHeader): The class type to instantiate.
        data_path (str or Path): The path to the JSON or YAML file containing the header

    Returns:
        PSDHeader: An instance of the specified data class populated with the data from the file.
    """

    if isinstance(data_path, Path):
        data_path = str(data_path)

    if data_path.endswith(".json"):
        with open(data_path, "r") as f:
            data = json.load(f)
    elif data_path.endswith(".yaml") or data_path.endswith(".yml"):
        with open(data_path, "r") as f:
            data = yaml.safe_load(f)
    else:
        raise ValueError("Unsupported header file format")

    # check psd field
    if data["psd"].lower() == PSDType.FESTIVE.value.lower():
        out = PSDHeaderFestive(**data)
        out.op = PSDOpFestive(**data.get("op", {}))
        out.coord = PSDCoords(**data.get("coord", {}))
    else:
        warn(f"Loading unknown PSD type: {data['psd']}")
        out = PSDHeader(**data)
        out.coord = PSDCoords(**data.get("coord", {}))

    return out
