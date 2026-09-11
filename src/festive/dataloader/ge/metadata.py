"""
GE FESTIVE raw-control metadata (version 3 only).

FESTGRE's versions 1 and 2 (readpolarity/phasepolarity/spare byte) are not
handled here -- FESTIVE requires version 3, which replaces those three bytes
with signed gx/gy/gz gradient-scale bytes.
"""

import numpy as np
import pandas as pd

from ..psdconfig import PSDBlockType

# Noncontiguous byte indices into the raw control payload, same as the old
# GE loader (see ks_loaddab() lineage) -- offset by -2 from the documented
# byte offsets.
BYTE_INDS = np.array([
    2, 3, 4, 5, 6, 7,
    14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
]) - 2

REQUIRED_VERSION = 3

FESTIVE_METADATA_DTYPE = np.dtype([
    ("blocktype", "u1"),
    ("average", "i1"),
    ("slloc", ">i2"),
    ("shot", ">i2"),
    ("vol_rep", ">i2"),
    ("kx", ">i2"),
    ("ky", ">i2"),
    ("delay_ofs", ">i2"),
    ("wavestate_x", "i1"),
    ("wavestate_y", "i1"),
    ("gx_scale", "i1"),
    ("gy_scale", "i1"),
    ("gz_scale", "i1"),
    ("version", "u1"),
])

_BLOCKTYPE_MAP = {
    PSDBlockType.DUMMY.value: PSDBlockType.DUMMY.value,
    PSDBlockType.SOURCE.value: PSDBlockType.SOURCE.value,
    PSDBlockType.TARGET.value: PSDBlockType.TARGET.value,
    PSDBlockType.FID.value: PSDBlockType.FID.value,
}


def decode_festive_metadata_v3(meta: np.ndarray, seq_inds: np.ndarray) -> pd.DataFrame:
    """
    Decode the 20-byte FESTIVE version-3 metadata record for every acquired frame.

    Parameters
    ----------
    meta : np.ndarray
        Raw control payload bytes, shape (N, >=28), dtype=int8.
    seq_inds : np.ndarray
        Raw control `sequenceNumber` for each row, shape (N,).

    Returns
    -------
    pd.DataFrame
        One row per frame with columns: blocktype, average, slloc, shot,
        vol_rep, kx, ky, delay_ofs, wavestate_x, wavestate_y, gx_scale,
        gy_scale, gz_scale, seq_ind. `blocktype` 3 (FID) marks the optional
        leading source calibration shot, played with zero gradients.
    """

    if meta.dtype != np.int8 or meta.ndim != 2 or meta.shape[1] < 28:
        raise ValueError(
            f"Malformed raw control length: expected shape (N, >=28) and dtype=int8, "
            f"got {meta.shape} and {meta.dtype}"
        )
    if meta.shape[0] != len(seq_inds):
        raise ValueError(
            f"meta.shape[0] = {meta.shape[0]} != len(seq_inds) = {len(seq_inds)}"
        )
    if len(np.unique(seq_inds)) != len(seq_inds):
        raise ValueError("Duplicate sequenceNumber found in raw controls")

    version = int(meta[0, 25])
    if version != REQUIRED_VERSION:
        raise ValueError(
            f"Unsupported FESTIVE metadata version {version}; this loader requires "
            f"version {REQUIRED_VERSION} (FESTGRE versions 1/2 are not FESTIVE)"
        )

    meta_bytes = meta[:, BYTE_INDS].copy()
    view = meta_bytes.view(FESTIVE_METADATA_DTYPE).reshape(-1)
    if not np.all(view["version"] == REQUIRED_VERSION):
        raise ValueError("Mixed metadata versions found within a single archive")

    df = pd.DataFrame(view)

    # fix endianness on the big-endian 16-bit fields
    for col in ("slloc", "shot", "vol_rep", "kx", "ky", "delay_ofs"):
        df[col] = df[col].astype(np.int16)

    if not df["blocktype"].isin(list(_BLOCKTYPE_MAP.keys())).all():
        bad = sorted(set(df["blocktype"].unique()) - set(_BLOCKTYPE_MAP.keys()))
        raise ValueError(f"Unsupported FESTIVE block type(s) in archive: {bad}")

    df["seq_ind"] = np.asarray(seq_inds).astype(np.int32)
    df.drop(columns=["version"], inplace=True)

    return df
