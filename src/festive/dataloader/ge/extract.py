"""
GE FESTIVE archive extraction.

``_run_ge_recon_extraction`` does the real Orchestra-backed work and must only
ever run inside the ``ge_recon`` conda environment; it defers its GERecon
import to call time so importing this module elsewhere (as the normal-
environment dataloader package does, via the public wrapper below) never
requires Orchestra. ``extract_ksp_festive_ge`` is the public entry point: it
launches ``_run_ge_recon_extraction`` in a ``ge_recon`` subprocess and
forwards its log, mirroring the in-process Siemens loader's interface.
"""

import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Optional, Union

import numpy as np
import torch
from einops import einsum
from loguru import logger

from ...grad_design.gradspec import load_gradspec, trim_reads_gradspec_array
from ...data_processing.waveforms import upsample_waveform
from ...recon.coils import compress_coils
from ..sequence import festive_make_src_coords, festive_tar_compute_offsets
from ..export import save_yaml
from ..psdconfig import PSDBlockType
from .header import extract_header_ge
from .metadata import decode_festive_metadata_v3


def _run_ge_recon_extraction(
    archive_path: str,
    gradspec_file: str,
    out_path: str,
    verbose: bool = True,
    compress_coil_thresh: Optional[Union[int, float]] = None,
    coil_comp_mat_path: Optional[str] = None,
    noise_whiten_data: bool = False,
) -> None:
    """
    Real GE Orchestra extraction worker. Only runs inside the ``ge_recon``
    environment (via the subprocess launched by ``extract_ksp_festive_ge``).
    """

    from ge_recon.orchestra_v3_beta import GERecon

    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir)

    SINK_ID = None
    if verbose:
        t_start = perf_counter()
        logger_path = os.path.join(out_path, "extract.log")
        if os.path.exists(logger_path):
            os.remove(logger_path)
        if logger_path not in logger._core.handlers:
            SINK_ID = logger.add(logger_path, level="INFO", format="{time} {level} {message}")
    logger.info("Starting Festive raw data extraction from GE archive.")

    gradspec_path = Path(gradspec_file)
    gs = load_gradspec(gradspec_path)
    gs_id = int(gradspec_path.name.split("GRADSPEC")[1].split(".dat")[0])
    if verbose:
        logger.info(f"Reading gradspec ID={gs_id} ({gradspec_path})...")
        logger.info(f'Gradspec name: "{gs.name}"')
        logger.info(f"Loading kspace from archive: {archive_path}...")

    archive = GERecon.Archive(str(archive_path))
    archive_info = archive.Metadata()
    Nc = archive_info["numChannels"]
    Ncontrol = archive_info["controlCount"]
    Nslc = archive_info["slices"]

    # --- read raw controls, pairing 1:1 with frames by sequenceNumber ---
    frames = []
    meta_rows = []
    seq_inds = []
    for i in range(Ncontrol):
        ctrl = archive.NextControl("raw")
        if ctrl["opcode"] > 0:
            meta_rows.append(ctrl["data"])
            seq_inds.append(ctrl["sequenceNumber"])
            frame = archive.NextFrame()
            if frame.shape[1] != Nc:
                raise ValueError(
                    f"Channel mismatch: frame has {frame.shape[1]} channels, archive reports {Nc}"
                )
            frames.append(frame)

    if len(frames) == 0:
        raise ValueError("No frames found in archive (no positive-opcode raw controls)")

    Nt = frames[0].shape[0]
    if verbose:
        logger.info(f"Found {len(frames)} frames with Nt={Nt}, Nc={Nc}, Nslc={Nslc}")

    meta_arr = np.array(meta_rows).astype(np.int8)
    seq_inds_arr = np.array(seq_inds)
    df = decode_festive_metadata_v3(meta_arr, seq_inds_arr)

    if not df["slloc"].between(0, Nslc - 1).all():
        raise ValueError(f"Decoded slloc outside valid slice range [0, {Nslc})")

    # --- header + GRADSPEC cross-checks ---
    full_header = archive.Header()
    header = extract_header_ge(full_header, verbose=False)
    header.archive_path = str(archive_path)

    if header.op.gradspec_id == -1:
        raise ValueError(
            "Archived GRADSPEC ID is -1 (all-zero default); not valid for a real reconstruction."
        )
    if header.op.gradspec_id != gs_id:
        raise ValueError(
            f"Gradspec ID mismatch: archive has {header.op.gradspec_id}, supplied file is {gs_id}"
        )
    if not header.op.enable_src and not header.op.enable_tar:
        raise ValueError("Archive has neither source nor target enabled.")

    dt_us_archive = round(1e6 / (2 * header.bw * 1e3))
    if dt_us_archive != gs.dt_adc_us:
        raise ValueError(
            f"Archive ADC dwell ({dt_us_archive} us, from receiver bandwidth {header.bw} kHz) "
            f"does not match supplied GRADSPEC ADC dwell ({gs.dt_adc_us} us)"
        )
    header.dt = dt_us_archive * 1e-6
    header.bw = 500 / dt_us_archive
    dt_us = gs.dt_adc_us

    header.coord.ndim = gs.ndim
    if gs.ndim == 2:
        header.coord.fov = [gs.fov_x * 10, gs.fov_y * 10]
        header.coord.res = [gs.res_x * 10, gs.res_y * 10]
    elif gs.ndim == 3:
        header.coord.fov = [gs.fov_x * 10, gs.fov_y * 10, gs.fov_z * 10]
        header.coord.res = [gs.res_x * 10, gs.res_y * 10, gs.res_z * 10]
    else:
        raise ValueError(f"Invalid ndim from gradspec: {gs.ndim}")

    if verbose:
        logger.info(f"User parameters: {header.op}")

    tt = torch.arange(Nt).float() * header.dt + header.te

    ksp_src_t = None
    ksp_fid_t = None
    ksp_t = None

    # The sequence only prepends the FID calibration shot inside the source
    # block, so it exists exactly when both the source and the FID are enabled.
    fid_rows = df[df["blocktype"] == PSDBlockType.FID.value]
    fid_enabled = bool(header.op.enable_src and header.op.enable_fid_cal)
    if fid_enabled and len(fid_rows) == 0:
        raise ValueError(
            "Archive UI enables the source FID calibration but the archive holds no FID frames"
        )
    if not fid_enabled and len(fid_rows) > 0:
        raise ValueError(
            f"Archive holds {len(fid_rows)} FID frame(s) but the UI did not enable the "
            f"source FID calibration (enable_src={header.op.enable_src}, "
            f"enable_fid_cal={header.op.enable_fid_cal})"
        )

    if header.op.enable_src:
        if verbose:
            logger.info("Extracting source kspace...")
        src_rows = df[df["blocktype"] == PSDBlockType.SOURCE.value]

        Npol = 2 if header.op.enable_src_dp else 1
        ky_locs, ky_arr_inds = festive_make_src_coords(
            src_ny=gs.src_ny, src_nfs=header.op.src_nfs, src_ry=header.op.src_ry,
        )
        Ny_src = len(ky_locs)
        ky_to_idx = {int(round(k)): i for i, k in enumerate(ky_locs)}

        ksp_src = np.zeros((Nc, Nslc, Nt, Ny_src, Npol), dtype=np.complex64)
        filled = np.zeros((Nslc, Ny_src, Npol), dtype=bool)

        for row_idx, row in src_rows.iterrows():
            ky_val = int(row["ky"])
            if ky_val not in ky_to_idx:
                raise ValueError(f"Unexpected source ky coordinate {ky_val} not in expected retained list")
            ky_idx = ky_to_idx[ky_val]
            pol_idx = 0 if row["kx"] > 0 else 1
            slc_idx = int(row["slloc"])
            if filled[slc_idx, ky_idx, pol_idx]:
                raise ValueError(f"Duplicate source frame at (slice={slc_idx}, ky={ky_val}, pol={pol_idx})")
            filled[slc_idx, ky_idx, pol_idx] = True
            ksp_src[:, slc_idx, :, ky_idx, pol_idx] = frames[row_idx].T

        if not filled.all():
            missing = np.argwhere(~filled)
            raise ValueError(
                f"Missing {len(missing)} expected source frame(s), "
                f"e.g. (slice, ky_idx, pol)={missing[0].tolist()}"
            )

        delay_vals_src = src_rows["delay_ofs"].unique()
        if len(delay_vals_src) != 1:
            raise ValueError(f"Source delay_ofs is not constant across the archive: {delay_vals_src}")
        delay_ofs_us = int(delay_vals_src[0])
        if delay_ofs_us % dt_us != 0:
            raise ValueError(
                f"Source delay_ofs ({delay_ofs_us} us) is not an exact multiple of ADC dwell ({dt_us} us)"
            )
        delay_samp_src = delay_ofs_us // dt_us

        ksp_src_t = torch.from_numpy(ksp_src)[:, :, delay_samp_src:]
        tt_src = tt.clone()[delay_samp_src:]

        Nt_max = gs.recon_src_dcf.shape[0]
        if Nt_max < ksp_src_t.shape[2]:
            ksp_src_t = ksp_src_t[:, :, :Nt_max]
            tt_src = tt_src[:Nt_max]

        if fid_enabled:
            # One FID frame per slice, played with the source waveform state at
            # zero amplitude -- so it shares the source delay and time vector.
            if verbose:
                logger.info("Extracting source FID calibration kspace...")
            delay_vals_fid = fid_rows["delay_ofs"].unique()
            if len(delay_vals_fid) != 1 or int(delay_vals_fid[0]) != delay_ofs_us:
                raise ValueError(
                    f"FID delay_ofs {delay_vals_fid} does not match the source delay_ofs "
                    f"({delay_ofs_us} us)"
                )

            bad_coord = fid_rows[(fid_rows["kx"] != 0) | (fid_rows["ky"] != 0)]
            if len(bad_coord) > 0:
                raise ValueError(
                    f"{len(bad_coord)} FID frame(s) carry a nonzero kx/ky; the FID shot must be "
                    f"tagged with zero polarity and zero ky"
                )

            ksp_fid = np.zeros((Nc, Nslc, Nt), dtype=np.complex64)
            fid_filled = np.zeros(Nslc, dtype=bool)
            for row_idx, row in fid_rows.iterrows():
                slc_idx = int(row["slloc"])
                if fid_filled[slc_idx]:
                    raise ValueError(f"Duplicate FID frame at slice {slc_idx}")
                fid_filled[slc_idx] = True
                ksp_fid[:, slc_idx] = frames[row_idx].T

            if not fid_filled.all():
                raise ValueError(
                    f"Missing FID frame(s) for slice(s) {np.flatnonzero(~fid_filled).tolist()}"
                )

            ksp_fid_t = torch.from_numpy(ksp_fid)[:, :, delay_samp_src:]
            if Nt_max < ksp_fid_t.shape[2]:
                ksp_fid_t = ksp_fid_t[:, :, :Nt_max]

        src_dir = Path(out_path) / "source"
        src_dir.mkdir(parents=True, exist_ok=True)
        torch.save(tt_src.clone(), src_dir / "times.pt")
        torch.save(torch.from_numpy(ky_arr_inds).int().clone(), src_dir / "ky_inds.pt")

        src_metadata = {
            "gmax": gs.src_gmax,
            "smax": gs.src_smax,
            "fov_x": gs.fov_x * 10,
            "fov_y": gs.fov_y * 10,
            "Nx": gs.src_nx,
            "Ny": gs.src_ny,
            "dt": dt_us * 1e-6,
            "src_pols": [1, -1] if header.op.enable_src_dp == 1 else [1],
            "start_echo_trim": gs.src_start_echo_trim,
            "end_echo_trim": gs.src_end_echo_trim,
            "Nx_tar": gs.tar_nx,
            "Ny_tar": gs.tar_ny,
            "npad_ofs": gs.src_npad_ofs,
        }
        save_yaml(src_metadata, src_dir / "trj_metadata.yaml")
        torch.save(
            {
                "trj": torch.from_numpy(gs.recon_src_trj).float().clone(),
                "grad": torch.from_numpy(gs.recon_src_grad).float().clone(),
                "dcf": torch.from_numpy(gs.recon_src_dcf).float().clone(),
            },
            src_dir / "trj.pt",
        )

    if header.op.enable_tar:
        if verbose:
            logger.info("Extracting target kspace...")
        tar_rows = df[df["blocktype"] == PSDBlockType.TARGET.value]

        Nshot = gs.tar_num_shots if header.op.tar_first_shot_only == 0 else 1
        Navg = header.op.tar_navg

        coord_ofs_raw = festive_tar_compute_offsets(
            ofs_width_x=header.op.tar_nofs_x,
            ofs_width_y=header.op.tar_nofs_y,
            fov_x=gs.fov_x,
            fov_y=gs.fov_y,
            src_nx=gs.src_nx,
            src_ny=gs.src_ny,
            tar_kmax_x=gs.tar_kmax_x,
            tar_kmax_y=gs.tar_kmax_y,
            npad_ofs=gs.src_npad_ofs,
            blip_kmax=gs.tar_ofs_kmax,
            caipi=bool(header.op.enable_tar_caipi_offsets),
        )
        Nofs = coord_ofs_raw.shape[0]
        # negate for recon convention (matches Siemens)
        coord_ofs_main = torch.from_numpy(coord_ofs_raw).float() * -1

        # Gz is only meaningful for a 3D GRADSPEC -- for 2D, the sequence
        # always reports gz_scale=0 regardless of the (inapplicable) UI value.
        scale_checks = [
            ("gx_scale", header.op.tar_gx_scale_pct),
            ("gy_scale", header.op.tar_gy_scale_pct),
        ]
        scale_checks.append(("gz_scale", header.op.tar_gz_scale_pct if gs.ndim == 3 else 0))
        for col, expected in scale_checks:
            vals = tar_rows[col].unique()
            if len(vals) != 1:
                raise ValueError(f"Target {col} is not constant across the archive: {vals}")
            if int(vals[0]) != int(expected):
                raise ValueError(f"Target {col} ({vals[0]}) does not match archived UI value ({expected})")
        tar_gx_scale = int(tar_rows["gx_scale"].iloc[0]) / 100.0
        tar_gy_scale = int(tar_rows["gy_scale"].iloc[0]) / 100.0
        tar_gz_scale = int(tar_rows["gz_scale"].iloc[0]) / 100.0

        delay_vals_tar = tar_rows["delay_ofs"].unique()
        if len(delay_vals_tar) != 1:
            raise ValueError(f"Target delay_ofs is not constant across the archive: {delay_vals_tar}")
        delay_ofs_us = int(delay_vals_tar[0])
        if delay_ofs_us % dt_us != 0:
            raise ValueError(
                f"Target delay_ofs ({delay_ofs_us} us) is not an exact multiple of ADC dwell ({dt_us} us)"
            )
        delay_samp_tar = delay_ofs_us // dt_us

        ksp_tar = np.zeros((Nc, Navg, Nslc, Nt, Nshot, Nofs), dtype=np.complex64)
        filled = np.zeros((Navg, Nslc, Nshot, Nofs), dtype=bool)

        for row_idx, row in tar_rows.iterrows():
            a = int(row["average"])
            z = int(row["slloc"])
            s = int(row["shot"])
            o = int(row["vol_rep"])
            if not (0 <= a < Navg and 0 <= s < Nshot and 0 <= o < Nofs):
                raise ValueError(f"Target frame index out of range: average={a}, shot={s}, vol_rep={o}")
            expected_kx = int(round(coord_ofs_raw[o, 0]))
            expected_ky = int(round(coord_ofs_raw[o, 1]))
            if int(row["kx"]) != expected_kx or int(row["ky"]) != expected_ky:
                raise ValueError(
                    f"Target metadata kx/ky ({row['kx']}, {row['ky']}) at vol_rep={o} disagrees with "
                    f"the expected integer-cast offset ({expected_kx}, {expected_ky})"
                )
            if filled[a, z, s, o]:
                raise ValueError(f"Duplicate target frame at (average={a}, slice={z}, shot={s}, offset={o})")
            filled[a, z, s, o] = True
            ksp_tar[:, a, z, :, s, o] = frames[row_idx].T

        if not filled.all():
            missing = np.argwhere(~filled)
            raise ValueError(
                f"Missing {len(missing)} expected target frame(s), "
                f"e.g. (avg, slice, shot, offset)={missing[0].tolist()}"
            )

        ksp_t = torch.from_numpy(ksp_tar)[..., None]  # (C, A, Z, T, S, O, 1)
        if Navg == 1:
            ksp_t = ksp_t[:, 0]
        else:
            if verbose:
                logger.info("Averaging target kspace over average dimension...")
            ksp_t = ksp_t.mean(dim=1)

        tt_tar = tt[:, None].expand(-1, Nshot).clone()
        ksp_t = ksp_t[:, :, delay_samp_tar:]
        tt_tar = tt_tar[delay_samp_tar:]

        Nt_max_tar = gs.recon_tar_dcf.shape[0] + 10
        if Nt_max_tar < ksp_t.shape[2]:
            ksp_t = ksp_t[:, :, :Nt_max_tar]
            tt_tar = tt_tar[:Nt_max_tar]

        coord_ofs_export = coord_ofs_main[:, None, :]

        readout_metadata = {
            "name": gs.name,
            "ndim": gs.ndim,
            "fov_x": gs.fov_x * 10,
            "fov_y": gs.fov_y * 10,
            "fov_z": gs.fov_z * 10,
            "res_x": gs.res_x * 10,
            "res_y": gs.res_y * 10,
            "res_z": gs.res_z * 10,
            "dt": dt_us * 1e-6,
            "Nt": gs.recon_tar_dcf.shape[0],
            "num_shots_full": gs.tar_num_shots,
            "num_shots": Nshot,
            "gmax": gs.tar_gmax,
            "smax": gs.tar_smax,
            "Nx": gs.tar_nx,
            "Ny": gs.tar_ny,
            "Nz": gs.tar_nz,
            "kmax_x": gs.tar_kmax_x,
            "kmax_y": gs.tar_kmax_y,
            "kmax_z": gs.tar_kmax_z,
            "is_sms": gs.tar_is_sms,
            "sms_slcgap": gs.tar_sms_slcgap,
            "sms_factor": gs.tar_sms_factor,
        }
        main_dir = Path(out_path) / "target"
        main_dir.mkdir(parents=True, exist_ok=True)
        save_yaml(readout_metadata, os.path.join(main_dir, "trj_metadata.yaml"))

        # scale trj/grad by the *verified* per-frame percentages, not just the header
        scales = np.array([tar_gx_scale, tar_gy_scale, tar_gz_scale])[: gs.ndim]
        trj = gs.recon_tar_trj * scales
        grad = gs.recon_tar_grad * scales
        trj_unscaled = gs.recon_tar_trj.copy()
        grad_unscaled = gs.recon_tar_grad.copy()

        pe_slc = slice(None)
        if Nshot == 1:
            pe_slc = slice(0, 1)

        trj = torch.from_numpy(trj[:, pe_slc]).float()
        grad = torch.from_numpy(grad[:, pe_slc]).float()
        trj_unscaled = torch.from_numpy(trj_unscaled[:, pe_slc]).float()
        grad_unscaled = torch.from_numpy(grad_unscaled[:, pe_slc]).float()
        dcf = torch.from_numpy(gs.recon_tar_dcf[:, pe_slc]).float()

        trj = trim_reads_gradspec_array(trj, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        grad = trim_reads_gradspec_array(grad, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        trj_unscaled = trim_reads_gradspec_array(trj_unscaled, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        grad_unscaled = trim_reads_gradspec_array(grad_unscaled, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        dcf = trim_reads_gradspec_array(dcf, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        tt_tar = trim_reads_gradspec_array(tt_tar, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        ksp_t = trim_reads_gradspec_array(ksp_t, gs, time_axis=2, shot_axis=3, shot_slc=pe_slc)

        if verbose:
            logger.info(f"Final target kspace shape (Coil, Slc, Time, Shots, Nofs, 1): {ksp_t.shape}")

        ix_cent, iy_cent = torch.where(coord_ofs_export.norm(dim=-1) == 0)
        ix_cent = int(ix_cent[0].item())
        iy_cent = int(iy_cent[0].item())

        torch.save(coord_ofs_export.clone(), main_dir / "coord_ofs.pt")
        torch.save(tt_tar.clone(), main_dir / "times.pt")
        torch.save(
            {"trj": trj, "grad": grad, "dcf": dcf, "trj_unscaled": trj_unscaled, "grad_unscaled": grad_unscaled},
            main_dir / "trj.pt",
        )

    # --- coil compression (GE has no real noise scan, so whitening is skipped
    # entirely rather than "whitening" against a synthetic placeholder) ---
    coil_comp_mat = torch.load(coil_comp_mat_path) if coil_comp_mat_path else None
    if compress_coil_thresh is not None:
        if ksp_src_t is not None:
            basis_data = ksp_src_t
        else:
            comp_zslc = slice(0, ksp_t.shape[1], max(1, ceil(ksp_t.shape[1] / 4)))
            comp_tslc = slice(0, ksp_t.shape[2], max(1, ceil(ksp_t.shape[2] / 10)))
            basis_data = ksp_t[:, comp_zslc, comp_tslc]
        tensors = [t for t in (ksp_src_t, ksp_fid_t, ksp_t) if t is not None]
        coil_basis, *compressed = compress_coils(basis_data, compress_coil_thresh, *tensors)
        it = iter(compressed)
        if ksp_src_t is not None:
            ksp_src_t = next(it)
        if ksp_fid_t is not None:
            ksp_fid_t = next(it)
        if ksp_t is not None:
            ksp_t = next(it)
        if verbose:
            logger.info(f"Compressed to {coil_basis.shape[1]} virtual coils")
    elif coil_comp_mat is not None:
        coil_basis = coil_comp_mat.clone()
        if ksp_src_t is not None:
            ksp_src_t = einsum(ksp_src_t, coil_comp_mat.to(ksp_src_t.device), "C ..., C Cred -> Cred ...")
        if ksp_fid_t is not None:
            ksp_fid_t = einsum(ksp_fid_t, coil_comp_mat.to(ksp_fid_t.device), "C ..., C Cred -> Cred ...")
        if ksp_t is not None:
            ksp_t = einsum(ksp_t, coil_comp_mat.to(ksp_t.device), "C ..., C Cred -> Cred ...")
    else:
        coil_basis = torch.eye(Nc)

    if noise_whiten_data:
        logger.warning("GE raw noise extraction is not available; noise_whiten_data has no effect.")

    Nc_final = coil_basis.shape[1]
    psi_half_inv = torch.eye(Nc_final)
    noise = torch.eye(Nc_final, dtype=torch.complex64)
    logger.warning(
        "Saved identity placeholders for noise.pt/psi_half_inv.pt -- GE raw noise is not "
        "measured by this loader."
    )

    # Save blip
    blip_grad = torch.from_numpy(gs.tar_ofs_grad * gs.tar_ofs_gmax).float() # G/cm
    blip_grad = upsample_waveform(blip_grad, gs.dt_grad_us // gs.dt_adc_us) # to ADC rate
    blip_kmax = torch.tensor((gs.tar_ofs_kmax * gs.fov_x, gs.tar_ofs_kmax * gs.fov_y)).float() # cycles/img
    torch.save({"grad": blip_grad, "kmax": blip_kmax}, Path(out_path) / "blip_offset.pt")

    if ksp_src_t is not None:
        torch.save(ksp_src_t.clone(), Path(out_path) / "source" / "ksp.pt")
    if ksp_fid_t is not None:
        torch.save(ksp_fid_t.clone(), Path(out_path) / "source" / "ksp_fid.pt")
    if ksp_t is not None:
        # sliced from the post-compression ksp_t so its coil count matches ksp.pt
        ksp_recon = ksp_t[..., ix_cent, iy_cent].clone()
        torch.save(ksp_t.clone(), Path(out_path) / "target" / "ksp.pt")
        torch.save(ksp_recon, Path(out_path) / "target" / "ksp_recon.pt")

    save_yaml(asdict(header), os.path.join(out_path, "header.yaml"))
    save_yaml(full_header, os.path.join(out_path, "full_header.yaml"))
    torch.save(noise.clone(), Path(out_path) / "noise.pt")
    torch.save(psi_half_inv.clone(), Path(out_path) / "psi_half_inv.pt")
    torch.save(coil_basis.clone(), Path(out_path) / "coil_basis.pt")

    logger.success(f"Extracted festive kspace to {out_path}.")
    if verbose:
        logger.info(f"Total time taken: {perf_counter() - t_start:.2f} seconds")
        logger.remove(SINK_ID)


def _resolve_ge_recon_python() -> str:
    """
    Resolve the ``ge_recon`` conda environment's interpreter as a sibling of
    the currently running (normal-environment) interpreter's environment,
    e.g. ``<envs_root>/festive/bin/python`` -> ``<envs_root>/ge_recon/bin/python``.

    Invoked directly rather than via ``mamba run -n ge_recon``: in the deployed
    shells here, ``CONDA_PREFIX`` does not agree with the interpreter actually
    on ``PATH`` (a stale/hybrid activation), which makes ``mamba run``/``conda
    run`` silently resolve to the wrong environment. A direct absolute-path
    invocation sidesteps that name-resolution entirely.
    """
    current = Path(sys.executable).resolve()
    envs_root = current.parents[1].parent  # <envs_root>/<env_name>/bin/python
    candidate = envs_root / "ge_recon" / "bin" / "python"
    if not candidate.exists():
        raise RuntimeError(
            f"Could not find a 'ge_recon' conda environment as a sibling of the current "
            f"interpreter's environment ({current}). Expected {candidate} to exist."
        )
    return str(candidate)


def _run_subprocess_tailing_log(cmd: list, log_path: str, stderr_path: str) -> int:
    """
    Run `cmd`, printing new lines appended to `log_path` as they appear, until
    it exits. stderr is captured to `stderr_path` (not discarded) so a crash
    before the worker's own log sink is set up (e.g. an import error) is still
    diagnosable, instead of silently disappearing.
    """
    with open(stderr_path, "wb") as stderr_f:
        process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr_f)
        n_lines = 0
        while True:
            exit_code = process.poll()
            if os.path.exists(log_path):
                with open(log_path, "r") as f:
                    new_lines = f.readlines()[n_lines:]
                if new_lines:
                    n_lines += len(new_lines)
                    for line in new_lines:
                        print(line.rstrip())
            if exit_code is not None:
                return exit_code
        time.sleep(0.1)


def extract_ksp_festive_ge(
    archive_path: Union[str, Path],
    gradspec_file: Union[str, Path],
    out_path: Union[str, Path],
    verbose: bool = True,
    compress_coil_thresh: Optional[Union[int, float]] = None,
    coil_comp_mat: Optional[torch.Tensor] = None,
    noise_whiten_data: bool = False,
) -> None:
    """
    Public entry point: extract FESTIVE k-space from a GE archive.

    Runs the actual extraction in a subprocess using the sibling `ge_recon`
    conda environment's interpreter, since Orchestra
    (`ge_recon.orchestra_v3_beta`) is only importable there; importing this
    module in the normal environment does not require it. Raises
    `RuntimeError` if the subprocess exits nonzero.
    """

    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "extract.log"
    if log_path.exists():
        log_path.unlink()
    stderr_path = out_dir / "extract.stderr.log"

    coil_comp_mat_path = None
    if coil_comp_mat is not None:
        tmp = tempfile.NamedTemporaryFile(dir=out_dir, suffix=".pt", delete=False)
        tmp.close()
        coil_comp_mat_path = tmp.name
        torch.save(coil_comp_mat.clone(), coil_comp_mat_path)

    try:
        command = (
            "from festive.dataloader.ge.extract import _run_ge_recon_extraction\n"
            "_run_ge_recon_extraction(\n"
            f"    archive_path={str(archive_path)!r},\n"
            f"    gradspec_file={str(gradspec_file)!r},\n"
            f"    out_path={str(out_dir)!r},\n"
            f"    verbose={verbose!r},\n"
            f"    compress_coil_thresh={compress_coil_thresh!r},\n"
            f"    coil_comp_mat_path={coil_comp_mat_path!r},\n"
            f"    noise_whiten_data={noise_whiten_data!r},\n"
            ")\n"
        )
        ge_python = _resolve_ge_recon_python()
        cmd = [ge_python, "-c", command]
        if verbose:
            print(f"Running GE extraction in the ge_recon environment: {ge_python}")

        exit_code = _run_subprocess_tailing_log(cmd, str(log_path), str(stderr_path))

        if exit_code != 0:
            stderr_tail = ""
            if stderr_path.exists():
                stderr_tail = "\n".join(stderr_path.read_text().splitlines()[-40:])
            raise RuntimeError(
                f"GE FESTIVE extraction subprocess failed with exit code {exit_code}. "
                f"See {log_path} for details. Last lines of stderr ({stderr_path}):\n{stderr_tail}"
            )
    finally:
        if coil_comp_mat_path is not None and os.path.exists(coil_comp_mat_path):
            os.remove(coil_comp_mat_path)
