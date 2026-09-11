import numpy as np
import torch
from math import ceil
from typing import Union, Optional
from pathlib import Path
import os
from dataclasses import asdict
from time import perf_counter
import matplotlib.pyplot as plt

from einops import rearrange, einsum
from loguru import logger
import twixtools as tx

from ...dataloader.coordinates import get_imaging_coordinates
from ...dataloader.sequence import festive_tar_compute_offsets, festive_make_src_coords
from ...recon.coils import compress_coils, whiten_data
from ...data_processing.waveforms import upsample_waveform
from ...grad_design.gradspec import load_gradspec, GradSpec, trim_reads_gradspec_array
from ...plot.coordinates import plot_scan_coordinates
from ..psdconfig import PSDHeaderFestive, PSDType, ScanPlane, ScanDir, MriVendor
from ..export import save_yaml, undo_slice_interleave_inplace
from .idea import parse_alFree, parse_bin_arr, get_orientation_info

# NOTE: heuristically, removing 2us worth of samples from acq start improves the image quality. however, this may just be on our system.
# It may be more favorable to set this to 0 for your system. A good way to test this is to first set this to 0 and see what the computed
# rough delay in recon_src() is. If its ~2us, then set this to 2. 
SIEMENS_ADC_DELAY_US = 2 # [us] 

# cutoff for coils with too low of energy as fraction of mean of coil energies. this is for coils that might have weak signal (mostly noise), might be disconnected, low gain, etc.
COIL_ENERGY_CUTOFF = 0.18

def extract_ksp_festive_siemens(
    raw_data_file: Union[str, Path],
    gradspec_file: Union[str, Path],
    out_path: Optional[Union[str, Path]] = None,
    verbose: bool = True,
    compress_coil_thresh: Optional[Union[int, float]] = None,
    coil_comp_mat: Optional[torch.Tensor] = None,
    noise_whiten_data: bool = False,
) -> None:
    """
    Get kspace from ks festive sequence on siemens. 
    verified on XB10 scanner (terrax 7t)

    Parameters
    ----------
    raw_data_file : str
        Path to the raw data file to load with twix.
    gradspec_file : str
        Path to the gradspec file.
    out_path : str
        Folder to save the extracted data.
    verbose : bool, optional
        If True, print progress messages. Default is False.
    compress_coil_thresh : Optional[Union[int, float]], optional
        If provided, compress the coils by thresholding the coil energy. Default is None.
        Int: Compress to # number of coils
        Float: Compress to fraction of mean coil energy
    coil_comp_mat : Optional[torch.Tensor], optional
        If provided, use this matrix to compress the coils. Default is None.
    noise_whiten_data : bool, optional
        If True, whiten the data using the noise scan. Default is False.

    Returns
    -------
    None
    """

    raw_data_file = Path(raw_data_file)
    if out_path is None:
        out_path = raw_data_file.parent / raw_data_file.name.split(".")[0].split("meas_")[1]
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    out_path = str(out_path)
    raw_data_file = str(raw_data_file)

    SINK_ID = None
    if verbose:
        t_start = perf_counter()
        logger_path = os.path.join(out_path, "extract.log")
        if os.path.exists(logger_path):
            os.remove(logger_path)
        if logger_path not in logger._core.handlers:
            SINK_ID = logger.add(logger_path, level="INFO", format="{time} {level} {message}")
    logger.info(f"Starting Festive raw data extraction from Siemens .dat file.")

    # Load the gradspec
    gs = load_gradspec(gradspec_file)
    # get ID 
    gs_id = int(gradspec_file.name.split("GRADSPEC")[1].split(".dat")[0])
    if verbose:
        logger.info(f"Reading gradspec ID={gs_id} ({gradspec_file})...")
        logger.info(f"Gradspec name: \"{gs.name}\"")
        logger.info(f"Loading kspace from .dat: {raw_data_file}...")

    tw_obj = tx.read_twix(str(raw_data_file), parse_pmu=False, verbose=False)
    tw_out = tx.map_twix(tw_obj, verbose=False)

    # Get header and ksp object
    ksp_obj = tw_out[-1]['image']
    hdr = tw_out[-1]['hdr']

    if verbose:
        logger.info(f"Extracted kspace shape: {ksp_obj.shape}")

    for k in list(hdr.keys()):
        if k.endswith('_raw'):
            del hdr[k]

    # noise scan
    noise_obj = tw_out[0]['noise']
    noise_obj.flags["squeeze_singletons"] = True
    noise = noise_obj[:]
    noise = noise.transpose(1, 0, 2) # (Coil, Rep, Read)
    noise = torch.from_numpy(noise)
    if verbose:
        logger.info(f"Noise scan shape: {noise.shape}")
    
    # identify bad coils off of noise vector
    Nc_tot = noise.shape[0]
    if Nc_tot > 3:
        nvec = noise.abs().mean(dim=(1,2))
        nvec = nvec / nvec.mean()
        valid_coils = torch.arange(noise.shape[0])[nvec > COIL_ENERGY_CUTOFF]
        inv_coils = torch.arange(noise.shape[0])[nvec <= COIL_ENERGY_CUTOFF]
        has_invalid_coil = len(inv_coils) > 0
        Nc_tot = len(valid_coils)
        if has_invalid_coil and verbose:
            logger.info(f"Coil indexes: {inv_coils.numpy().tolist()} have energy below {COIL_ENERGY_CUTOFF*100}% mean coil energy. Removing these coils...")
    else:
        valid_coils = torch.arange(noise.shape[0])
        has_invalid_coil = False
    
    if has_invalid_coil:
        noise = noise[valid_coils]
    
    # Get data shape 
    data_shape = tw_out[-1]['image'].shape
    Ncol = data_shape[-1]
    Nc = data_shape[-2]
    Nline = data_shape[-3]
    Navg = data_shape[-4]
    Nslc = data_shape[-5]
    Npar = data_shape[-6]
    Necho = data_shape[-7]
    Nt = Ncol * Necho

    # assert all other dimensions are 1
    assert Npar == 1
    for i in range(len(data_shape) - 7):
        assert data_shape[i] == 1

    if verbose:
        logger.info(f"Ncol: {Ncol}, Nc: {Nc}, Nline: {Nline}, Navg: {Navg}, Nslc: {Nslc}, Necho: {Necho}")

    # Build Easy-to-read header
    header = PSDHeaderFestive()
    header.archive_path = str(raw_data_file)
    psd_name = hdr["Dicom"]["tSequenceFileName"].split("%\\")[-1] 
    if not (psd_name == PSDType.FESTIVE.value.lower()):
        raise ValueError(f"Scan has unknown PSD type: {psd_name}")
    header.psd = PSDType.FESTIVE.value.lower()
    header.vendor = MriVendor.SIEMENS.value
    header.system = hdr["Dicom"]["ManufacturersModelName"]
    header.desc = hdr["Dicom"]["tProtocolName"]

    header.B0 = hdr["Protocol"]["flMagneticFieldStrength"]
    header.te = hdr['Meas']['lTE'] * 1e-6 # [us] -> [s]
    header.tr = hdr['Meas']['lTR'] * 1e-6 # [us] -> [s]
    header.fa = hdr['Meas']['adFlipAngleDegree'][0]
    header.scan_time = hdr["Protocol"]["lTotalScanTimeSec"] # [s]

    # Set orientation information
    # Parse slice info
    geometry = tw_obj[1]['geometry']
    Nslc = len(geometry)
    header, base_plane, is_oblique = get_orientation_info(header, hdr, geometry)

    # Get data sampling rate from gradspec
    dt_us = gs.dt_adc_us
    header.dt = dt_us* 1e-6 # [us] -> [s]
    header.bw = 500 / dt_us # [kHz]

    # extract delays from params_per_line
    params_per_line = []
    line_idx = 0
    for i in range(len(tw_obj[-1]['mdb'])):
        mdb_tmp = tw_obj[-1]['mdb'][i]
        if mdb_tmp.is_image_scan():
            if mdb_tmp.cLin == line_idx:
                line_idx += 1
                params_per_line.append(mdb_tmp.mdh.IceProgramPara[:10])
    params_per_line = np.stack(params_per_line, axis=0)
    delay_column = 4
    delay_src = 0
    delay_tar = 0

    # fov and res stuff
    header.coord.ndim = gs.ndim
    if gs.ndim == 2:
        header.coord.fov = [gs.fov_x * 10, gs.fov_y * 10] # [cm] -> [mm]
        header.coord.res = [gs.res_x * 10, gs.res_y * 10] # [cm] -> [mm]
    elif gs.ndim == 3:
        header.coord.fov = [gs.fov_x * 10, gs.fov_y * 10, gs.fov_z * 10] # [cm] -> [mm]
        header.coord.res = [gs.res_x * 10, gs.res_y * 10, gs.res_z * 10] # [cm] -> [mm]
    else:
        raise ValueError(f"Invalid ndim for siemens: {gs.ndim}")

    # Parse user parameters
    user_params = hdr['MeasYaps']['sWipMemBlock']['alFree']
    mycv_bools = parse_bin_arr(user_params[1])
    mycv_rfspoil_flag = mycv_bools[0]
    mycv_src_enable = mycv_bools[1]
    mycv_tar_enable = mycv_bools[2]
    mycv_grspoil_flag = mycv_bools[3]
    mycv_src_dp = mycv_bools[4]
    mycv_tar_first_inter = mycv_bools[5]
    mycv_skope_trig_enable = mycv_bools[6]
    mycv_fid_cal_enable = mycv_bools[7]
    mycv_tar_ofs_caipi = mycv_bools[8]
    mycv_skope_trig_delay = parse_alFree(user_params[2])
    mycv_tar_navg = parse_alFree(user_params[3])
    mycv_ndummy = parse_alFree(user_params[4])
    mycv_src_ry = parse_alFree(user_params[5])
    mycv_tar_ofs_width_x = parse_alFree(user_params[6])
    mycv_rotype = parse_alFree(user_params[7])
    mycv_src_nfs = parse_alFree(user_params[8])
    mycv_tar_ofs_width_y = parse_alFree(user_params[9])

    # wierd logic because if we set all of these to 0 then alFree doesn't store the bytes (germans...)
    mycv_tar_gx_scale = 0 if len(user_params) <= 10 else parse_alFree(user_params[10])
    mycv_tar_gy_scale = 0 if len(user_params) <= 11 else parse_alFree(user_params[11])
    mycv_tar_gz_scale = 0 if len(user_params) <= 12 else parse_alFree(user_params[12])

    if mycv_rotype == -1:
        raise ValueError("Raw Data Gradspec ID is -1, which is not valid (this is the default waveform with all zeros waveforms). Did you run calibration scan with gradspec supplied?")

    if verbose:
        logger.info(f"User parameters:")
        logger.info(f"\tGradspec ID    : {mycv_rotype}")
        logger.info(f"\tRF Spoil On    : {mycv_rfspoil_flag}")
        logger.info(f"\tGrad Spoil On  : {mycv_grspoil_flag}")
        logger.info(f"\tExt Trig On    : {mycv_skope_trig_enable}")
        logger.info(f"\tExtTrig Delay  : {mycv_skope_trig_delay} us")
        logger.info(f"\tNdummy         : {mycv_ndummy} TR")
        logger.info(f"\tSource Enable  : {mycv_src_enable}")
        logger.info(f"\tFID Cal Enable : {mycv_fid_cal_enable}")
        logger.info(f"\tSouce Dual Pol : {mycv_src_dp}")
        logger.info(f"\tSource Ry      : {mycv_src_ry}")
        logger.info(f"\tSource Nfs     : {mycv_src_nfs}")
        logger.info(f"\tTarget Enable  : {mycv_tar_enable}")
        logger.info(f"\tTar First Inter: {mycv_tar_first_inter}")
        logger.info(f"\tTar Ofs Caipi  : {mycv_tar_ofs_caipi}")
        logger.info(f"\tTar Navg       : {mycv_tar_navg}")
        logger.info(f"\tTar Nofs X     : {mycv_tar_ofs_width_x}")
        logger.info(f"\tTar Nofs Y     : {mycv_tar_ofs_width_y}")
        logger.info(f"\tTar Gx Scale   : {mycv_tar_gx_scale}%")
        logger.info(f"\tTar Gy Scale   : {mycv_tar_gy_scale}%")
        logger.info(f"\tTar Gz Scale   : {mycv_tar_gz_scale}%")

    if (mycv_rotype != gs_id):
        raise ValueError(f"Gradspec ID mismatch: {mycv_rotype} != {gs_id}")

    # copy mycvs into header
    header.op.gradspec_id = mycv_rotype
    header.op.rfspoil_enable = mycv_rfspoil_flag
    header.op.gradspoil_enable = mycv_grspoil_flag
    header.op.skopetrig_enable = mycv_skope_trig_enable
    header.op.skopetrig_delay = mycv_skope_trig_delay
    header.op.enable_fid_cal = mycv_fid_cal_enable
    header.op.ndummy_tr = mycv_ndummy
    header.op.enable_src = mycv_src_enable
    header.op.enable_src_dp = mycv_src_dp
    header.op.src_ry = mycv_src_ry
    header.op.src_nfs = mycv_src_nfs
    header.op.enable_tar = mycv_tar_enable
    header.op.tar_first_shot_only = mycv_tar_first_inter
    header.op.enable_tar_caipi_offsets = mycv_tar_ofs_caipi
    header.op.tar_navg = mycv_tar_navg
    header.op.tar_nofs_x = mycv_tar_ofs_width_x
    header.op.tar_nofs_y = mycv_tar_ofs_width_y
    header.op.tar_gx_scale_pct = mycv_tar_gx_scale
    header.op.tar_gy_scale_pct = mycv_tar_gy_scale
    header.op.tar_gz_scale_pct = mycv_tar_gz_scale

    # for coco
    if "Terra.X" in header.system:
        header.z0x = 0.098 # [m], from daniel P
        header.z0y = 0.093 # [m], from daniel P
        header.z0x_dev = 0.0115 # [m] heuristic
        header.z0y_dev = 0.0065 # [m] heuristic

    # Plot scan coordinates
    coords = get_imaging_coordinates(header, (200, 200), fov_shifts=None)
    if coords.shape[2] > 25:
        slc_plot = np.linspace(0, coords.shape[2] - 1, 25, dtype=int) # plot 25 slices at most
    else:
        slc_plot = np.arange(coords.shape[2])
    fig = plot_scan_coordinates(
        coords[:, :, slc_plot].clone(),
        header,
        plot_dummy_head=True,
        ortho=True,
        show_logicals=True,
        title=Path(out_path).name,
        show=False,
    )
    fig.savefig(Path(out_path) / "coords.png")
    plt.close(fig)

    # roughly get delays from params_per_line
    if mycv_src_enable:
        delay_src = int(params_per_line[0, delay_column])
        if verbose:
            logger.info(f"Retrieved delay for src: {delay_src} us")
    if mycv_tar_enable:
        delay_tar = int(params_per_line[-1, delay_column])
        if verbose:
            logger.info(f"Retrieved delay for tar: {delay_tar} us")

    # Load kspace
    if verbose:
        logger.info(f"Indexing kspace twix object...")
    ksp_obj.flags["squeeze_singletons"] = False

    ksp_obj.flags["remove_os"] = False # NOTE: could save at 2us for source and 1us for target.
    ksp = ksp_obj[:][0,0,0,0,0,0,0,0,0,:,0,:,:,:,:,:] # (Shape: (Echo, Sli, Ave, Lin, Cha, Col))
    ksp = torch.from_numpy(ksp.astype(np.complex64)).cfloat()

    if Nslc > 1:
        if verbose:
            logger.info(f"Undoing slice interleave inplace...")
        ksp = undo_slice_interleave_inplace(ksp, Nslc=Nslc, axis=1)

    # stack echoes 
    ksp = rearrange(ksp, "E Z A L C T -> C A Z (E T) L")
    Nt = ksp.shape[-2]

    # remove invalid coils
    if has_invalid_coil:
        if verbose:
            logger.info(f"Removing {len(inv_coils)} invalid coils...")
        ksp = ksp[valid_coils]

    if verbose:
        logger.info(f"ksp (Coil, Avg, Slc, Time, Shot): {ksp.shape}")

    # reduce average dimension
    if ksp.shape[1] == 1:
        ksp = ksp[:, 0]
    else:
        if verbose:
            logger.info(f"Averaging over average dimension...")
        ksp = ksp.mean(dim=1)

    if compress_coil_thresh is not None:
        if verbose:
            logger.info(f"Compressing coils by thresholding the coil energy...")
        comp_zslc = slice(0, ksp.shape[1], int(ceil(ksp.shape[1] / 4)))
        comp_pslc = slice(0, ksp.shape[3], int(ceil(ksp.shape[3] / 10)))
        coil_basis, ksp, noise = compress_coils(ksp[:, comp_zslc, :, comp_pslc], compress_coil_thresh, ksp, noise)
        if verbose:
            logger.info(f"New number of coils: {ksp.shape[0]}")
    elif coil_comp_mat is not None:
        # apply coil compression matrix
        if verbose:
            logger.info(f"Applying pre-computed coil compression matrix to kspace...")
        ksp = einsum(ksp, coil_comp_mat.to(ksp.device), "C ..., C Cred -> Cred ...")
        noise = einsum(noise, coil_comp_mat.to(noise.device), "C ..., C Cred -> Cred ...")
        coil_basis = coil_comp_mat.clone()
    else:
        coil_basis = torch.eye(ksp.shape[0])

    if noise_whiten_data:
        if verbose:
            logger.info(f"Whitening data using noise scan...")
        psi_half_inv, ksp, noise = whiten_data(noise.clone(), ksp, noise.clone())
    else:
        psi_half_inv = torch.eye(ksp.shape[0])

    # time relative to excitation [s]
    tt = torch.arange(Nt).float() * header.dt + header.te

    # heuristic delay adjustment
    bulk_delay_samp = int(np.floor(SIEMENS_ADC_DELAY_US / dt_us))
    if bulk_delay_samp > 0 and verbose:
        logger.info(f"Hard-coded removal of {bulk_delay_samp} samples from the start of the acq for grad delay compensation.")

    # load things
    ksp_src = None
    ksp_fid = None
    src_ky_inds = None
    coord_ofs_main = None

    if mycv_src_enable:

        # EPTI src
        if verbose:
            logger.info("Extracting source kspace...")

        if mycv_fid_cal_enable:
            if verbose:
                logger.info("Removing first shot as FID calibration...")
            # Remove the first shot as an FID 
            ksp_fid = ksp[..., 0].clone()
            ksp = ksp[..., 1:]

        Npol = 2 if mycv_src_dp else 1
        _, src_ky_inds = festive_make_src_coords(
            src_ny = gs.src_ny,
            src_nfs = header.op.src_nfs,
            src_ry = header.op.src_ry,
        )
        src_ky_inds = torch.from_numpy(src_ky_inds).int()
        Ny_src = len(src_ky_inds)

        if Npol == 2:
            ksp_src = ksp[..., :Ny_src * Npol]
            ksp_src = rearrange(ksp_src, "... (P S) -> ... S P", P=Npol) # Order: [pos pol, neg pol]
            ksp = ksp[..., Ny_src * Npol:]
        else:
            ksp_src = ksp[..., :Ny_src]
            ksp_src = ksp_src[..., None] # add polarity dimension
            ksp = ksp[..., Ny_src:]

        src_dir = Path(out_path) / "source"
        src_dir.mkdir(parents=True, exist_ok=True)

        # handle delay
        delay_samp_src = int(delay_src / dt_us) + bulk_delay_samp
        tt_src = tt.clone()[delay_samp_src:]  # remove delay from time vector
        if delay_samp_src > 0:
            ksp_src = ksp_src[:, :, delay_samp_src:]
            if mycv_fid_cal_enable:
                ksp_fid = ksp_fid[:, :, delay_samp_src:]

        # Nt Max
        Nt_max = gs.recon_src_dcf.shape[0]
        if Nt_max < Nt:
            ksp_src = ksp_src[:, :, :Nt_max]
            tt_src = tt_src[:Nt_max]    
            if mycv_fid_cal_enable:
                ksp_fid = ksp_fid[:, :, :Nt_max]

        if verbose:
            logger.info(f"Saving source kspace with shape: {ksp_src.shape}...")

        torch.save(tt_src.clone(), src_dir / "times.pt")
        torch.save(ksp_src.clone(), src_dir / "ksp.pt")
        torch.save(src_ky_inds.clone(), src_dir / "ky_inds.pt")
        if mycv_fid_cal_enable:
            torch.save(ksp_fid.clone(), src_dir / "ksp_fid.pt")

        # TODO: don't need these, just reference the gradspec
        src_metadata = {
            "gmax": gs.src_gmax,
            "smax": gs.src_smax,
            "fov_x": gs.fov_x * 10, # [mm]
            "fov_y": gs.fov_y * 10, # [mm]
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
        arrs_save = {
            "trj":  torch.from_numpy(gs.recon_src_trj).float().clone(),  # (Nt, 2)
            "grad": torch.from_numpy(gs.recon_src_grad).float().clone(), # (Nt, 2)
            "dcf":  torch.from_numpy(gs.recon_src_dcf).float().clone(),  # (Nt,)
        }
        torch.save(arrs_save, src_dir / "trj.pt")

    if mycv_tar_enable:
        if verbose:
            logger.info("Extracting target kspace...")

        # average
        # ksp: (C, Z, T, Shots)
        assert ksp.shape[-1] > 0, "No shots in kspace for target..."

        main_dir = Path(out_path) / "target"
        main_dir.mkdir(parents=True, exist_ok=True)

        # handle possible acq delay
        delay_samp_tar = int(delay_tar / dt_us) + bulk_delay_samp
        if delay_samp_tar > 0:
            ksp = ksp[:, :, delay_samp_tar:, :]
            tt = tt[delay_samp_tar:]

        Nt_max_tar = gs.recon_tar_dcf.shape[0] + 10 # padding for grad delay if needed
        if Nt_max_tar < ksp.shape[2]:
            ksp = ksp[:, :, :Nt_max_tar]
            tt = tt[:Nt_max_tar]

        Nshot = gs.tar_num_shots if header.op.tar_first_shot_only == 0 else 1
        Navg_tar = header.op.tar_navg

        # compute offsets 
        coord_ofs_main = festive_tar_compute_offsets(
            ofs_width_x = mycv_tar_ofs_width_x,
            ofs_width_y = mycv_tar_ofs_width_y,
            fov_x = gs.fov_x,
            fov_y = gs.fov_y,
            src_nx = gs.src_nx,
            src_ny = gs.src_ny,
            tar_kmax_x = gs.tar_kmax_x,
            tar_kmax_y = gs.tar_kmax_y,
            npad_ofs = gs.src_npad_ofs,
            blip_kmax = gs.tar_ofs_kmax,
            caipi = mycv_tar_ofs_caipi,
        )
        # negate offsets for recon convention
        coord_ofs_main = torch.from_numpy(coord_ofs_main).float() * -1
        Nofs = coord_ofs_main.shape[0]

        # FESTIVE plays target lines shot-outer / offset-middle / average-inner (S O A),
        # unlike the old FESTGRE (A O S) order. There is no sequence-side version
        # discriminator for this change, so this loader only supports post-change archives.
        ksp = rearrange(ksp, "C Z T (S O A) -> C A Z T S O", S=Nshot, O=Nofs, A=Navg_tar)

        # keep last dimension to be 1 for consistency with 2 dimensional offsets from GE
        ksp = ksp[..., None] # (C, A, Z, T, S, Nofs, 1)

        # average Navg_tar dimension
        if ksp.shape[1] == 1:
            ksp = ksp[:, 0]
        else:
            if verbose:
                logger.info(f"Averaging target kspace over inner average dimension...")
            ksp = ksp.mean(dim=1)

        if verbose:
            logger.info(f"Pre-trimmed target kspace shape: (Coil, Slc, Time, Shots, Nofs, 1): {ksp.shape}")

        # Trim target pre/postwinders from the kspace 
        tt = tt[:, None].expand(-1, Nshot).clone()

        coord_ofs_main = coord_ofs_main[:, None, :] # (Nofs, 1, 2)

        readout_metadata = {
            "name": gs.name,
            "ndim": gs.ndim,
            "fov_x": gs.fov_x * 10,  # mm
            "fov_y": gs.fov_y * 10,  # mm
            "fov_z": gs.fov_z * 10,  # mm
            "res_x": gs.res_x * 10,  # mm
            "res_y": gs.res_y * 10,  # mm
            "res_z": gs.res_z * 10,  # mm
            "dt": gs.dt_adc_us * 1e-6,  # s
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
        save_yaml(readout_metadata, os.path.join(main_dir, "trj_metadata.yaml"))

        # possibly scale acquired trj
        trj = gs.recon_tar_trj
        grad = gs.recon_tar_grad

        # for per-axis festive
        trj_unscaled = trj.copy() 
        grad_unscaled = grad.copy()

        if gs.ndim == 2:
            scaled_data = (mycv_tar_gx_scale < 100) or (mycv_tar_gy_scale < 100)
        else:
            scaled_data = (mycv_tar_gx_scale < 100) or (mycv_tar_gy_scale < 100) or (mycv_tar_gz_scale < 100)

        if scaled_data:
            tar_gx_scale = mycv_tar_gx_scale * 1.0 / 100.0
            tar_gy_scale = mycv_tar_gy_scale * 1.0 / 100.0
            tar_gz_scale = mycv_tar_gz_scale * 1.0 / 100.0
            if verbose:
                logger.info(f"Scaling target redaout trj by ({tar_gx_scale}, {tar_gy_scale}, {tar_gz_scale}) ...")
            scales = np.array([tar_gx_scale, tar_gy_scale, tar_gz_scale])[:gs.ndim]
            trj = trj * scales
            grad = grad * scales

        pe_slc = slice(None)
        if Nshot == 1:
            pe_slc = slice(0, 1)

        # create data
        trj = torch.from_numpy(trj[:, pe_slc]).float()
        grad = torch.from_numpy(grad[:, pe_slc]).float()
        trj_unscaled = torch.from_numpy(trj_unscaled[:, pe_slc]).float()
        grad_unscaled = torch.from_numpy(grad_unscaled[:, pe_slc]).float()
        dcf = torch.from_numpy(gs.recon_tar_dcf[:, pe_slc]).float()

        # remove pre/postwinders from data
        trj = trim_reads_gradspec_array(trj, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        grad = trim_reads_gradspec_array(grad, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        trj_unscaled = trim_reads_gradspec_array(trj_unscaled, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        grad_unscaled = trim_reads_gradspec_array(grad_unscaled, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        dcf = trim_reads_gradspec_array(dcf, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        tt = trim_reads_gradspec_array(tt, gs, time_axis=0, shot_axis=1, shot_slc=pe_slc)
        ksp = trim_reads_gradspec_array(ksp, gs, time_axis=2, shot_axis=3, shot_slc=pe_slc)

        if verbose:
            logger.info(f"Final target kspace shape: (Coil, Slc, Time, Shots, Nofs, 1): {ksp.shape}")

        # also save only the kspace center shot for faster loading
        Nx_cent, Ny_cent = torch.where(coord_ofs_main.norm(dim=-1) == 0)
        Nx_cent = int(Nx_cent[0].item())
        Ny_cent = int(Ny_cent[0].item())
        ksp_recon = ksp[..., Nx_cent, Ny_cent].clone()
        if verbose:
            logger.info(f"Center kspace shot for target recon: (ix, iy): ({Nx_cent}, {Ny_cent})")

        # save
        torch.save(coord_ofs_main.clone(), main_dir / "coord_ofs.pt")
        torch.save(tt.clone(), main_dir / "times.pt")
        torch.save(ksp.clone(), main_dir / "ksp.pt")
        torch.save(ksp_recon.clone(), main_dir / "ksp_recon.pt")
        torch.save({"trj": trj, "grad": grad, "dcf": dcf, "trj_unscaled": trj_unscaled, "grad_unscaled": grad_unscaled}, main_dir / "trj.pt")

    # Save blip for coco correction
    blip_grad = torch.from_numpy(gs.tar_ofs_grad * gs.tar_ofs_gmax).float() # G/cm
    blip_grad = upsample_waveform(blip_grad, gs.dt_grad_us // gs.dt_adc_us) # to ADC rate
    blip_kmax = torch.tensor((gs.tar_ofs_kmax * gs.fov_x, gs.tar_ofs_kmax * gs.fov_y)).float() # cycles/img
    torch.save({"grad": blip_grad, "kmax": blip_kmax}, Path(out_path) / "blip_offset.pt")

    # export HDR
    save_yaml(asdict(header), os.path.join(out_path, "header.yaml"))
    save_yaml(hdr, os.path.join(out_path, "full_header.yaml"))
    torch.save(noise.clone(), Path(out_path) / "noise.pt")
    torch.save(psi_half_inv.clone(), Path(out_path) / "psi_half_inv.pt")
    torch.save(coil_basis.clone(), Path(out_path) / "coil_basis.pt")

    logger.success(f"Extracted festive kspace to {out_path}.")

    if verbose:
        logger.info(f"Total time taken: {perf_counter() - t_start:.2f} seconds")
        logger.remove(SINK_ID)

    return