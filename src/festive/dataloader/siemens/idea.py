"""
Helper functions for loading Siemens data.
"""
from loguru import logger
import numpy as np
from typing import Tuple, Sequence
from twixtools.geometry import Geometry

from festive.dataloader.psdconfig import PSDHeaderFestive, ScanPlane


def parse_alFree(x):
    if isinstance(x, list) and len(x) == 0:
        return 0
    return int(x)

def parse_bin_arr(x):
    barr = []
    for i in range(31):
        barr.append(x % 2)
        x = x // 2
    return barr

def get_orientation_info(header: PSDHeaderFestive, hdr: dict, geometry: Sequence[Geometry]) -> Tuple[PSDHeaderFestive, ScanPlane, bool]:
    """
    Extract orientation information from Siemens header.

    Parameters
    ----------
    hdr : dict
        Siemens header extracted as a dictionary from twix object
    header : PSDHeaderFestive
        PSD header.

    Returns
    -------
    header : PSDHeaderFestive
        PSD header with orientation information.
    base_plane : ScanPlane
        Base excitation plane. For oblique, this is the plane from which oblique rotation is taken.
        i.e. T>C has T as base plane.
    is_oblique : bool
        Whether the scan is oblique.

    Notes:
    - Currently only supports head first / supine patient positioning.
    - Siemens gradient coordinate convention is +x = Left (patient left), +y = Posterior (back head), +z = Head (Superior)
    - My implementation's convention is that +x = Right (patient right), +y = Anterior (front head), +z = Head (Superior)
        - So the coordinates I define in the x / y in-plane are 180 degrees out of phase with siemens.
    """

    # ensure patient position if HFS
    if not (geometry[0].patient_position == "HFS"):
        logger.warning(f"Patient position is not Head-First Supine, got: {geometry[0].patient_position}. Coordinates will be incorrect.")
        raise ValueError(f"Patient position is not Head-First Supine, got: {geometry[0].patient_position}. Coordinates will be incorrect.")

    logger.info(f"Scan Geometry: Patient_Position={geometry[0].patient_position}, Inplane_Rot={geometry[0].inplane_rot}, Normal={geometry[0].normal}")

    # gather offsets
    Nslc = len(geometry)
    # NOTE: flip x / y offsets. Siemens uses +x = Left, +y = Posterior. I use +x = Right, +y = Anterior. (LPS -> RAS)
    ofs_x = [geometry[i].offset[0] for i in range(Nslc)] # [mm]
    ofs_y = [geometry[i].offset[1] for i in range(Nslc)] # [mm]
    ofs_z = [geometry[i].offset[2] for i in range(Nslc)] # [mm]

    # Start with slice information
    header.Nslc = Nslc
    header.dslc = hdr['Dicom']['dThickness']
    dslc_pct = hdr['Dicom']['dDistFact']
    if type(hdr['Dicom']['dDistFact']) == str and hdr['Dicom']['dDistFact'] == '':
        dslc_pct = 0.0
    header.dslc_spacing = dslc_pct * header.dslc

    # Create normal vector
    header.coord.slcnormal = [0.0, 0.0, 0.0]
    header.coord.slcnormal[0] = hdr['MeasYaps']['sAdjData']['sAdjVolume']['sNormal'].get('dSag', 0.0)
    header.coord.slcnormal[1] = hdr['MeasYaps']['sAdjData']['sAdjVolume']['sNormal'].get('dCor', 0.0)
    header.coord.slcnormal[2] = hdr['MeasYaps']['sAdjData']['sAdjVolume']['sNormal'].get('dTra', 0.0)

    # Initializations: Convention for Transverse A-->P
    header.coord.rotations = [0, 0, 0]
    header.coord.freq_dir  = "+x" # R
    header.coord.phase_dir = "+y" # A 
    header.coord.slice_dir = "+z" # S

    # extract plane
    siemens_plane = hdr["Dicom"]["tOrientation"]
    inplane_rot = geometry[0].inplane_rot
    inplane_rot_deg = np.round(inplane_rot * 180 / np.pi * 100).item() / 100
    header.coord.inplane_rot = inplane_rot_deg

    # For oblique scans
    base_plane = None
    is_oblique = False
    if ('>' in str(siemens_plane)):
        logger.info(f"Seq detected to be rotated acq via oblique tOrientation = {siemens_plane}.")
        header.plane = ScanPlane.OBLIQUE.value
        rot_order = "xyz"
        
        # make sure we have all 3 planes in string. 
        # string can be T > C-15.0 > S10.0 or T > C-15.0 or T > S10.0. want a general
        # way to parse this.
        siemens_plane_str = str(siemens_plane).strip().upper().replace(" ", "")
        T_in_str = "T" in siemens_plane_str
        C_in_str = "C" in siemens_plane_str
        S_in_str = "S" in siemens_plane_str
        if not (T_in_str and C_in_str and S_in_str):
            # put last one in 
            if not T_in_str: 
                siemens_plane_str = siemens_plane_str + ">T0.0"
            if not C_in_str:
                siemens_plane_str = siemens_plane_str + ">C0.0"
            if not S_in_str:
                siemens_plane_str = siemens_plane_str + ">S0.0"
        logger.info(f"Parsed siemens plane string: {siemens_plane_str}")

        # NOTE TO SELF AS I FINISH ROTATIONS:
        # - i think in-plane rotation should be the first rotation applied, then oblique 1 then oblique 2. 
        # - need to try Sag ones and Cor 2 oblique cases. all should work since fixing in-plane phase issue.

        base_plane_str = siemens_plane_str.split(">")[0]
        second_plane = siemens_plane_str.split(">")[1]
        second_plane_str = second_plane[0]
        second_plane_ang = float(second_plane[1:])
        third_plane = siemens_plane_str.split(">")[2]
        third_plane_str = third_plane[0]
        third_plane_ang = float(third_plane[1:])
        logger.info(f"Oblique presentation: {base_plane_str} > {second_plane_str} ({second_plane_ang} deg) > {third_plane_str} ({third_plane_ang} deg) ")
        if base_plane_str == "T":
            base_plane = ScanPlane.AXIAL.value
            # NOTE: I have some uncertainty on if the order should be "xyz" or "yxz". but def swapped between cases for diff second_plane_str.
            if second_plane_str == "C":
                # rotation from T to C is about X axis
                header.coord.rotations[0] = second_plane_ang
                # rotation from T to S is about Y axis
                header.coord.rotations[1] = third_plane_ang
                rot_order = "zxy"
            elif second_plane_str == "S":
                # rotation from T to S is about Y axis
                header.coord.rotations[1] = second_plane_ang
                # rotation from T to C is about X axis
                header.coord.rotations[0] = third_plane_ang
                rot_order = "zyx"
        elif base_plane_str == "S":
            # TODO: need to determine polarities of sagital rotations still.
            base_plane = ScanPlane.SAGITTAL.value
            if second_plane_str == "T":
                # S --> T: rotation about -y axis
                header.coord.rotations[1] = second_plane_ang * -1
                # S --> C: rotation about z axis
                header.coord.rotations[2] = third_plane_ang
                rot_order = "xyz"
            elif second_plane_str == "C":
                # S --> C: rotation about z axis
                header.coord.rotations[2] = second_plane_ang
                # S --> T: rotation about -y axis
                header.coord.rotations[1] = third_plane_ang * -1
                rot_order = "xzy"
        elif base_plane_str == "C":
            # TODO: need to verify polarities of coronal rotations still.
            base_plane = ScanPlane.CORONAL.value
            if second_plane_str == "T":
                # C --> T: rotation about -x axis
                header.coord.rotations[0] = second_plane_ang * -1
                # C --> S: rotation about z axis (TODO: plus or minus?)
                header.coord.rotations[2] = third_plane_ang
                rot_order = "yxz"
            elif second_plane_str == "S":
                # C --> S: rotation about x axis
                header.coord.rotations[2] = second_plane_ang
                # C --> T: rotation about -z axis
                header.coord.rotations[0] = third_plane_ang * -1
                rot_order = "yzx"

        else:
            raise ValueError(f"Unknown base plane for siemens: \"{base_plane}\"")
        is_oblique = True
        header.coord.rot_order = rot_order
    else:
        if "transversal" in siemens_plane.lower():
            header.plane = ScanPlane.AXIAL.value
            base_plane = ScanPlane.AXIAL.value
        elif "sagittal" in siemens_plane.lower():
            header.plane = ScanPlane.SAGITTAL.value
            base_plane = ScanPlane.SAGITTAL.value
        elif "coronal" in siemens_plane.lower():
            header.plane = ScanPlane.CORONAL.value
            base_plane = ScanPlane.CORONAL.value
        else:
            raise ValueError(f"Unknown plane for siemens: {siemens_plane}")

    # Define coordinate normal for base plane
    header.base_plane = base_plane
    if base_plane == ScanPlane.AXIAL.value:
        header.coord.slice_dir = "+z"
        if np.isclose(inplane_rot_deg, 0):
            logger.info(f"Detected transverse A-->P")
            header.coord.freq_dir = "+x"
            header.coord.phase_dir = "+y"
        elif np.isclose(inplane_rot_deg, 180):
            logger.info(f"Detected transverse P-->A")
            header.coord.freq_dir = "-x"
            header.coord.phase_dir = "-y"
        elif np.isclose(inplane_rot_deg, 90):
            logger.info(f"Detected transverse R-->L")
            header.coord.freq_dir = "+y"
            header.coord.phase_dir = "-x"
        elif np.isclose(inplane_rot_deg, -90):
            logger.info(f"Detected transverse L-->R")
            header.coord.freq_dir = "-y"
            header.coord.phase_dir = "+x"
        else:
            # Arbitrary rotation
            logger.warning(f"Detected arbitrary in-plane transverse rotation of {inplane_rot_deg} degrees.")
            if is_oblique:
                raise NotImplementedError("Arbitrary in-plane rotation is not supported for oblique scans.")
            header.coord.freq_dir = "+x"
            header.coord.phase_dir = "+y"
            header.coord.rotations[2] = inplane_rot_deg
    elif base_plane == ScanPlane.SAGITTAL.value:
        logger.warning(f"Seq detected to be sagittal acq via tOrientation = {siemens_plane}, but not validated yet.")
        header.coord.slice_dir = "+x"
        if np.isclose(inplane_rot_deg, 0):
            logger.info("Detected sagittal A-->P")
            header.coord.freq_dir = "-z"
            header.coord.phase_dir = "+y"
        elif np.isclose(inplane_rot_deg, 180):
            logger.info("Detected sagittal P-->A")
            header.coord.freq_dir = "+z"
            header.coord.phase_dir = "-y"
        elif np.isclose(inplane_rot_deg, 90):
            logger.info("Detected sagittal H-->F")
            header.coord.freq_dir = "+y"
            header.coord.phase_dir = "+z"
        elif np.isclose(inplane_rot_deg, -90):
            logger.info("Detected sagittal F-->H")
            header.coord.freq_dir = "-y"
            header.coord.phase_dir = "-z"
        else:
            logger.warning(f"Detected arbitrary in-plane sagittal rotation of {inplane_rot_deg} degrees.")
            if is_oblique:
                raise NotImplementedError("Arbitrary in-plane rotation is not supported for oblique scans.")
            header.coord.freq_dir = "-z"
            header.coord.phase_dir = "+y"
            header.coord.rotations[0] = inplane_rot_deg
    elif base_plane == ScanPlane.CORONAL.value:
        header.coord.slice_dir = "-y"
        if np.isclose(inplane_rot_deg, 0):
            logger.info("Detected coronal R-->L")
            header.coord.freq_dir = "+z"
            header.coord.phase_dir = "-x"
        elif np.isclose(inplane_rot_deg, 180):
            logger.info("Detected coronal L-->R")
            header.coord.freq_dir = "-z"
            header.coord.phase_dir = "+x"
        elif np.isclose(inplane_rot_deg, 90):
            logger.info("Detected coronal F-->H")
            header.coord.freq_dir = "-x"
            header.coord.phase_dir = "-z"
        elif np.isclose(inplane_rot_deg, -90):
            logger.info("Detected coronal H-->F")
            header.coord.freq_dir = "+x"
            header.coord.phase_dir = "+z"
        else:
            logger.warning(f"Detected arbitrary in-plane sagittal rotation of {inplane_rot_deg} degrees.")
            if is_oblique:
                raise NotImplementedError("Arbitrary in-plane rotation is not supported for oblique scans.")
            header.coord.freq_dir = "+z"
            header.coord.phase_dir = "-x"
            header.coord.rotations[1] = -1 * inplane_rot_deg
    else:
        raise ValueError(f"Unknown base plane for siemens: \"{base_plane}\"")

    # compute isocenter
    x_iso = (ofs_x[0] + ofs_x[-1]) / 2
    y_iso = (ofs_y[0] + ofs_y[-1]) / 2
    z_iso = (ofs_z[0] + ofs_z[-1]) / 2
    header.coord.isopos = [x_iso, y_iso, z_iso]   

    # NOTE: acquired positions are not exaaaactly what is listed on the header because we only rotate slice acq by 
    # the header's slicenormal, and then excite without in-plane shifts. so slcpos is just 
    if base_plane == ScanPlane.AXIAL.value:
        header.coord.slcpos = [(ofs_z[i]) / abs(header.coord.slcnormal[2]) for i in range(Nslc)]
        if not is_oblique and (abs(x_iso) > 1e-5 or abs(y_iso) > 1e-5):
            logger.warning(f"Isocenter offset was set to non-zero value for axial scan: (R, A) = {x_iso}, {y_iso}. This isn't actually implemented.")
    elif base_plane == ScanPlane.SAGITTAL.value:
        header.coord.slcpos = [(ofs_x[i]) / abs(header.coord.slcnormal[0]) for i in range(Nslc)]
        if not is_oblique and (abs(y_iso) > 1e-5 or abs(z_iso) > 1e-5):
            logger.warning(f"Isocenter offset was set to non-zero value for sagittal scan: (A, H) = {y_iso}, {z_iso}. This isn't actually implemented.")
    elif base_plane == ScanPlane.CORONAL.value:
        header.coord.slcpos = [(ofs_y[i]) / abs(header.coord.slcnormal[1]) for i in range(Nslc)]
        if not is_oblique and (abs(x_iso) > 1e-5 or abs(z_iso) > 1e-5):
            logger.warning(f"Isocenter offset was set to non-zero value for coronal scan: (R, H) = {x_iso}, {z_iso}. This isn't actually implemented.")
    else:
        raise ValueError(f"Unknown base plane for siemens: {base_plane}")

    # NOTE: this can be extracted from the sequence, but setting in-plane slice offsets in the sequence do not actually affect the scan yet.
    # Since this requires time-modulated phase per slice, which is not supported by the sequence yet.
    # To shift the slice in-plane, use `fov_shifts` in the recon pipelines, which shifts the in-plane slice positions by x mm in left/right inplane dims.
    header.coord.isopos = [0.0, 0.0, 0.0]

    logger.info(f"Base Excitation Plane: {base_plane}, {Nslc} slices at positions: {header.coord.slcpos}")

    return header, base_plane, is_oblique