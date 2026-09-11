import torch
import warnings
from typing import Optional, Union
from einops import einsum
from jaxtyping import Float
from loguru import logger

from ..consts import GAMMABAR_HZ_TESLA
from ..dataloader.coordinates import logical_to_physical_tensor
from ..dataloader.psdconfig import PSDHeader, MriVendor

# simplification of general coco terms for alpha=0.5, g=0
COCO_NAMES = ["(gx^2 + gy^2)z^2", "gz^2 (x^2 + y^2) / 4", "-xz gx gz", "-yz gy gz"]

Z0x_HARDCODE = None
Z0y_HARDCODE = None
def set_hardcoded_z0(z0x_val: Optional[float], z0y_val: Optional[float]):
    """
    Set the global values for Z0x_HARDCODE and Z0y_HARDCODE which are hard-coded deviation params in z0x/z0y.
    Params should be either None or a float in [m].
    This is for debugging different z0x/z0y deviation values if needed.
    """
    global Z0x_HARDCODE, Z0y_HARDCODE
    Z0x_HARDCODE = z0x_val
    Z0y_HARDCODE = z0y_val

# bernstein 1998 paper
COCO_NAMES_GENERAL = [
    "(1 / 2B0) (a^2 gz^2 + g^2) x^2",
    "(1 / 2B0) ((a-1)^2 gz^2 + g^2) y^2",
    "(1 / 2B0) (gx^2 + gy^2) z^2",
    "(1 / B0) (-g gz) x y",
    "(1 / B0) (g gx + (a-1) gy gz) y z",
    "(1 / B0) (g gy - a gx gz) x z",
    "-(1 / (2 B0^2)) gx (a^2 gz^2 + g^2) x^3",
    "-(1 / (2 B0^2)) gy ((a-1)^2 gz^2 + g^2) y^3",
    "-(1 / (2 B0^2)) gz (gx^2 + gy^2) z^3",
    "-(1 / (2 B0^2)) [gy (a^2 gz^2 + g^2) - 2 g gx gz] x^2 y",
    "-(1 / (2 B0^2)) [gz (a^2 gz^2 + g^2) + 2 gx (g gy - a gx gz)] x^2 z",
    "-(1 / (2 B0^2)) [gx (a-1)^2 gz^2 + g^2 gx - 2 g gy gz] x y^2",
    "-(1 / (2 B0^2)) [(a-1)^2 gz^3 + g^2 gz + 2 gy (g gx + (a-1) gy gz)] y^2 z",
    "-(1 / (2 B0^2)) [gx (gx^2 + gy^2) + 2 gz (g gy - a gx gz)] x z^2",
    "-(1 / (2 B0^2)) [gy (gx^2 + gy^2) + 2 gz (g gx + (a-1) gy gz)] y z^2",
    "-(1 / (B0^2)) [g (gx^2 + gy^2 - gz^2) - gx gy gz] x y z",
]

def get_coco_phase_axial(
    grad: Float[torch.Tensor, "Nt ... d"],  # [T / m]
    header: PSDHeader,
    correct_asym_dev: bool = False,
    dont_exponentiate: bool = False,
) -> Float[torch.Tensor, "Nz Nt ..."]:
    """
    Simplified concomittant phase for axial acquisition which is a direct k-space correction.
    Only applicable for axial acquisitions (gz must be 0).

    Calculate the concominant phase from gradient for an axial acquisition at
    slice positions `zpos` with gradient `grad` and B0 field strength `B0`.

    Parameters  
    ----------
    grad : torch.Tensor
        Gradient tensor with shape (*trj_size, d).
        Scaled [T/m] (going [G/cm] --> [T/m]: grad /= 100)
    header : PSDHeader
        Header information for acquisition.
    correct_asym_dev: bool
        Whether to correct for asymmetric deviation from vendor correct.
        If true, adds in manually fit asymmetric deviation terms.

    Returns
    -------
    torch.Tensor
        Concomitant phase complex tensor with shape (Nz, Nt, ...).
        Correct kspace by ksp = ksp * coco_phase
    """

    B0 = header.B0
    dt = header.dt
    vendor = header.vendor
    zpos = torch.tensor(header.coord.slcpos, device=grad.device, dtype=grad.dtype) * 1e-3 # [mm] -> [m]

    grad = grad.clone()
    if header.vendor.lower() == MriVendor.SIEMENS.value.lower():
        # flip X/Y gradients, as siemens logical XY gradients are flipped.
        grad[..., 0] *= -1
        grad[..., 1] *= -1

    # go to actually acquired gradient
    if len(header.coord.freq_dir) > 0:
        grad = logical_to_physical_tensor(grad, header)

    gx = grad[..., 0]  # T / m
    gy = grad[..., 1]  # T / m

    # check that gz is basically 0 
    if grad.shape[-1] == 3:
        gz = grad[..., 2]
        gz_max = gz.abs().max()
        if gz_max > 1e-4:
            raise ValueError(f"get_coco_phase_axial() called when Gz is not ~=0. got Gz max = {gz_max*100} G/cm")

    # Default 2nd order term: [(gx^2 + gy^2) / (2 B0)] z^2
    gx2 = gx.square()
    gy2 = gy.square()
    coco_term = (gx2 + gy2) / (2 * B0)
    coco_term = einsum(coco_term, (zpos**2), "..., Nz -> ... Nz")  # Nz Nt ...

    # If z0x_dev / z0y_dev terms included
    z0x_dev = header.z0x_dev
    z0y_dev = header.z0y_dev
    z0x_vendor = header.z0x
    z0y_vendor = header.z0y
    if Z0x_HARDCODE is not None:
        logger.warning(f"Using hardcoded z0x: {Z0x_HARDCODE}")
        z0x_dev = Z0x_HARDCODE
    if Z0y_HARDCODE is not None:
        logger.warning(f"Using hardcoded z0y: {Z0y_HARDCODE}")
        z0y_dev = Z0y_HARDCODE
    z0x_true = z0x_vendor + z0x_dev
    z0y_true = z0y_vendor + z0y_dev

    if correct_asym_dev and ((abs(z0x_dev) > 1e-12) or (abs(z0y_dev) > 1e-12)):
        # Linear in z term: [(gx^2 z0x_dev + gy^2 z0y_dev) / B0] z
        coco_dev1 = (gx2 * z0x_dev + gy2 * z0y_dev) / B0
        coco_dev1 = einsum(coco_dev1, zpos, "..., Nz -> ... Nz")
        # 0th order term: [(gx^2 (z0x_true^2 - z0x_vendor^2) + gy^2 (z0y_true^2 - z0y_vendor^2)) / (2 B0)]
        coco_dev2 = (gx2 * (z0x_true ** 2 - z0x_vendor ** 2) + gy2 * (z0y_true ** 2 - z0y_vendor ** 2)) / (2 * B0)
        coco_dev2 = coco_dev2[..., None].repeat_interleave(zpos.shape[0], dim=-1)
        # add terms together
        coco_term = coco_term + coco_dev1 + coco_dev2

    # Integrate
    coco_term = torch.cumulative_trapezoid(coco_term, dx=dt, dim=0) * GAMMABAR_HZ_TESLA
    coco_term = torch.cat([coco_term[:1] * 0, coco_term], dim=0)  # [Nt, ..., Nz]
    coco_term = coco_term.moveaxis(-1, 0).clone() # [Nz, Nt, ...]

    if vendor.lower() == MriVendor.SIEMENS.value.lower():
        # flip coco term
        coco_term = -1 * coco_term

    # Return exponentiated
    if dont_exponentiate:
        return coco_term * 2 * torch.pi
    
    return torch.exp(1j * 2 * torch.pi * coco_term)


def get_coco_phase_axial_splits(
    grad: Float[torch.Tensor, "Nt ... d"],  # [T / m]
    header: PSDHeader,
) -> Float[torch.Tensor, "Nz Nt ..."]:
    """
    Simplified concomittant phase for axial acquisition which is a direct k-space correction.
    Only applicable for axial acquisitions (gz must be 0).

    Calculate the concominant phase from gradient for an axial acquisition at
    slice positions `zpos` with gradient `grad` and B0 field strength `B0`.

    Parameters  
    ----------
    grad : torch.Tensor
        Gradient tensor with shape (*trj_size, d).
        Scaled [T/m] (going [G/cm] --> [T/m]: grad /= 100)
    header : PSDHeader
        Header information for acquisition.

    Returns
    -------
    torch.Tensor
        0th order phase with shape (Nt, ...) and zth order with (Nt, ...)
    """

    B0 = header.B0
    dt = header.dt
    vendor = header.vendor

    grad = grad.clone()
    if header.vendor.lower() == MriVendor.SIEMENS.value.lower():
        # flip X/Y gradients, as siemens logical XY gradients are flipped.
        grad[..., 0] *= -1
        grad[..., 1] *= -1

    # go to actually acquired gradient
    if len(header.coord.freq_dir) > 0:
        grad = logical_to_physical_tensor(grad, header)

    gx = grad[..., 0]  # T / m
    gy = grad[..., 1]  # T / m

    # check that gz is basically 0 
    if grad.shape[-1] == 3:
        gz = grad[..., 2]
        gz_max = gz.abs().max()
        if gz_max > 1e-4:
            raise ValueError(f"get_coco_phase_axial() called when Gz is not ~=0. got Gz max = {gz_max*100} G/cm")

    # If z0x_dev / z0y_dev terms included
    z0x_dev = header.z0x_dev
    z0y_dev = header.z0y_dev
    z0x_vendor = header.z0x
    z0y_vendor = header.z0y
    z0x_true = z0x_vendor + z0x_dev
    z0y_true = z0y_vendor + z0y_dev

    gx2 = gx.square()
    gy2 = gy.square()

    # Linear in z term: [(gx^2 z0x_dev + gy^2 z0y_dev) / B0] z
    coco_zth = (gx2 * z0x_dev + gy2 * z0y_dev) / B0
    # 0th order term: [(gx^2 (z0x_true^2 - z0x_vendor^2) + gy^2 (z0y_true^2 - z0y_vendor^2)) / (2 B0)]
    coco_0th = (gx2 * (z0x_true ** 2 - z0x_vendor ** 2) + gy2 * (z0y_true ** 2 - z0y_vendor ** 2)) / (2 * B0)

    # Integrate
    coco_zth = torch.cumulative_trapezoid(coco_zth, dx=dt, dim=0) * GAMMABAR_HZ_TESLA
    coco_zth = torch.cat([coco_zth[:1] * 0, coco_zth], dim=0)  # [Nt, ...] # rad / m

    coco_0th = torch.cumulative_trapezoid(coco_0th, dx=dt, dim=0) * GAMMABAR_HZ_TESLA
    coco_0th = torch.cat([coco_0th[:1] * 0, coco_0th], dim=0)  # [Nt, ...] # rad

    if vendor.lower() == MriVendor.SIEMENS.value.lower():
        # flip coco term
        coco_0th = -1 * coco_0th
        coco_zth = -1 * coco_zth

    # To rad and rad / m
    coco_0th = coco_0th * 2 * torch.pi
    coco_zth = coco_zth * 2 * torch.pi

    return coco_0th, coco_zth


def form_coco_spatials(
    coords: Float[torch.Tensor, "... d"], 
    header: Optional[PSDHeader] = None,
    order: int = 2,
    correct_asym_dev: bool = False,
    ) -> Float[torch.Tensor, "Ncoco ..."]:
    """
    Form concomittant bases. Useful for sagittal / coronal acquisitions.

    Parameters
    ----------
    coords : torch.Tensor
        Input coordinates with shape (..., 3) representing (x, y, z) positions.
        Scaled [m]
    
    header : Optional[PSDHeader]
        Header information for acquisition.
        For scan coordinates and the coco offests, if they exist.
    order : int
        Order of concomitant terms to compute. Must be 2, 3, or 4. 
    correct_asym_dev: bool
        Whether to correct for asymmetric deviation from vendor correct.
        If true, adds in manually fit asymmetric deviation terms.

    Returns
    -------
    torch.Tensor
        Concomitant bases in shape (Ncoco, *input_shape)
        Ncoco = 4 for 2nd order and 29 through 4th order. Add 2 for asymmetric
        deviation terms, giving Ncoco = 6 or 31 when `correct_asym_dev` is True.
    """
    assert order in [2, 3, 4], f"order must be 2, 3, or 4. got {order}"

    # defaults
    z0x = 0 # what vendor correct
    z0y = 0 # what vendor correct
    z0x_dev = 0 # deviation from vendor correct
    z0y_dev = 0 # deviation from vendor correct
    axes_signs = [1, 1, 1]
    
    if header is not None:
        if correct_asym_dev:
            z0x_dev = header.z0x_dev
            z0y_dev = header.z0y_dev
            if Z0x_HARDCODE is not None:
                logger.warning(f"Using hardcoded z0x: {Z0x_HARDCODE}")
                z0x_dev = Z0x_HARDCODE
            if Z0y_HARDCODE is not None:
                logger.warning(f"Using hardcoded z0y: {Z0y_HARDCODE}")
                z0y_dev = Z0y_HARDCODE

        if header.vendor.lower() == MriVendor.SIEMENS.value.lower():
            # siemens hasn't corrected these terms
            z0x = header.z0x + z0x_dev
            z0y = header.z0y + z0y_dev
        else:
            # GE corrected the vendor set part; we just need to correct any residual
            z0x = z0x_dev
            z0y = z0y_dev

    has_asym_dev_terms = False
    if correct_asym_dev and ((abs(z0x_dev) > 1e-12) or (abs(z0y_dev) > 1e-12)):
        has_asym_dev_terms = True
    
    axes_signs = torch.tensor(axes_signs).to(coords.device).to(coords.dtype)

    d = coords.shape[-1]
    x = coords[..., 0]
    y = coords[..., 1]
    if d == 2:
        z = x * 0
    else:
        z = coords[..., 2]

    x = x * axes_signs[0]
    y = y * axes_signs[1]
    z = z * axes_signs[2]

    Ncoeff = {
        2: 4,
        3: 14,
        4: 29,
    }[order]
    if has_asym_dev_terms:
        Ncoeff += 2
    coco = torch.zeros((Ncoeff, *x.shape), dtype=x.dtype, device=x.device)

    # Second order
    coco[0]  = z ** 2
    coco[1]  = (x ** 2 + y ** 2)
    coco[2]  = x * (z + z0x)
    coco[3]  = y * (z + z0y)

    if order >= 3:
        # Third order
        coco[4]  = x ** 3
        coco[5]  = y ** 3
        coco[6]  = z ** 3
        coco[7]  = x * x * y
        coco[8]  = x * x * z
        coco[9]  = x * y * y
        coco[10] = y * y * z 
        coco[11] = x * z * z
        coco[12] = y * z * z
        coco[13] = x * y * z
    
    if order >= 4:
        # Fourth order: all 15 degree-four monomials in x, y, z.
        coco[14] = x ** 4
        coco[15] = y ** 4
        coco[16] = z ** 4
        coco[17] = x * x * x * y
        coco[18] = x * x * x * z
        coco[19] = x * y * y * y
        coco[20] = y * y * y * z
        coco[21] = x * z * z * z
        coco[22] = y * z * z * z
        coco[23] = x * x * y * y
        coco[24] = x * x * z * z
        coco[25] = y * y * z * z
        coco[26] = x * x * y * z
        coco[27] = x * y * y * z
        coco[28] = x * y * z * z

    if has_asym_dev_terms:
        # add in 2 additional asym dev terms
        coco[-2] = z
        coco[-1] = torch.ones_like(z)

    return coco


def _solve_tao_coco_preemphasis(
    gx_target: torch.Tensor,
    gy_target: torch.Tensor,
    gz_target: torch.Tensor,
    B0: float,
    z0x: float,
    z0y: float,
):
    """
    Tao et al. Eqs. 11-12 for equal transverse-gradient offsets
    https://onlinelibrary.wiley.com/doi/epdf/10.1002/mrm.26315?saml_referrer
    """
    z0_scale = max(abs(z0x), abs(z0y), 1e-12)
    if abs(z0x - z0y) > 0.04 * z0_scale:
        logger.warning(
            "The GE analytic concomitant-gradient solution assumes "
            f"z0x == z0y, but got z0x={z0x} m and z0y={z0y} m."
        )
    z0 = 0.5 * (z0x + z0y)

    # Direct evaluation of Cardano's formula loses useful precision in
    # float32 because its leading terms nearly cancel. Evaluate Eqs. 11-12 in
    # float64, then return the played gradients in the input dtype.
    output_dtype = gx_target.dtype
    gx_target = gx_target.to(torch.float64)
    gy_target = gy_target.to(torch.float64)
    gz_target = gz_target.to(torch.float64)

    # Cubic coefficients from Eq. 12 / Appendix Eq. B2:
    #   a1*gz_play^3 + a2*gz_play^2 + a3*gz_play + a4 = 0.
    a1 = z0 ** 2 / 4
    a2 = -gz_target * z0 ** 2 / 4 - B0 * z0
    a3 = B0 * z0 * gz_target + B0 ** 2
    a4 = -B0 ** 2 * gz_target + B0 * z0 * (
        gx_target.square() + gy_target.square()
    )

    delta0 = a2.square() - 3 * a1 * a3
    delta1 = 2 * a2.pow(3) - 9 * a1 * a2 * a3 + 27 * a1 ** 2 * a4
    discriminant = (delta1.square() - 4 * delta0.pow(3)).clamp_min(0)
    sqrt_discriminant = discriminant.sqrt()

    # Eq. 12a. Either sign gives the same Cardano sum A + delta0/A;
    # selecting the larger-magnitude argument reduces cancellation.
    cardano_plus = 0.5 * (delta1 + sqrt_discriminant)
    cardano_minus = 0.5 * (delta1 - sqrt_discriminant)
    cardano_argument = torch.where(
        cardano_plus.abs() >= cardano_minus.abs(),
        cardano_plus,
        cardano_minus,
    )
    A = cardano_argument.sign() * cardano_argument.abs().pow(1 / 3)

    # If A=delta0=0, the cubic has a triple root and the Cardano sum is zero.
    safe_A = torch.where(A == 0, torch.ones_like(A), A)
    cardano_sum = torch.where(A == 0, torch.zeros_like(A), A + delta0 / safe_A)
    gz_play = -(a2 + cardano_sum) / (3 * a1)

    # Eqs. 11b-c.
    transverse_denominator = B0 - gz_play * z0 / 2
    gx_play = B0 * gx_target / transverse_denominator
    gy_play = B0 * gy_target / transverse_denominator

    return (
        gx_play.to(output_dtype),
        gy_play.to(output_dtype),
        gz_play.to(output_dtype),
    )


def form_coco_temporals(
    grad: Float[torch.Tensor, "... d"], 
    header: PSDHeader,
    times: Optional[Float[torch.Tensor, "T"]] = None,
    order: int = 2,
    correct_asym_dev: bool = False,
    convert_grad_to_physical = True,
) -> Float[torch.Tensor, "Ncoco ..."]:
    """
    Create temporal bases for concomittant phase. Useful for sagittal / coronal acquisitions.

    Parameters
    ----------
    grad : torch.Tensor
        Logical gradient tensor with shape (*trj_size, d).
        Scaled [T/m] (going [G/cm] --> [T/m]: grad /= 100)
    header : PSDHeader
        Header information for acquisition.
    times : Optional[torch.Tensor]
        Time points corresponding to gradient samples, for non-uniform time steps.
        Shape (T,). If None, uniform time steps from header.dt are assumed.
    order : int
        Order of concomitant terms to compute. Must be 2, 3, or 4.
    correct_asym_dev: bool
        Whether to correct for asymmetric deviation from vendor correct.
        If true, adds in manually fit asymmetric deviation terms.

    Returns
    -------
    torch.Tensor
        Temporal bases with shape (Ncoco, *trj_size).
    """

    # logical_rotation_matrix
    d = grad.shape[-1]
    trj_size = grad.shape[:-1]
    dt = header.dt  # [s]

    if d == 2:
        grad = torch.concatenate([grad, grad[..., 0:1] * 0], dim=-1)

    grad = grad.clone()
    if header.vendor.lower() == MriVendor.SIEMENS.value.lower():
        # flip X/Y gradients, as siemens logical XY gradients are flipped.
        grad[..., 0] *= -1
        grad[..., 1] *= -1

    # logical rotation on gradient
    if convert_grad_to_physical and len(header.coord.freq_dir) > 0:
        grad = logical_to_physical_tensor(grad, header)

    # Unpack components in true coordinate system
    gx = grad[..., 0]
    gy = grad[..., 1]
    gz = grad[..., 2]

    if header.vendor.lower() == MriVendor.SIEMENS.value.lower():
        # Siemens first-order concomitant-field pre-emphasis:
        #   B_coco,z = (gx**2 * z0x + gy**2 * z0y) / B0 * z
        # It is canceled by playing the negative. 
        # NOTE: pretty minimal change though.
        if (abs(header.z0x) > 1e-12) or (abs(header.z0y) > 1e-12):
            delta_gz_coco = -(gx.square() * header.z0x + gy.square() * header.z0y) / header.B0
            gz = gz + delta_gz_coco
    elif header.vendor.lower() == MriVendor.GE.value.lower():
        # GE implements the full concomitant field correction on MAGNUS, so we need to solve 
        # for correction on all three axes in general.
        if (abs(header.z0x) > 1e-12) or (abs(header.z0y) > 1e-12):
            gx, gy, gz = _solve_tao_coco_preemphasis(
                gx,
                gy,
                gz,
                header.B0,
                header.z0x,
                header.z0y,
            )

    Ncoeff = {
        2: 4,
        3: 14,
        4: 29,
    }[order]

    B0 = header.B0
    B02 = B0 ** 2
    B03 = B0 ** 3
    gx2 = gx.square()
    gy2 = gy.square()
    gz2 = gz.square()
    

    alphas_coco = torch.zeros((Ncoeff, *trj_size), dtype=grad.dtype, device=grad.device)

    # Second order: q/(2 B0), where
    # q = (gx*z - gz*x/2)^2 + (gy*z - gz*y/2)^2.
    alphas_coco[0]  = (gx2 + gy2) / (2 * B0)
    alphas_coco[1]  = gz2 / (8 * B0)
    alphas_coco[2]  = -1 * (gx * gz) / (2 * B0)
    alphas_coco[3]  = -1 * (gy * gz) / (2 * B0)

    if order >= 3:
        # Third order: -u*q/(2 B0^2), with u = gx*x + gy*y + gz*z.
        alphas_coco[4]  = -gx * gz2 / (8 * B02)
        alphas_coco[5]  = -gy * gz2 / (8 * B02)
        alphas_coco[6]  = -gz * (gx2 + gy2) / (2 * B02)
        alphas_coco[7]  = -gy * gz2 / (8 * B02)
        alphas_coco[8]  = -((gz ** 3) / 4 - gx2 * gz) / (2 * B02)
        alphas_coco[9]  = -gx * gz2 / (8 * B02)
        alphas_coco[10] = -((gz ** 3) / 4 - gy2 * gz) / (2 * B02)
        alphas_coco[11] = -gx * (gx2 + gy2 - gz2) / (2 * B02)
        alphas_coco[12] = -gy * (gx2 + gy2 - gz2) / (2 * B02)
        alphas_coco[13] =  1 * (gx * gy * gz) / (B02)

    if order >= 4:
        # Fourth order:
        #   u^2*q/(2 B0^3) - q^2/(8 B0^3)
        # = (4*u^2*q - q^2)/(8 B0^3).
        # Coefficients below pair with spatial bases 14:29 exactly.
        alphas_coco[14] = gz2 * (16 * gx2 - gz2) / (128 * B03)                     # x^4
        alphas_coco[15] = gz2 * (16 * gy2 - gz2) / (128 * B03)                     # y^4
        alphas_coco[16] = -(gx2 + gy2) * (gx2 + gy2 - 4 * gz2) / (8 * B03)         # z^4
        alphas_coco[17] = gx * gy * gz2 / (4 * B03)                                 # x^3 y
        alphas_coco[18] = -gx * gz * (8 * gx2 - 5 * gz2) / (16 * B03)              # x^3 z
        alphas_coco[19] = gx * gy * gz2 / (4 * B03)                                 # x y^3
        alphas_coco[20] = -gy * gz * (8 * gy2 - 5 * gz2) / (16 * B03)              # y^3 z
        alphas_coco[21] = gx * gz * (5 * gx2 + 5 * gy2 - 2 * gz2) / (4 * B03)      # x z^3
        alphas_coco[22] = gy * gz * (5 * gx2 + 5 * gy2 - 2 * gz2) / (4 * B03)      # y z^3
        alphas_coco[23] = gz2 * (8 * gx2 + 8 * gy2 - gz2) / (64 * B03)             # x^2 y^2
        alphas_coco[24] = (                                                        # x^2 z^2
            8 * gx2.square()
            + 8 * gx2 * gy2
            - 19 * gx2 * gz2
            - gy2 * gz2
            + 2 * gz2.square()
        ) / (16 * B03)
        alphas_coco[25] = (                                                        # y^2 z^2
            8 * gx2 * gy2
            - gx2 * gz2
            + 8 * gy2.square()
            - 19 * gy2 * gz2
            + 2 * gz2.square()
        ) / (16 * B03)
        alphas_coco[26] = -gy * gz * (24 * gx2 - 5 * gz2) / (16 * B03)             # x^2 y z
        alphas_coco[27] = -gx * gz * (24 * gy2 - 5 * gz2) / (16 * B03)             # x y^2 z
        alphas_coco[28] = gx * gy * (4 * gx2 + 4 * gy2 - 9 * gz2) / (4 * B03)      # x y z^2

    # Asym terms. the below terms have already been modified by the vendor; we just correct any residual in the z0x coefficient value they aren't using.
    z0x_dev = header.z0x_dev
    z0y_dev = header.z0y_dev
    if Z0x_HARDCODE is not None:
        logger.warning(f"Using hardcoded z0x: {Z0x_HARDCODE}")
        z0x_dev = Z0x_HARDCODE
    if Z0y_HARDCODE is not None:
        logger.warning(f"Using hardcoded z0y: {Z0y_HARDCODE}")
        z0y_dev = Z0y_HARDCODE

    z0x_vendor = header.z0x
    z0y_vendor = header.z0y
    z0x_true = z0x_vendor + z0x_dev
    z0y_true = z0y_vendor + z0y_dev
    if correct_asym_dev and ((abs(z0x_dev) > 1e-12) or (abs(z0y_dev) > 1e-12)):
        dev_term1 = (gx.square() * z0x_dev + gy.square() * z0y_dev) / header.B0
        dev_term2 = (
            (gx.square() * (z0x_true ** 2 - z0x_vendor ** 2)) 
            + (gy.square() * (z0y_true ** 2 - z0y_vendor ** 2))
        ) / (2 * header.B0)
        alphas_coco = torch.cat([alphas_coco, dev_term1[None,], dev_term2[None,]], dim=0)
    
    if times is not None:
        alphas_coco = torch.cumulative_trapezoid(alphas_coco, x=times, dim=1) * GAMMABAR_HZ_TESLA
        alphas_coco = torch.cat([alphas_coco[:, :1] * 0, alphas_coco], dim=1)
    else:
        alphas_coco = torch.cumulative_trapezoid(alphas_coco, dx=dt, dim=1) * GAMMABAR_HZ_TESLA
        alphas_coco = torch.cat([alphas_coco[:, :1] * 0, alphas_coco], dim=1)

    # flip for Siemens? 
    if header.vendor.lower() == MriVendor.SIEMENS.value.lower():
        alphas_coco = -1 * alphas_coco

    return alphas_coco

def _multiply_quadratic_coefficients(lhs, rhs):
    """Multiply quadratic coefficient vectors in [x2, y2, z2, xy, yz, xz] order."""
    return (
        lhs[0] * rhs[0],
        lhs[1] * rhs[1],
        lhs[2] * rhs[2],
        lhs[0] * rhs[3] + lhs[3] * rhs[0],
        lhs[0] * rhs[5] + lhs[5] * rhs[0],
        lhs[1] * rhs[3] + lhs[3] * rhs[1],
        lhs[1] * rhs[4] + lhs[4] * rhs[1],
        lhs[2] * rhs[5] + lhs[5] * rhs[2],
        lhs[2] * rhs[4] + lhs[4] * rhs[2],
        lhs[0] * rhs[1] + lhs[1] * rhs[0] + lhs[3] * rhs[3],
        lhs[0] * rhs[2] + lhs[2] * rhs[0] + lhs[5] * rhs[5],
        lhs[1] * rhs[2] + lhs[2] * rhs[1] + lhs[4] * rhs[4],
        lhs[0] * rhs[4] + lhs[4] * rhs[0] + lhs[3] * rhs[5] + lhs[5] * rhs[3],
        lhs[1] * rhs[5] + lhs[5] * rhs[1] + lhs[3] * rhs[4] + lhs[4] * rhs[3],
        lhs[2] * rhs[3] + lhs[3] * rhs[2] + lhs[5] * rhs[4] + lhs[4] * rhs[5],
    )


def coco_general(
    grad: Float[torch.Tensor, "Nt ... d"],  # [T / m]
    coords: Float[torch.Tensor, "... d"],  # [m]
    B0: float,  # [T]
    dt: float,  # [s]
    g: Optional[Union[Float[torch.Tensor, "Nt ..."], float]] = None, # [T / m]
    alpha: float = 0.5,
    times: Optional[Float[torch.Tensor, "T"]] = None,
):
    """
    General coco model through 4th order.

    From: M. Bernstein, et al. "Concomitant Gradient Terms in Phase Contrast Imaging", MRM 1998.
    [https://onlinelibrary.wiley.com/doi/epdf/10.1002/mrm.1910390218] Equation A13


    Parameters
    ----------
    grad : torch.Tensor
        Gradient tensor with shape (*trj_size, d).
        Scaled [T/m] (going [G/cm] --> [T/m]: grad /= 100)
    coords : torch.Tensor
        Spatial coordinates with shape (*im_size, d).
        Scaled [m]
    B0 : float
        Field strength in units of Teslas
    dt : float
        Sampling time along readout in units of seconds
    g : Optional[torch.Tensor]
        
        Scaled [T/m] (going [G/cm] --> [T/m]: grad /= 100)
    alpha : float
        Alpha parameter for coco model
    times : Optional[torch.Tensor]
    """
    im_size = coords.shape[:-1]
    trj_size = grad.shape[:-1]
    if grad.shape[-1] == 2:
        grad = torch.concatenate([grad, grad[..., 0:1] * 0], dim=-1)
    if coords.shape[-1] == 2:
        coords = torch.concatenate([coords, coords[..., 0:1] * 0], dim=-1)
    gx = grad[..., 0]
    gy = grad[..., 1]
    gz = grad[..., 2]
    x = coords[..., 0]
    y = coords[..., 1]
    z = coords[..., 2]

    if g is None:
        g = torch.zeros_like(gx)
    elif isinstance(g, float):
        gs = g
        g = torch.ones_like(gx) * gs

    # Spatials
    Ncoco = 31
    coco_spatials = torch.zeros((Ncoco, *im_size), dtype=grad.dtype, device=grad.device)
    coco_spatials[0]  = x ** 2
    coco_spatials[1]  = y ** 2
    coco_spatials[2]  = z ** 2
    coco_spatials[3]  = x * y
    coco_spatials[4]  = y * z
    coco_spatials[5]  = x * z
    coco_spatials[6]  = x ** 3
    coco_spatials[7]  = y ** 3 
    coco_spatials[8]  = z ** 3
    coco_spatials[9]  = x * x * y
    coco_spatials[10] = x * x * z
    coco_spatials[11] = x * y * y
    coco_spatials[12] = y * y * z
    coco_spatials[13] = x * z * z
    coco_spatials[14] = y * z * z
    coco_spatials[15] = x * y * z
    coco_spatials[16] = x ** 4
    coco_spatials[17] = y ** 4
    coco_spatials[18] = z ** 4
    coco_spatials[19] = x * x * x * y
    coco_spatials[20] = x * x * x * z
    coco_spatials[21] = x * y * y * y
    coco_spatials[22] = y * y * y * z
    coco_spatials[23] = x * z * z * z
    coco_spatials[24] = y * z * z * z
    coco_spatials[25] = x * x * y * y
    coco_spatials[26] = x * x * z * z
    coco_spatials[27] = y * y * z * z
    coco_spatials[28] = x * x * y * z
    coco_spatials[29] = x * y * y * z
    coco_spatials[30] = x * y * z * z

    # Temporals
    a = alpha 
    a1 = alpha - 1
    coco_temporals = torch.zeros((Ncoco, *trj_size), dtype=grad.dtype, device=grad.device)
    coco_temporals[0]  = (1 / (2 * B0)) * ((a  ** 2) * (gz ** 2) + g ** 2)
    coco_temporals[1]  = (1 / (2 * B0)) * ((a1 ** 2) * (gz ** 2) + g ** 2)
    coco_temporals[2]  = (1 / (2 * B0)) * ((gx ** 2) + (gy ** 2))
    coco_temporals[3]  = (1 / B0) * (-g * gz)
    coco_temporals[4]  = (1 / B0) * (g * gx + a1 * gy * gz)
    coco_temporals[5]  = (1 / B0) * (g * gy - a * gx * gz)
    coco_temporals[6]  = -1 * (1 / (2 * B0 ** 2)) * (gx * ((a ** 2) * (gz ** 2) + (g ** 2)))
    coco_temporals[7]  = -1 * (1 / (2 * B0 ** 2)) * (gy * ((a1 ** 2) * (gz ** 2) + (g ** 2)))
    coco_temporals[8]  = -1 * (1 / (2 * B0 ** 2)) * (gz * ((gx ** 2) + (gy ** 2)))
    coco_temporals[9]  = -1 * (1 / (2 * B0 ** 2)) * (gy * ((a ** 2) * (gz ** 2) + (g ** 2)) - 2 * g * gx * gz)
    coco_temporals[10] = -1 * (1 / (2 * B0 ** 2)) * (gz * ((a ** 2) * (gz ** 2) + (g ** 2)) + 2 * gx * (g * gy - a * gx * gz))
    coco_temporals[11] = -1 * (1 / (2 * B0 ** 2)) * (gx * (a1 ** 2) * (gz ** 2) + (g ** 2) * gx - 2 * g * gy * gz)
    coco_temporals[12] = -1 * (1 / (2 * B0 ** 2)) * ((a1 ** 2) * (gz ** 3) + (g ** 2) * gz + 2 * gy * (g * gx + a1 * gy * gz))
    coco_temporals[13] = -1 * (1 / (2 * B0 ** 2)) * (gx * ((gx ** 2) + (gy ** 2)) + 2 * gz * (g * gy - a * gx * gz))
    coco_temporals[14] = -1 * (1 / (2 * B0 ** 2)) * (gy * ((gx ** 2) + (gy ** 2)) + 2 * gz * (g * gx + (a1 * gy * gz)))
    coco_temporals[15] = -1 * (1 / (B0 ** 2)) * (g * ((gx ** 2) + (gy ** 2) - (gz ** 2)) - gx * gy * gz)

    # Fourth order from
    #   u^2*q/(2*B0^3) - q^2/(8*B0^3),
    # where u = gx*x + gy*y + gz*z and q = Bx^2 + By^2. Both u^2 and q
    # are represented by coefficients in [x^2, y^2, z^2, xy, yz, xz]
    # order, then multiplied into the 15 quartic bases above.
    u2_coefficients = (
        gx ** 2,
        gy ** 2,
        gz ** 2,
        2 * gx * gy,
        2 * gy * gz,
        2 * gx * gz,
    )
    q_coefficients = (
        (a ** 2) * (gz ** 2) + g ** 2,
        (a1 ** 2) * (gz ** 2) + g ** 2,
        gx ** 2 + gy ** 2,
        -2 * g * gz,
        2 * (g * gx + a1 * gy * gz),
        2 * (g * gy - a * gx * gz),
    )
    u2q_coefficients = _multiply_quadratic_coefficients(u2_coefficients, q_coefficients)
    q2_coefficients = _multiply_quadratic_coefficients(q_coefficients, q_coefficients)
    coco_temporals[16:31] = torch.stack(
        [
            (4 * u2q_coefficient - q2_coefficient) / (8 * B0 ** 3)
            for u2q_coefficient, q2_coefficient in zip(u2q_coefficients, q2_coefficients)
        ],
        dim=0,
    )

    # Integrate coco temporals 
    if times is not None:
        coco_temporals = torch.cumulative_trapezoid(coco_temporals, x=times, dim=1) * GAMMABAR_HZ_TESLA
        coco_temporals = torch.cat([coco_temporals[:, :1] * 0, coco_temporals], dim=1)
    else:
        coco_temporals = torch.cumulative_trapezoid(coco_temporals, dx=dt, dim=1) * GAMMABAR_HZ_TESLA
        coco_temporals = torch.cat([coco_temporals[:, :1] * 0, coco_temporals], dim=1)

    return coco_spatials, coco_temporals
