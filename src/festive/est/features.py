from dataclasses import dataclass
from typing import Sequence

import torch
from einops import rearrange
from loguru import logger
from scipy.signal import decimate
from tqdm import tqdm


@dataclass
class festive_feature:
    name: str = "custom"
    val: torch.Tensor = None


@dataclass
class GradshiftFeatures:
    enable: bool = False
    S: int = 100  # number of shifts
    M: int = 16  # downsampling factor
    rtheta: bool = True  # use radial/cylindrical coordinates instead of cartesian


def get_festive_features(
    feature_names: Sequence[str],
    times: torch.Tensor,
    traj: torch.Tensor,
    grad: torch.Tensor = None,
    slew: torch.Tensor = None,
    skopeCoords: torch.Tensor = None,  # for debugging
    customFeatures: Sequence[festive_feature] = None,
    normalization: tuple = None,
    device: torch.device = None,
    gradshift: GradshiftFeatures = GradshiftFeatures(),
) -> torch.Tensor:
    """
    Get features for the model from input feature list

    Parameters
    ----------
    feature_names : list
        List of feature names to use for the model
    times : torch.Tensor
        The times at which the features were acquired, in shape (*feat_shape)
    traj : torch.Tensor
        The trajectory of the target, in shape (*feat_shape, d)
    grad : torch.Tensor, optional
        The gradient of the trajectory, in same shape (*feat_shape, d) and units G/cm, by default None.
        If not provided but required as a feature, will be computed from trajectory.
        Do not reccomend auto-cauclation of gradient, as it assumes traj is continguous and not wrapped.
    slew : torch.Tensor, optional
        The slew rate of the trajectory, in same shape (*feat_shape, d) and units G/cm/ms, by default None.
        If not provided but required as a feature, will be computed from gradient.
        Do not reccomend auto-cauclation of slew, as it assumes traj is continguous and not wrapped.
    skopeCoords : torch.Tensor, optional
        The coordinates of the target in the image space, for debugging, in shape (*feat_shape, Nskope)
    customFeatures : Sequence[festive_features]
        Any additional features which are to be tested, defined with a name and val pair.
        Note: feature_names must contain the name of each festive_feature in customFeature in order to include that
        feature in the output array.
    normalization : tuple, optional
        If desired to put features in a specific range, provide a tuple of (min, max).

    Returns
    -------
    features : torch.Tensor
        The features for the model, in shape (*feat_shape, Nfeatures)

    """
    if device is None:
        device = times.device

    # FIXME: with gradshift, currently requires that feat_shape = (Nslc, Nt, Npe)
    assert (
        times.ndim == 3
    ), f"expect features to be made with (Nslc, Nt, Npe) but got times shape {times.shape}"

    valid_feature_names = [
        "time",
        "k",
        "kx",
        "ky",
        "kz",
        "g",
        "gx",
        "gy",
        "gz",
        "s",
        "sx",
        "sy",
        "sz",
        "kr",
        "gr",
        "sr",
        "ktheta",
        "gtheta",
        "stheta",
        "skopeCoords",
    ]
    if customFeatures is not None:
        custom_feature_names = [cf.name for cf in customFeatures]
        valid_feature_names.extend(custom_feature_names)

    # feature compatibility checks
    assert all(
        [name in valid_feature_names for name in feature_names]
    ), f"Invalid feature names: {feature_names}. Choose from {valid_feature_names}"
    if any(ki in feature_names for ki in ["kx", "ky", "kz"]):
        assert "k" not in feature_names, "Cannot supply both k and individual k axes."
    if any(si in feature_names for si in ["sx", "sy", "sz"]):
        assert "s" not in feature_names, "Cannot supply both s and individual s axes."
    if any(gi in feature_names for gi in ["gx", "gy", "gz"]):
        assert "g" not in feature_names, "Cannot supply both g and individual g axes."
    if (
        grad is None and any(deriv in feature_names for deriv in ["gx", "gy", "gz", "gr", "gtheta"])
    ) or (
        slew is None and any(deriv in feature_names for deriv in ["gx", "gy", "gz", "gr", "gtheta"])
    ):
        logger.warning(
            "Using derived feature without passing in grad or slew into feature builder may not lead to intended result if features are not contiguous vectors."
        )
    if normalization is not None:
        assert (
            len(normalization) == 2
        ), "Normalization must be a tuple of (min, max) for each feature."

    # add for gradient shift
    if gradshift.enable:
        if gradshift.rtheta:
            gfeats = ["g", "gr", "gtheta"]
        else:
            gfeats = ["g", "gx", "gy", "gz"]
        for gfeat in gfeats:
            if gfeat in feature_names:
                logger.warning(
                    f"Don't supply feature {gfeat} with gradshift enabled and gradshift.rtheta={gradshift.rtheta}."
                )
                feature_names.remove(gfeat)

    # build waveforms if using
    if torch.any(torch.tensor([name != "time" for name in feature_names])):
        assert traj is not None, "Must supply target coordinates if using non-time features"
        assert (
            traj.shape[:-1] == times.shape
        ), f"Target coordinates shape expects (*feat_shape, d) but got: {traj.shape}"

        # compute features in range [-1, 1] if not present
        if grad is None:
            grad = torch.diff(traj, dim=1, append=traj[:, -1:, :])
            grad = grad / torch.max(grad, dim=1).values
        if slew is None:
            slew = torch.diff(grad, dim=1, append=grad[:, -1:, :])
            slew = slew / torch.max(slew, dim=1).values

        traj = traj.float()
        grad = grad.float()
        slew = slew.float()

    features = []

    # preserve ordering of feature names in columns of feature matrix
    for fn in feature_names:

        if "time" == fn:
            features.append(times)
        # adding all waveform components
        elif "k" == fn:
            features.extend([traj[..., i] for i in range(traj.shape[-1])])
        elif "g" == fn:
            features.extend([grad[..., i] for i in range(grad.shape[-1])])
        elif "s" == fn:
            features.extend([slew[..., i] for i in range(slew.shape[-1])])
        # waveform vector magnitudes
        elif "kr" == fn:
            features.append(torch.linalg.norm(traj, dim=-1, keepdim=False))
        elif "gr" == fn:
            features.append(torch.linalg.norm(grad, dim=-1, keepdim=False))
        elif "sr" == fn:
            features.append(torch.linalg.norm(slew, dim=-1, keepdim=False))
        # waveform angles (2D only)
        elif "ktheta" == fn:
            features.append(torch.atan2(traj[..., 1], traj[..., 0]))
        elif "gtheta" == fn:
            features.append(torch.atan2(grad[..., 1], grad[..., 0]))
        elif "stheta" == fn:
            features.append(torch.atan2(slew[..., 1], slew[..., 0]))
        # allow individual axes as well
        elif "kx" == fn:
            features.append(traj[..., 0])
        elif "ky" == fn:
            features.append(traj[..., 1])
        elif "kz" == fn:
            features.append(traj[..., 2])
        elif "gx" == fn:
            features.append(grad[..., 0])
        elif "gy" == fn:
            features.append(grad[..., 1])
        elif "gz" == fn:
            features.append(grad[..., 2])
        elif "sx" == fn:
            features.append(slew[..., 0])
        elif "sy" == fn:
            features.append(slew[..., 1])
        elif "sz" == fn:
            features.append(slew[..., 2])
        # skope coords direct features for debugging
        elif "skopeCoords" == fn:
            features.extend([skopeCoords[..., i] for i in range(skopeCoords.shape[-1])])

        if customFeatures is not None:
            for cfeat in customFeatures:
                if cfeat.name == fn:
                    assert (
                        cfeat.val.shape == times.shape
                    ), f"Custom features must only contain a single feature per entry."
                    features.append(cfeat.val)

    for f in features:
        f = f.to(device)

    features = torch.stack(features, dim=-1).type(times.dtype)

    if normalization is not None:
        fmin = features.reshape(-1, features.shape[-1]).min(dim=0).values
        fmax = features.reshape(-1, features.shape[-1]).max(dim=0).values
        fdiffs = fmax - fmin

        # scale [0, 1]
        if torch.min(fdiffs) >= 0 and torch.max(fdiffs) > 0:
            vn = torch.nonzero(fdiffs > 0, as_tuple=True)[0]
            features[..., vn] = (features[..., vn] - fmin[vn]) / (fmax[vn] - fmin[vn])
        else:
            logger.info(f"Warning: Feature normalization failed, all features are constant.")

    # Adds shifted gradient features
    if gradshift.enable:
        logger.info(
            f"Adding shifted gradient features with S={gradshift.S}, M={gradshift.M}, rtheta={gradshift.rtheta}"
        )
        features_gradshift = (
            get_shifted_gradient_features(
                grad=grad,
                S=gradshift.S,
                M=gradshift.M,
                rtheta=gradshift.rtheta,
                normalize01=(normalization is not None),  # norm [0, 1]
            )
            .to(features.device)
            .to(features.dtype)
        )
        features = torch.cat([features, features_gradshift], dim=-1)

    if normalization is not None:
        # rescale features
        features = features * (normalization[1] - normalization[0]) + normalization[0]

    return features


def get_shifted_gradient_features(
    grad: torch.Tensor, S: int = 200, M: int = 16, rtheta=False, normalize01: bool = False
) -> torch.Tensor:
    """
    Create shifted features

    Parameters
    ----------
    grad : torch.Tensor
        Gradient shift basis tensor of shape (Nslc, Nt, Npe, d)
    S : int
        Number of shifts
    M : int
        Decimation factor
    rtheta : bool
        Whether to use radial/cylindrical or cartesian coordinates
    normalize : bool
        Whether to normalize all features to [0,1] or keep defaults
    Returns
    --------
    torch.Tensor
        Output: features in shape (Nslc, Nt, Npe, d*S)
    """

    Nslc, Nt, Npe, d = grad.shape
    dev = grad.device
    dtype = grad.dtype

    # remove slice dim
    Nslc = grad.shape[0]
    grad = grad[0].cpu().clone()  # (Nt, Npe, d)

    if rtheta:
        gr = grad[..., :2].norm(p=2, dim=-1)
        gr = gr / gr.max()  # [0, 1]

        gtheta = torch.arctan2(grad[..., 1], grad[..., 0])
        gtheta = gtheta / (torch.pi)  # [-1, 1]

        if normalize01:
            gtheta = (gtheta + 1) / 2  # [0, 1]

        if d == 3:
            gz = grad[..., 2:3] / grad[..., 2:3].max()  # [-1, 1]
            if normalize01:
                gz = (gz + 1) / 2

            grad = torch.cat([gr, gtheta, gz], dim=-1)
        else:
            grad = torch.stack([gr, gtheta], dim=-1)
    else:
        # scale grad [-1, 1]
        grad = grad / grad.abs().max()
        if normalize01:
            grad = (grad + 1) / 2

    gshift_matrix = torch.zeros((S * M, *grad.shape), dtype=grad.dtype, device="cpu")

    # zero pad
    grad = torch.cat([grad[: (S * M - 1)] * 0, grad], dim=0)  # (S, Npe, d)

    for i in tqdm(
        range(gshift_matrix.shape[1]), desc="Building shift gradient matrix", leave=False
    ):
        gshift_matrix[:, i] = grad[i : i + S * M]

    # decimate gshift basis set  and flip
    gshift_matrix = decimate(gshift_matrix.cpu().numpy(), M, axis=0, zero_phase=True)
    gshift_matrix = torch.from_numpy(gshift_matrix.copy()).to(dev).to(dtype).flip(dims=(0,)).clone()

    # reshape [Shifts, T, Pe, d] -> [T, pe, Shifts*d] as features
    gshift_matrix = rearrange(gshift_matrix, "S Nt Npe d -> Nt Npe (d S)")  # [Nt, Npe, S*d]

    # add slice dim back
    gshift_matrix = gshift_matrix[None,].repeat(Nslc, 1, 1, 1)

    return gshift_matrix
