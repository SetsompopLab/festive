import torch
from typing import Literal, Union
from jaxtyping import Float
from tqdm import tqdm

from mr_util.utils import gen_grd

__all__ = ["spatial_polynomial_fit"]


def __spatial_polynomial_fit(
    data: torch.Tensor,
    order: int,
    mask: torch.Tensor = None,
    svd_thresh: float = None,
    return_full: bool = False,
    add_cross_terms: bool = True,
) -> torch.Tensor:
    """
    Spatially fit (image) data to a polynomial of a given order.

    Parameters
    ----------
    data : torch.tensor
        Image data to be fit, either 2D or 3D
    order : int
        Order of polynomial to fit
    mask : torch.tensor, optional
        Mask to apply to data for fit point selection, by default None.
    svd_thresh : float, optional
        Threshold for SVD on polynomial term matrix, by default None
    return_full : bool, optional
        If true and a mask if provided, return the fit defined at every
        image point, otherwise by default only return the fit at the mask points.
    add_cross_terms : bool, optional
        If true, include cross terms in the polynomial fit, by default True

    Returns
    -------
    torch.tensor
        Polynomial fit on the data of same shape as input data
    """

    # remove singleton dimensions
    full_im_shape = data.shape

    data[torch.isnan(data)] = 0
    data[torch.isinf(data)] = 0

    if mask is None:
        mask = torch.ones_like(data, dtype=bool)

    data = data.squeeze()
    mask = mask.squeeze()

    im_shape = data.shape
    d = len(im_shape)

    assert d in [2, 3], "Only 2D and 3D image data supported"
    assert order >= 0, "Order must be non-negative"

    # data
    b = data[mask]

    # build polynomial terms
    def build_poly(order, im_shape, mask=None, add_cross_terms=add_cross_terms):
        grid = gen_grd(im_shape).moveaxis(-1, 0).to(data.device)
        poly_terms = []
        poly_terms.append(torch.ones(im_shape).to(data.device)[mask])
        for i in range(1, order + 1):
            for j in range(d):
                poly_terms.append(grid[j][mask] ** i)
                if add_cross_terms:
                    cross_term_inds = [k for k in range(d) if k != j]
                    for k in cross_term_inds:
                        poly_terms.append(grid[j][mask] ** i * grid[k][mask] ** i)

        poly_terms = torch.stack(poly_terms, dim=-1)  # ... npoly
        return poly_terms

    # fit
    A = build_poly(order, im_shape, mask=mask).to(data.dtype).to(data.device)

    # remove null-space
    U, S, VH = torch.linalg.svd(A, full_matrices=False)

    if svd_thresh is not None:
        svd_sum = torch.cumsum(S, dim=0) / torch.sum(S)
        svd_thresh_idx = max(torch.where(svd_sum >= svd_thresh)[0][0].item(), 1)
        U = U[:, :svd_thresh_idx]
        S = S[:svd_thresh_idx]
        VH = VH[:svd_thresh_idx]

    # fit
    x_tild = torch.linalg.lstsq(U, b).solution

    if return_full:
        A_full = build_poly(order, im_shape, mask=None)
        A_full = A_full.to(data.dtype).to(data.device)  # im_size x npoly
        U_full = A_full @ (VH.T.conj() * (S**-1))
        out = U_full @ x_tild
    else:
        out = torch.zeros_like(data)
        out[mask] = U @ x_tild

    return out.reshape(full_im_shape)


def spatial_polynomial_fit(
    data: Union[Float[torch.Tensor, "... X Y"], Float[torch.Tensor, "... X Y Z"]],
    ndim: Literal[2, 3],
    order: int,
    mask: torch.Tensor = None,
    svd_thresh: float = None,
    return_full: bool = False,
    add_cross_terms: bool = True,
    in_place: bool = True,
    verbose: bool = False,
) -> torch.Tensor:
    """
    Spatially fit (image) data to a polynomial of a given order.

    Parameters
    ----------
    data : torch.tensor
        Image data to be fit, either 2D or 3D
    order : int
        Order of polynomial to fit
    mask : torch.tensor, optional
        Mask to apply to data for fit point selection, by default None.
    svd_thresh : float, optional
        Threshold for SVD on polynomial term matrix, by default None
    return_full : bool, optional
        If true and a mask if provided, return the fit defined at every
        image point, otherwise by default only return the fit at the mask points.
    add_cross_terms : bool, optional
        If true, include cross terms in the polynomial fit, by default True
    in_place : bool, optional
        If true, modify the input data in place, otherwise return a new tensor, by default
    verbose : bool, optional
        If true, show a progress bar, by default False

    Returns
    -------
    torch.tensor
        Polynomial fit on the data of same shape as input data
    """

    assert ndim in [2, 3], "ndim must be either 2 or 3"
    batch_dims = data.shape[:-ndim]
    is_batched = len(batch_dims) > 0
    if is_batched:
        data = data.reshape(-1, *data.shape[-ndim:])
    else:
        data = data.unsqueeze(0)

    if not in_place:
        out = []

    for i in tqdm(
        range(data.shape[0]),
        desc="Spatial Polynomial Fitting",
        disable=not (verbose and is_batched),
    ):
        if in_place:
            data[i] = __spatial_polynomial_fit(
                data[i],
                order,
                mask=mask,
                svd_thresh=svd_thresh,
                return_full=return_full,
                add_cross_terms=add_cross_terms,
            )
        else:
            x = __spatial_polynomial_fit(
                data[i],
                order,
                mask=mask,
                svd_thresh=svd_thresh,
                return_full=return_full,
                add_cross_terms=add_cross_terms,
            )
            out.append(x)

    if in_place:
        if is_batched:
            data = data.reshape(*batch_dims, *data.shape[1:])
        else:
            data = data[0]
        return data
    else:
        if is_batched:
            out = torch.stack(out, dim=0)
            out = out.reshape(*batch_dims, *out.shape[1:])
        else:
            out = out[0]
        return out
