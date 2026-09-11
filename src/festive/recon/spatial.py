import torch
from typing import Optional
from torch.nn.functional import conv1d

from mr_util.utils import gen_grd, fft, ifft

def derivative(u: torch.Tensor,
               dim: Optional[int] = -1,
               method: Optional[str] = 'fourier',
               pre: Optional[bool] = False) -> torch.Tensor:
    """
    Compute the derivative of spatial tensor along dim.

    Parameters:
    -----------
    u : (torch.Tensor)
        The input tensor with shape (...)
    dim : (Optional[int])
        int specifying the dimensions to differentiate over
    method : (Optional[str])
        'conv' - use convolution to compute the derivative
        'diff' - use torch.diff to compute the derivative
        'fourier' - use the fourier transform to compute the derivative
    pre : (Optional[bool])
        Appends zero before kernel, or after depending on value of pre
    
    Returns:
    --------
    dff : (torch.Tensor)
        The derivative of u with shape (...)
    """

    if method == 'diff':
        if pre:
            prep = u[tuple([slice(None) if i != (dim % u.ndim) else slice(0, 1) for i in range(u.ndim)])]
            dff = torch.diff(u, dim=dim, prepend=prep)
        else:
            app = u[tuple([slice(None) if i != (dim % u.ndim) else slice(-1, None) for i in range(u.ndim)])]
            dff = torch.diff(u, dim=dim, append=app)
    elif method == 'conv':
        kern = torch.tensor([1, -8, 0, 8, -1], device=u.device).type(u.dtype) / 12
        u_rs = u.moveaxis(dim, -1)
        og_shape = u_rs.shape
        u_rs = u_rs.reshape((-1, u_rs.shape[-1]))
        dff = conv1d(u_rs[:, None], kern[None, None], padding='same')[:, 0, :]
        dff = dff.reshape(og_shape)
        dff = dff.moveaxis(-1, dim).reshape(u.shape)
    elif method == 'fourier':
        k = torch.arange(-(u.shape[dim]//2), u.shape[dim]//2, device=u.device) / u.shape[dim]
        tup = tuple([None if i != (dim % u.ndim) else slice(None) for i in range(u.ndim)])
        u_f = fft(u, dim=dim)
        u_f *= k[tup] * 1j * torch.pi
        dff = ifft(u_f, dim=dim)

    return dff

def apply_kern_1d(u: torch.Tensor,
                  kern: torch.Tensor,
                  dim: int) -> torch.Tensor:
    """
    Apply a kernel to a tensor along a single dimension.

    Parameters:
    -----------
    u : (torch.Tensor)
        The input tensor with shape (...)
    kern : (torch.Tensor)
        The kernel to apply with shape (n,)
    dim : (int)
        The dimension to apply the kernel over
    
    Returns:
    --------
    out : (torch.Tensor)
        The result of applying the kernel to u with shape (...)
    """
    u_rs = u.moveaxis(dim, -1)
    og_shape = u_rs.shape
    u_rs = u_rs.reshape((-1, u_rs.shape[-1]))
    out = conv1d(u_rs[:, None], kern[None, None], padding='same')[:, 0, :]
    out = out.reshape(og_shape)
    out = out.moveaxis(-1, dim).reshape(u.shape)
    return out

def laplacian(u: torch.Tensor,
              im_size: tuple,
              method: Optional[str] = 'fourier') -> torch.Tensor:
    """
    Compute the laplacian of spatial tensor.

    Parameters:
    -----------
    u : (torch.Tensor)
        The input tensor with shape (..., *im_size)
    im_size : (tuple)
        The size of the image
    method : (Optional[str])
        'conv' - use convolution to compute the laplacian
        'fourier' - use the fourier transform to compute the laplacian
        'der' - use the derivative to compute the laplacian
    
    Returns:
    --------
    lap : (torch.Tensor)
        The laplacian of u with shape (..., *im_size)
    """

    # Flatten batch dim
    u_flt = u.reshape((-1, *im_size))
    
    lap = u_flt * 0
    if method == 'fourier':
        # Apply laplacian operator in freq domain
        k = gen_grd(im_size, device=u.device) * 2 * torch.pi
        u_f = fft(u_flt, dim=tuple(range(-len(im_size), 0)))
        lap_f = -(torch.linalg.norm(k, dim=-1) ** 2) * u_f
        lap = ifft(lap_f, dim=tuple(range(-len(im_size), 0))).real
    elif 'conv' in method:
        # Compute the laplacian in the spatial domain
        if method == 'conv':
            method += '_h2'
        if 'h2' in method:
            kern = torch.tensor([1, -2, 1], device=u_flt.device).type(u_flt.dtype)
        elif 'h4' in method:
            kern = torch.tensor([1, 16, -30, 16, -1], device=u_flt.device).type(u_flt.dtype) / 12
        elif 'h6' in method:
            kern = torch.tensor([2, -27, 270, -490, 270, -27, 2], device=u_flt.device).type(u_flt.dtype) / 180
        for i in range(-len(im_size), 0):
            lap += apply_kern_1d(u_flt, kern, dim=i)
    elif method == 'der':
        for i in range(-len(im_size), 0):
            lap += derivative(derivative(u_flt, dim=i, pre=True), dim=i, pre=False)
        lap = lap.real
    else:
        raise ValueError(f"Unknown method: {method}")

    # Restore batch dim
    return lap.reshape(u.shape)
