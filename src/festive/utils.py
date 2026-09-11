from typing import Optional, Sequence, Tuple, Union
import gc
import numpy as np
import torch
from loguru import logger
from tqdm import tqdm

def cleanup_device(device):
    gc.collect()
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

def _get_tensor_names(tensor):
    # try to get name of tensor from its reference in the code
    names = []
    for ref in gc.get_referrers(tensor):
        if isinstance(ref, dict):
            for k, v in ref.items():
                if v is tensor and isinstance(k, str):
                    names.append(k)
    names = [n.lower() for n in names]
    names = list(set(names))
    # remove 'value' from names
    names = [n for n in names if n != 'value']
    names = "|".join(names)
    if len(names) == 0:
        names = "<unknown>"
    return names

def print_gpu_tensors(device_idx=0, verbose=False, use_loguru=False, check_cupy=False):
    """
    Print all tensors on a given device, their size, shape, and name.
    For debugging memory issues.

    Parameters
    ----------
    device_idx : int
        Device index to print tensors on
    verbose : bool
        Whether to print verbose output
    """
    device = torch.device(f"cuda:{device_idx}")
    total_mem = 0
    tensors = []
    names = []
    shape_strs = []
    mems = []
    is_cupy = []
    if check_cupy:
        import cupy as cp

    printfunc = print
    if use_loguru:
        printfunc = logger.info

    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj):
                if obj.device == device:
                    tensors.append(obj)
                    names.append(_get_tensor_names(obj))
                    shape_strs.append(f"shape={tuple(obj.shape)}")
                    mems.append(obj.numel() * obj.element_size())
                    is_cupy.append(False)
            elif hasattr(obj, 'data') and torch.is_tensor(obj.data):
                if obj.data.device == device:
                    tensors.append(obj.data)
                    names.append(_get_tensor_names(obj.data))
                    shape_strs.append(f"shape={tuple(obj.data.shape)}")
                    mems.append(obj.data.numel() * obj.data.element_size())
                    is_cupy.append(False)
            # print if its cupy tensor
            elif isinstance(obj, cp.ndarray):
                if obj.device == device:
                    tensors.append(obj)
                    names.append(_get_tensor_names(obj))
                    shape_strs.append(f"shape={tuple(obj.shape)}")
                    mems.append(obj.numel() * obj.element_size())
                    is_cupy.append(True)
        except Exception:
            pass

    # zero pad shape_strs to shape_len
    if len(tensors) == 0:
        printfunc(f"No tensors on {device}!")
        return

    shape_len = max(len(s) for s in shape_strs)
    shape_strs = [s.ljust(shape_len) for s in shape_strs]
    total_mem = sum(mems)

    # zero pad names to name_len
    name_len = max(len(n) for n in names)
    names = [n.ljust(name_len) for n in names]

    # sort by memory size
    memsort_inds = np.argsort(mems)

    printfunc(f"\n=== Tensors on {device} ===")
    if verbose:
        for ir, i in enumerate(memsort_inds):
            pstr = f"[{ir:3d}] {names[i]} | mem={mems[i]/1024**3:2.2f} GB\tdtype={tensors[i].dtype}\t{shape_strs[i]}"
            if is_cupy[i]:
                pstr += " (cupy)"
            printfunc(pstr)
    else:
        printfunc(f"\nTotal tensors: {len(tensors)}")
    printfunc(f"Total memory: {total_mem/1024**3:.2f} GB\n")


def tonp(x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """
    Convert any input to a numpy array.
    """
    if torch.is_tensor(x):
        # resolve conj if needed
        if x.is_complex():
            x = x.detach().cpu().resolve_conj().numpy()
        else:
            x = x.detach().cpu().numpy()
        return x
    elif isinstance(x, (list, tuple)):
        return np.array(x)
    else:
        return x


def totorch(
    x: Union[np.ndarray, torch.Tensor], device, dtype=None, precision="float32"
) -> torch.Tensor:
    """
    Convert to torch on device with specific datatype
    """
    assert precision in ["float16", "float32", "float64"]
    if precision == "float16":
        default_complex = torch.complex32
        default_float = torch.float16
    elif precision == "float32":
        default_complex = torch.complex64
        default_float = torch.float32
    else:
        default_complex = torch.complex128
        default_float = torch.float64

    if dtype is not None:
        print("WARNING in totorch(): dtype is depreciated. Use precision instead.")

    if torch.is_tensor(x):
        x = x.to(device)
    elif isinstance(x, (list, tuple)):
        x = torch.from_numpy(np.array(x)).to(device)
    else:
        x = torch.from_numpy(x).to(device)

    if dtype is not None:
        x = x.to(dtype)
    else:
        if torch.is_complex(x):
            x = x.to(default_complex)
        else:
            x = x.to(default_float)

    return x


def get_totorch(device, dtype=None, precision="float32") -> callable:
    """
    Get callable totorch function for a specific device and datatype
    """

    def totorch_func(x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        return totorch(x, device, dtype=dtype, precision=precision)

    return totorch_func


def batch_iterator(total: int, batch_size: int, return_len: bool = False):
    """
    Get iteratable list of indices for batched iteration

    Parameters
    ----------
    total : int
        Total number of elements to iterate over
    batch_size : int
        Batch size

    Returns
    -------
    batch_list : list[tuple]
        List of tuples of the form (start, end) where start is the
        starting index of the batch and end is the ending index of the batch.
    """
    assert total > 0, f"batch_iterator called with {total} elements"
    delim = list(range(0, total, batch_size)) + [total]
    iterator = zip(delim[:-1], delim[1:])
    if return_len:
        N = len(delim) - 1
        return iterator, N
    return iterator

def tqdm_ceil(num, denom) -> int:
    return -(-num // denom)

def tqdm_batch_iterator(total: int, batch_size: Optional[int] = None, **tqdm_kwargs):
    """Convenience function for wrapping batch_iterator with a progress bar"""
    if batch_size is None:
        tqdm_total = 1
    else:
        tqdm_total = tqdm_ceil(total, batch_size)
    return tqdm(
        batch_iterator(total, batch_size),
        total=tqdm_total,
        **tqdm_kwargs,
    )


def compute_im_size(
    fov: Union[float, Sequence[float]], 
    res: Union[float, Sequence[float]], 
    ndim: int = 2,
    ensure_even: bool = True,
) -> Tuple[int, ...]:
    """
    Compute the image size in pixels given the field of view and resolution.
    Optionally ensures the matrix size is even

    Parameters
    ----------
    fov : Union[float, Sequence[float]]
        Field of view in [UNIT]
    res : Union[float, Sequence[float]]
        Resolution in same unit as fov
    ndim : int
        Number of dimensions (2 or 3)
    ensure_even : bool
        Whether to ensure the matrix size is even

    Returns
    -------
    im_size : Tuple[int, ...]
        Image size in pixels
    """
    assert ndim in [2, 3], "ndim must be 2 or 3"

    # ensure even matrix size
    if isinstance(fov, (int, float)):
        fov = [float(fov)] * ndim
    if isinstance(res, (int, float)):
        res = [float(res)] * ndim
    mult_fact = 2 if ensure_even else 1
    im_size = []
    for i in range(ndim):
        if res[i] > 1e-5:
            im_size.append(int(np.ceil(fov[i] / res[i] / mult_fact) * mult_fact))
        else:
            im_size.append(1)
    return tuple(im_size)


def is_on_grid(kernel: Union[torch.Tensor, np.ndarray, list]) -> bool:
    """
    Given a set of kernel points in shape (N, d), return True if all points are on an integer grid, False otherwise.
    """
    if torch.is_tensor(kernel):
        return torch.all(torch.isclose(kernel, torch.round(kernel)))
    elif isinstance(kernel, np.ndarray):
        return np.all(np.isclose(kernel, np.round(kernel)))
    elif isinstance(kernel, list):
        kernel = np.array(kernel)
        return np.all(np.isclose(kernel, np.round(kernel)))
    else:
        raise ValueError("Kernel must be torch tensor or numpy array")


def grid_kernel(data: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    Convert a set of linear kernel data into a grid dimension in preparation for FFT operations.
    Assumes all batched data has the same kernel shape.

    Parameters
    ----------
    Data: array
        shape (..., N) data to be gridded.
    Kernel: np.ndarray
        shape: (N, d) outlining points of data on grid.

    Returns
    --------
    array: data in shape (..., *kernel_grid_shape) where:
        kernel_grid_shape is a d-tuple of length 2K+1 for K = max(abs(kernel)).
        All points on grid not in kernel are zero-filled.
    """
    dev = data.device
    if not is_on_grid(kernel):
        raise ValueError("Kernel is not on grid. Cannot grid kernel.")

    K = int(kernel.abs().max().item())
    kernel = kernel.cpu().numpy()
    kernel_shape = tuple(2 * K + 1 for _ in range(kernel.shape[-1]))
    data_out = torch.zeros(data.shape[:-1] + kernel_shape, dtype=data.dtype, device=dev)
    for i in range(data.shape[-1]):
        loc = kernel[i] + K
        slcout = (Ellipsis,) + tuple(slice(int(loc[j]), int(loc[j] + 1)) for j in range(len(loc)))
        slcin = (Ellipsis,) + tuple(None for _ in range(len(loc)))
        data_out[slcout] = data[..., i][slcin]

    return data_out


def normalize_scale(
    shifted: torch.Tensor,
    target: torch.Tensor,
    ofs: bool = True,
    mag: bool = False,
    eps=1e-12,
    return_a_b=False,
):
    """
    Assumes the following scaling/shifting offset:

    shifted = a * target + b

    solves for a, b and returns the corrected data

    Parameters:
    -----------
    shifted : array
        data to be corrected
    target : array
        reference data
    ofs : bool
        include b offset in the correction
    mag : bool
        use magnitude of data for correction

    Returns:
    --------
    array
        corrected data
    """

    if isinstance(target, np.ndarray):
        target = torch.from_numpy(target).to(shifted.device).to(shifted.dtype)

    a = 1
    b = 0

    try:
        # scale
        scale_func = torch.abs if mag else lambda x: x
        x = scale_func(shifted).flatten()
        y = scale_func(target).flatten()

        # fit
        if ofs:
            A = torch.stack([x, torch.ones_like(x)], dim=-1)
            coeffs = torch.linalg.lstsq(A, y.unsqueeze(-1), rcond=eps)[0]
            a, b = coeffs[:2].squeeze()
        else:
            A = x.unsqueeze(-1)
            coeffs = torch.linalg.lstsq(A, y.unsqueeze(-1), rcond=eps)[0]
            a = coeffs[0].item()
            b = 0

        out = a * shifted + b

    except Exception as e:
        logger.error(f"Error in normalization: {e}. Returning original data.")
        out = shifted

    if return_a_b:
        return out, a, b
    else:
        return out
