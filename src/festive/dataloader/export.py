import numpy as np
import yaml
import torch
import os
from pathlib import Path
from typing import Union
import torch


def save_yaml(header: dict, out_path: Union[str, Path]):
    """
    Save the header to a file.
    """
    with open(out_path, "w") as f:
        yaml.dump(header, f, default_flow_style=False)


def undo_slice_interleave_inplace(ksp: torch.Tensor, Nslc: int, axis: int = 2):
    """
    Uses only one slice worth of temporary memory.

    Parameters
    ----------
    ksp : torch.Tensor
        Tensor to reorder in-place.
    Nslc : int
        Number of slices along `axis`.
    axis : int
        Slice axis. Default is 2, matching ksp[:, :, slc].
    """
    if Nslc <= 1:
        return ksp

    if ksp.shape[axis] != Nslc:
        raise ValueError(f"ksp.shape[{axis}]={ksp.shape[axis]} does not match Nslc={Nslc}")

    slc_split = int((Nslc + 1) // 2)  # ceil for int division

    # src_for_dest[d] = source slice index that should move to destination d
    src_for_dest = torch.empty(Nslc, dtype=torch.int64, device=ksp.device)

    if Nslc % 2 == 1:
        src_for_dest[0::2] = torch.arange(0, slc_split, device=ksp.device)
        src_for_dest[1::2] = torch.arange(slc_split, Nslc, device=ksp.device)
    else:
        src_for_dest[0::2] = torch.arange(slc_split, Nslc, device=ksp.device)
        src_for_dest[1::2] = torch.arange(0, slc_split, device=ksp.device)

    def slc(idx):
        s = [slice(None)] * ksp.ndim
        s[axis] = idx
        return tuple(s)

    visited = torch.zeros(Nslc, dtype=torch.bool, device=ksp.device)
    for start in range(Nslc):
        if visited[start] or src_for_dest[start].item() == start:
            visited[start] = True
            continue
        # Follow permutation cycle: dest -> src_for_dest[dest]
        cycle = []
        j = start
        while not visited[j]:
            visited[j] = True
            cycle.append(j)
            j = src_for_dest[j].item()
        if len(cycle) <= 1:
            continue
        # Store a copy of the first slice in the cycle
        tmp = ksp[slc(cycle[0])].clone()
        for a, b in zip(cycle[:-1], cycle[1:]):
            ksp[slc(a)].copy_(ksp[slc(b)])
        ksp[slc(cycle[-1])].copy_(tmp)

    return ksp
