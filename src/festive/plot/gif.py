import warnings
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from typing import Literal, Optional
import numpy as np
from matplotlib import MatplotlibDeprecationWarning
from tqdm import tqdm
import imageio
from einops import rearrange
from math import ceil, floor

from festive.utils import tonp

warnings.filterwarnings("ignore", category=MatplotlibDeprecationWarning)


def save_gif(recons, fname, fps=5, cmap='gray', zdim: Literal["x", "y"] = "y"):
    # Save GIF of (T, X, Y, [Z]) array across T
    recons = tonp(recons) 

    # if Z exists, stack it with Y
    if recons.ndim == 4:
        if zdim == "y":
            recons = rearrange(recons, 't x y z -> t x (z y)')
        else:
            recons = rearrange(recons, 't x y z -> t (z x) y')

    # flip image dimensions
    recons = recons.transpose(0, 2, 1)
    recons = np.flip(recons, axis=1)

    if cmap == 'gray':
        recons = np.abs(recons)
        recons = recons / np.percentile(recons, 99)
        recons = np.clip(recons, 0, 1) * 255
        recons = recons.astype(np.uint8)
        frames = []
        for t in tqdm(range(recons.shape[0])):
            frame = recons[t]
            frames.append(frame)
    elif cmap == 'jet':
        frames = []
        for t in tqdm(range(recons.shape[0])):
            frame = plt.cm.jet((recons[t] + np.pi) / (2 * np.pi))[:, :, :3]
            frame = (frame * 255).astype(np.uint8)
            frames.append(frame)
    else:
        raise ValueError("Unsupported colormap. Use 'gray' or 'jet'.")
    imageio.mimsave(fname, frames, fps=fps, loop=0)

def save_slice_gif(
    x: np.ndarray, # shape (X, Y, Z)
    fname: str,
    fps: int = 10,
    cmap: str = 'gray',
    cbar: bool = False,
    title: bool = False,
    bounce: bool = False,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    mask: Optional[np.ndarray] = None,
    dpi: int = 100,
):
    """
    Save gif through slices

    Gif though "Z" dimension

    The gif generated should use matplotlib animation rather than imagio, that 
    way the plot can contain a cbar. 

    Add any other relevant args that would make this like plotting with plt.imshow()
    but saved as a gif instead
    """
    x = tonp(x).astype(np.float32)

    if vmin is None:
        vmin = 0.0
    if vmax is None:
        vmax = float(np.percentile(x, 99))

    if mask is not None:
        mask = tonp(mask).astype(bool)
        mask = np.logical_not(mask)
        if mask.ndim == x.ndim:
            x[mask] = np.nan
        else:
            x[mask, :] = np.nan


    Z = x.shape[2]
    H, W = x.shape[0], x.shape[1]

    if bounce:
        Z = np.concatenate([np.arange(Z), np.arange(Z)[::-1]])
        x = x[:, :, Z]
        Z = len(Z)

    fig, ax = plt.subplots(figsize=(7, 8), dpi=dpi)
    if x.ndim == 3:
        args = dict(
            cmap = cmap,
            vmin = vmin,
            vmax = vmax,
        )
    elif x.ndim == 4:
        args = {}
    else:
        raise ValueError(f"Input array must be 3D or 4D, got {x.ndim}D")
    im = ax.imshow(
        np.swapaxes(x[:, :, 0], 0, 1),
        origin='lower',
        interpolation='nearest',
        **args,
    )
    ax.axis('off')
    fig.patch.set_alpha(1.0)
    ax.patch.set_alpha(0.0)

    if cbar:
        fig.colorbar(im, ax=ax, shrink=0.7)

    def update(z):
        im.set_data(np.swapaxes(x[:, :, z], 0, 1))
        if title:
            ax.set_title(f"z={z}")
        return [im]

    anim = FuncAnimation(fig, update, frames=Z, blit=True)
    anim.save(fname, writer=PillowWriter(fps=fps))
    plt.close(fig)



def save_gif_ortho(x, fname, fps=5, cmap='gray'):
    # Save gif of x of shape (T, X, Y, Z) in orthogonal views
    x = tonp(x)
    T, X, Y, Z = x.shape
    x_axial = np.flip(x[..., Z//2].transpose(0, 2, 1), axis=1)
    x_sagittal = np.flip(x[:, X//2, :, :].transpose(0, 2, 1), axis=1)
    x_coronal = np.flip(x[:, :, Y//2, :].transpose(0, 2, 1), axis=1)
    # pad to same size
    M = max(X, Y, Z)
    pxl = ceil((M - X) / 2)
    pxr = floor((M - X) / 2)
    pyt = ceil((M - Y) / 2)
    pyb = floor((M - Y) / 2)
    pzf = ceil((M - Z) / 2)
    pzb = floor((M - Z) / 2)
    x_axial = np.pad(x_axial, ((0,0), (pxl, pxr), (0,0)), mode='constant')
    x_sagittal = np.pad(x_sagittal, ((0,0), (pzf, pzb), (0,0)), mode='constant')
    x_coronal = np.pad(x_coronal, ((0,0), (pzf, pzb), (0,0)), mode='constant')

    if cmap == 'gray':
        x_axial = np.abs(x_axial)
        x_axial = x_axial / np.percentile(x_axial, 99)
        x_axial = np.clip(x_axial, 0, 1) * 255
        x_axial = x_axial.astype(np.uint8)

        x_sagittal = np.abs(x_sagittal)
        x_sagittal = x_sagittal / np.percentile(x_sagittal, 99)
        x_sagittal = np.clip(x_sagittal, 0, 1) * 255
        x_sagittal = x_sagittal.astype(np.uint8)

        x_coronal = np.abs(x_coronal)
        x_coronal = x_coronal / np.percentile(x_coronal, 99)
        x_coronal = np.clip(x_coronal, 0, 1) * 255
        x_coronal = x_coronal.astype(np.uint8)

        frames = []
        for t in tqdm(range(T)):
            frame = np.concatenate([
                x_axial[t],
                x_sagittal[t],
                x_coronal[t]
            ], axis=1)
            frames.append(frame)

    elif cmap == 'jet':
        raise NotImplementedError("Jet colormap not implemented for orthogonal gif.")
    else:
        raise ValueError("Unsupported colormap. Use 'gray' or 'jet'.")
    
    imageio.mimsave(fname, frames, fps=fps, loop=0)


def save_moco_gif(static, moving, fname, fps=5, zdim: Literal["x", "y"] = "y"):
    # same as above just that we overlay static and moving images as red and green channels
    static = tonp(static)
    moving = tonp(moving)
    assert static.shape == moving.shape, "Static and moving images must have the same shape"
    assert static.ndim in [3, 4], "Input images must be 3D or 4D arrays"
    if static.ndim == 4:
        if zdim == "y":
            static = rearrange(static, 't x y z -> t x (z y)')
            moving = rearrange(moving, 't x y z -> t x (z y)')
        else:
            static = rearrange(static, 't x y z -> t (z x) y')
            moving = rearrange(moving, 't x y z -> t (z x) y')
    
    static = static.transpose(0, 2, 1)
    static = np.flip(static, axis=1)
    moving = moving.transpose(0, 2, 1)
    moving = np.flip(moving, axis=1)

    static = np.abs(static)
    static = static / np.percentile(static, 99)
    static = np.clip(static, 0, 1) * 255
    static = static.astype(np.uint8)    
    moving = np.abs(moving)
    moving = moving / np.percentile(moving, 99)
    moving = np.clip(moving, 0, 1) * 255
    moving = moving.astype(np.uint8)

    frames = []
    for t in tqdm(range(static.shape[0])):
        frame = np.zeros((*static[t].shape, 3), dtype=np.uint8)
        frame[..., 0] = moving[t]  # Red channel
        frame[..., 1] = static[t]  # Green channel
        frames.append(frame)
    imageio.mimsave(fname, frames, fps=fps, loop=0)
