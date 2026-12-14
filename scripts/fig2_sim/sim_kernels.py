"""
Runs the simulation for Figure 2 of MRM paper.
Note: Requires downloading the simulation data and putting in "data" folder at the root of this project directory.
"""

import numpy as np
import torch
from time import perf_counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib
matplotlib.use('webagg')

from mr_util.utils import gen_grd
from festive.utils import tonp
from festive.est import FestiveTransform, create_festive_kernel
from festive.fit.sh import DiscreteSphericalHarmonicTransform 

device_idx = 0
device = torch.device(device_idx)

data_path = Path(__file__).parent.parent.parent / "data" / "fig2"

Ncoil = 12
mps = torch.load(data_path / "mps.pt", map_location=device, weights_only=True)[:Ncoil]
coeffdat = torch.load(data_path / "coeffs.pt", map_location="cpu", weights_only=True)
kspha = coeffdat["coeffs"][:, 0]
times = coeffdat["times"]
trj = coeffdat["trj"]

Nc = mps.shape[0]
im_size = mps.shape[1:3]
fov = [0.22] * len(im_size)
coords = gen_grd(im_size, fovs=tuple(fov))
mask = (mps.norm(dim=0) > 1e-5).float()

print(f"""
Mps: {mps.shape}
Coords: {coords.shape}
Mask: {mask.shape}
Kspha: {kspha.shape}
Trj: {trj.shape}
Times: {times.shape}
""")
def create_sh_phase(im_size):
    coeffs1 = torch.zeros(16,).float()
    coeffs1[0] = 0.0
    coeffs1[1] = 5
    coeffs1[2] = -2
    coeffs1 = coeffs1 / 0.7684 * 0.5
    coeffs2 = torch.tensor([   
        0.25, #  1    
        0,  #  x    
        0,   #  y    
        0,   #  z    
        100,  #  xy    
        0,   #  zy   
        0,   #  z^2-(x^2+y^2+z^2)
        0,   #  xz   
        100,  #  x^2-y^2
        0,   #  3rd  
        0,   #  3rd  
        0,   #  3rd
        0,   #  3rd  
        0,   #  3rd 
        0,   #  3rd, 
        0,   #  3rd
    ]) / (1.5) * 1.0 * -1
    coeffs3 = torch.tensor([   
        0.25, #  1    
        0,    #  x    
        0,    #  y    
        0,    #  z    
        0,    #  xy    
        0,    #  zy   
        0,    #  z^2-(x^2+y^2+z^2)
        0,    #  xz   
        0,    #  x^2-y^2
        100,  #  3x^2y - y^3
        0,    #  
        0,    #  
        0,    #   
        0,    #  
        0,    #  
        500, #  x^3 - 3xy^2
    ]) * 1.2
    coeffs = torch.stack([coeffs1, coeffs2, coeffs3]).to(mps.device)
    DSHT = DiscreteSphericalHarmonicTransform(coords, ndim=2, default_mask=mask, device=mps.device)
    phase = DSHT.adjoint(coeffs)
    return phase

def plot_clean(x, ax=None, cmap='jet', vmin=-np.pi, vmax=np.pi, slc=None):
    xp = tonp(x).copy()
    xp[tonp(~(mask.bool()))] = torch.nan
    if ax is None:
        ax = plt.gca()
    if slc is not None:
        xp = xp[slc]
    ax.imshow(np.rot90(xp), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    for a in ax.spines.values():
        a.set_visible(False)
    return ax

phs = create_sh_phase(im_size)
print([round(p.abs().max().item(), 2) for p in phs])
phs = torch.exp(1j * 2 * torch.pi * phs).angle()
titles = ["Linear, 0.5 Phase Wrap", "Quadratic, 1 Phase Wrap", "Cubic, 1.5 Phase Wraps"]
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for i in range(3):
    plot_clean(phs[i], ax=ax[i])
    ax[i].set_title(titles[i])

kernels = {
    (1, 1): "1x1",
    (3, 1): "3x1",
    (3, 3): "3x3",
    (5, 5): "5x5",
    (7, 7): "7x7",
}
kernel_results = {}
kernel_errors = {}
pgt = torch.exp(1j * phs)
tsolve = 0
for kernel, kstr in kernels.items():
    fk = create_festive_kernel(kernel, flatten=True).to(mps.device)
    ts = perf_counter()
    FT = FestiveTransform(mps, mps, kernel_coords=fk)
    G = FT.lin_solve(pgt)
    tsolve += perf_counter() - ts
    phat = FT.forward(G)
    kernel_results[kstr] = phat.angle().cpu().numpy()
    kernel_errors[kstr] = (pgt / phat).angle().cpu().numpy()
    
print(f"Solve time: {tsolve:.2f}s")

# Create Plot
phs_titles = ["Linear, 0.5 Phase Wrap", "Quadratic, 1 Phase Wrap", "Cubic, 1.5 Phase Wraps"]
Nkern = len(kernels)
Nphs = len(phs_titles)
fig = plt.figure(figsize=(15, 12), dpi=250)
gs_main = GridSpec(1, 4, width_ratios=[1.8, Nkern, 0.08, 1])
gs_left = GridSpecFromSubplotSpec(Nphs, 1, gs_main[0], hspace=0.05)
gs_middle = GridSpecFromSubplotSpec(Nphs * 2, Nkern, gs_main[1], hspace=0)
gs_right = GridSpecFromSubplotSpec(Nphs * 4, 1, gs_main[3], hspace=0)
for i in range(Nphs):
    ax = plt.subplot(gs_left[i])
    plot_clean(phs[i], ax=ax)
    ax.set_title(phs_titles[i])
for i in range(Nphs):
    print(f"Phase {i}")
    for j, (kernel, kstr) in enumerate(kernels.items()):
        ax = plt.subplot(gs_middle[i * 2, j])
        ax_err = plt.subplot(gs_middle[i * 2 + 1, j])
        plot_clean(kernel_results[kstr][i], ax=ax)
        plot_clean(kernel_errors[kstr][i], ax=ax_err, cmap='RdBu', vmin=-np.pi/4, vmax=np.pi/4)
        kerr = kernel_errors[kstr][i]
        tgt = phs[i].cpu().numpy()
        kerr = kerr * tonp(mask)
        tgt = tgt * tonp(mask)
        print(f"   {kstr}: {(np.linalg.norm(kerr.flatten())/np.linalg.norm(tgt.flatten())):0.3f}")
        if i == 0:
            ax.set_title(kstr)
for i in range(Nphs * 4):
    mp = mps[i].abs()
    ax = plt.subplot(gs_right[i])
    plot_clean(mp, ax=ax, cmap='gray', vmin=0, vmax=mp.max())
    if i == 0:
        ax.set_title("Coils")
plt.tight_layout()
plt.show()
