"""
Generates the supplemental figure on skope rescale prediction model
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
mpl.use("webagg")
from festive.plot.sh import find_worst_case_phase_sphere
from festive.fit.sh import SH_COEFFICIENT_NAMES
from skope_helpers import SKOPE_ROOT, SKOPE_TRUNC_POINT
from festive.data_processing.waveforms import shift
from mr_util.consts import GAMMABAR_HZ_TESLA
from scipy.io import loadmat
from scipy import sparse
from scipy.sparse.linalg import splu

device_idx = 0
preproc = True
fit_order = 2
fit_bias = True
fit_joint = True
fit_lamda = 100
phase_shift_correct = True
plot_bias = False

# scale %ts to fit model over. NOTE: scale 52 removed because it seemed to be collected with wrong programmed scale
fit_scales = [5, 10, 15, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50]

device = torch.device(device_idx)

def load_skope(
    skope_delay: float = 1.2, # [us], fine-tuned delay default per case
    skope_root = SKOPE_ROOT,
    flip_z: bool = False,
    flip_all_but_z: bool = True,
    COCO_Z_ISOCENTER_X: float = 0.098, # [m], from daniel P
    COCO_Z_ISOCENTER_Y: float = 0.093, # [m], from daniel P
    B0: float = 6.98, # [T]
    dt: float = 1e-6, # [s]
) -> torch.Tensor:

    assert not (flip_z and flip_all_but_z), "Cannot flip z and all but z at the same time"

    skope_data = np.moveaxis(np.load(SKOPE_ROOT / "proc" / "skope_kspha_scales_id6.npy"), -1, 0) # (scale, T, P, coeff)
    skope_gscales = np.load(SKOPE_ROOT / "proc" / "skope_id6_scales.npy") # (scale,)

    skope_data = torch.from_numpy(skope_data).float()
    skope_gscales_div = torch.from_numpy(skope_gscales).float() / 100.0

    Nshot = skope_data.shape[2]
    Nscale = skope_data.shape[0]

    # Remove nominal trj / gradient as needed
    trjd = torch.load(skope_root / "proc" / "trj_nom.pt")
    trj_nom = trjd["trj"]
    grad_nom = trjd["grad"]
    Nt = trj_nom.shape[0]

    # Expand scale dimension
    trj_nom = trj_nom[None,].repeat_interleave(Nscale, dim=0)
    grad_nom = grad_nom[None,].repeat_interleave(Nscale, dim=0)
    trj_nom = trj_nom * skope_gscales_div[:, None, None, None]  # scale trj by scale factor
    grad_nom = grad_nom * skope_gscales_div[:, None, None, None] # scale grad by scale factor

    # skope delay 
    if skope_delay > 0:
        skope_data = shift(skope_data, skope_delay, axis=1)
    elif skope_delay < 0:
        raise ValueError("Skope delay cannot be negative")
    skope_data = skope_data[:, :Nt]

    # remove trj
    skope_data[..., 1:3] = skope_data[..., 1:3] * 1.00  - (trj_nom * 2 * torch.pi / (220 * 1e-3)) # fov in m

    # remove coco correction. Note, for this, we use siemens' model:
    # dB = 1 / 2 (B0) (Gx^2 (z - phi_zx) ^ 2 + Gy^2 (z - phi_zy) ^ 2)
    # so the b0 term is assumed to be: 1 / 2 B0 [ (Gx * phi_xz) ** 2 + (Gy * phi_yz) ** 2 ]
    # the z term is already corrected with pre-emphasis so only have to worry about the b0 term
    grad_coco = grad_nom[:, :Nt] / 100 # T / m
    gx_coco = grad_coco[..., 0]
    gy_coco = grad_coco[..., 1]
    coco_term = (gx_coco**2 * (COCO_Z_ISOCENTER_X**2) + gy_coco**2 * (COCO_Z_ISOCENTER_Y**2)) / (2 * B0)
    coco_term = torch.cumulative_trapezoid(coco_term, dx=dt, dim=1) * GAMMABAR_HZ_TESLA
    coco_term = 2 * torch.pi * torch.cat([coco_term[:, :1] * 0, coco_term], dim=1)
    skope_data[..., 0] = skope_data[..., 0] - coco_term

    # remove ECC correction.
    undo_eddy_pth = skope_root / "proc" / "ID6_eddy_phase.mat"
    eddy_data = loadmat(undo_eddy_pth)
    RXSamples = eddy_data['RXSamples'].squeeze()
    tshift = 50 # [us], grad delay for this reaodut
    ts = RXSamples[2]
    ttot = RXSamples[5]
    tslc_ecc = slice(ts+tshift,ttot+tshift)
    ecc_phase = eddy_data['ecc_phase'].squeeze().reshape(Nshot, -1).T[tslc_ecc]
    pred_0 = torch.from_numpy(ecc_phase[:Nt]) * -1
    pred_0 = pred_0 - pred_0[0:1] # relative
    pred_0 = pred_0[None,].repeat_interleave(Nscale, dim=0)
    pred_0 = pred_0 * skope_gscales_div[:, None, None] # scale ecc by scale factor
    print(f"Removing eddy with max rad phase: {pred_0.max().item():0.3f} rad, min: {pred_0.min().item():0.3f} rad")
    print(f"Skope 0 max: {skope_data[..., 0].max().item():0.3f} rad, min: {skope_data[..., 0].min().item():0.3f} rad")
    skope_data[..., 0] = skope_data[..., 0] - pred_0

    # make temporally relative to start
    skope_data = skope_data - skope_data[:, 0:1]

    # flip skope coordinates to be consistent with my RAS system defined for FESTiVE
    if flip_z:
        flip_inds = [3, 5, 7, 10, 12, 14]
        skope_data[..., flip_inds] = skope_data[..., flip_inds] * -1
    elif flip_all_but_z:
        # flips 0, x, y
        flip_inds = [0, 3, 4, 6, 8, 10, 12, 14] # only flips 0th and 2nd order terms
        skope_data[..., flip_inds] = skope_data[..., flip_inds] * -1

    return skope_data.cpu().numpy(), skope_gscales


if preproc:
    skope_kspha, skope_gscales = load_skope(skope_delay=1.2)
else:
    skope_kspha = np.moveaxis(np.load(SKOPE_ROOT / "proc" / "skope_kspha_scales_id6.npy"), -1, 0)
    skope_gscales = np.load(SKOPE_ROOT / "proc" / "skope_id6_scales.npy")

def index_skope_gscale(gscale):
    gscale_idx = np.where(skope_gscales == gscale)[0][0]
    return skope_kspha[gscale_idx]

print(f"skope_kspha.shape: {skope_kspha.shape}")
print(f"skope_gscales.shape: {skope_gscales.shape}")
print(f"skope_gscales collected: {skope_gscales}")


fit_scale_min = min(fit_scales)
fit_scale_max = max(fit_scales)
Nt = skope_kspha.shape[1]
sh_scales = find_worst_case_phase_sphere((0.2, 0.2, 0.15))

"""
Solve linear problem where we want to predict khat1 and khat2:
    k_gscl(t) = gscl * khat_1(t) + (gscl ** 2) * khat_2(t)
"""
K = len(fit_scales)
Nfit = fit_order + int(fit_bias)
kt_shp = index_skope_gscale(100).shape  # (Nt, P, Ncoeff)
Nt_fit, *chan_shp = kt_shp
Nchan = int(np.prod(chan_shp))


print(f'Solving skope rescale prediction model with {K} scales and order={fit_order} (joint={fit_joint})')
# Design matrix mapping gscale -> [gscl, gscl^2, ..., gscl^fit_order, bias], shared
# across every timepoint/channel since it only depends on the fit scales.
A_np = np.zeros((K, Nfit), dtype=np.float64)
for i, gscl in enumerate(fit_scales):
    gg = float(int(str(gscl))) / 100
    for k in range(fit_order):
        A_np[i, k] = gg ** (k + 1)
    if fit_bias:
        A_np[i, -1] = 1.0

if fit_joint:
    # Solve all Nt timepoints of a channel jointly, penalizing curvature (2nd
    # difference) of each fit-order coefficient's time series. This lets noisy
    # per-timepoint estimates (esp. the higher-order terms) borrow strength from
    # their smooth temporal neighbors instead of being fit fully independently.
    B_all = np.stack(
        [index_skope_gscale(gscl).reshape(Nt_fit, Nchan) for gscl in fit_scales], axis=0
    ).astype(np.float64)  # (K, Nt, Nchan)

    AtA = A_np.T @ A_np  # (Nfit, Nfit)

    D2 = sparse.diags([1., -2., 1.], [0, 1, 2], shape=(Nt_fit - 2, Nt_fit))
    L = (D2.T @ D2).tocsr()  # (Nt, Nt) roughness/curvature penalty operator

    M = sparse.kron(AtA, sparse.identity(Nt_fit), format="csc") \
        + fit_lamda * sparse.kron(sparse.identity(Nfit), L, format="csc")
    lu = splu(M)  # factor once, reuse across all channels below

    kspha_bases_np = np.zeros((Nt_fit, Nchan, Nfit), dtype=np.float64)
    for c in range(Nchan):
        AtB = A_np.T @ B_all[:, :, c]  # (Nfit, Nt)
        x = lu.solve(AtB.reshape(-1))
        kspha_bases_np[:, c, :] = x.reshape(Nfit, Nt_fit).T

    kspha_bases = torch.from_numpy(kspha_bases_np.astype(np.float32)).reshape(*kt_shp, Nfit)
else:
    B = np.prod(kt_shp)  # batch over all dims of measurements, fit each timepoint independently
    A = torch.zeros((B, K, Nfit), dtype=torch.float32)
    b = torch.zeros((B, K), dtype=torch.float32)
    for i, gscl in enumerate(fit_scales):
        b[:, i] = torch.from_numpy(index_skope_gscale(gscl).flatten())
        A[:, i, :] = torch.from_numpy(A_np[i]).float()

    kspha_bases = torch.linalg.lstsq(A.to(device), b.to(device)).solution.cpu()
    kspha_bases = kspha_bases.reshape(*kt_shp, Nfit)

# Predict full scale kspha
kspha_full = kspha_bases.sum(dim=-1)
print(kspha_full.shape)

# Phase Shift correction for 0th order coefficient
kspha_corr_0 = None
if phase_shift_correct:
    print(f"Finding residual kspace phase shift error between predicted and measured kspha at full scale up to truncation point")
    trjd = torch.load(SKOPE_ROOT / "proc" / "trj_nom.pt")
    trj_nom = trjd["trj"] # (Nt, Shot, 2)
    grad_nom = trjd["grad"] # (Nt, Shot, 2)
    trj_nom_x = trj_nom[..., 0].clone()
    trj_nom_y = trj_nom[..., 1].clone() 
    cind = 0
    print(f"cind={cind}")
    kspha_pred_0 = kspha_full[:, :, cind].clone() # (Nt, Shot)
    kspha_act_0 =  torch.from_numpy(index_skope_gscale(100)).float()[:, :, cind].clone() # (Nt, Shot)
    fit_tslc = slice(0, SKOPE_TRUNC_POINT)
    kspha_diff_0 = kspha_act_0[fit_tslc] - kspha_pred_0[fit_tslc]
    arange_feat = torch.arange(kspha_act_0.shape[0], dtype=torch.float32).to(kspha_act_0.device)[:, None].repeat_interleave(kspha_act_0.shape[1], dim=1)
    A_b0_corr = torch.stack([trj_nom_x[fit_tslc], trj_nom_y[fit_tslc], arange_feat[fit_tslc], torch.ones_like(trj_nom_x[fit_tslc])], dim=-1) # (Nt, Shot, 4)
    b_b0_corr = kspha_diff_0[fit_tslc] # (Nt, Shot)
    coeffs_b0_corr = torch.linalg.lstsq(A_b0_corr.reshape(-1, 4), b_b0_corr.reshape(-1)).solution # (3,)
    kspha_corr_0 = coeffs_b0_corr[0] * trj_nom_x + coeffs_b0_corr[1] * trj_nom_y + coeffs_b0_corr[2] * arange_feat + coeffs_b0_corr[3]
    kspha_full = kspha_full.clone()
    kspha_bases = kspha_bases.clone()
    kspha_bases[:, :, cind, -1] += kspha_corr_0
    kspha_full = kspha_bases.sum(dim=-1)


# Save predicted kspha_full
np.save(SKOPE_ROOT / "proc" / "skope_kspha_0p3mm_raw.npy", index_skope_gscale(100))
np.save(SKOPE_ROOT / "proc" / "skope_kspha_0p3mm_pred.npy", kspha_full.cpu().numpy())

# Save a version that uses raw up to truncated point, and predicted after, with a stitch of them in between
kspha_rescale_after_truncated = torch.from_numpy(index_skope_gscale(100).copy())
kspha_rescale_after_truncated[SKOPE_TRUNC_POINT + 1:] = 0
adj = kspha_full[SKOPE_TRUNC_POINT].clone() - kspha_rescale_after_truncated[SKOPE_TRUNC_POINT].clone()
kspha_rescale_after_truncated[SKOPE_TRUNC_POINT:] = kspha_full[SKOPE_TRUNC_POINT:].clone() - adj[None]
np.save(SKOPE_ROOT / "proc" / "skope_kspha_0p3mm_pred_after_truncated.npy", kspha_rescale_after_truncated.cpu().numpy())

# Plot
keys_raw = [10, 20, 30, 40, 50] # show reduced count on the first plot
keys_raw_plt2_only = [5, 10, 15, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50]
keys_pred = [100]
tslc = slice(0, 20001)
pslc = 0
tt = np.arange(Nt)[tslc] * 1e-3
coeff_inds = [0, 1, 3, 7, 12]
# coeff_inds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
tinds = [10500, 19300]
basis_colors = [
    "#edc009",
    "#a400db",
    "#00a4db",
    "#00db0a"
]
basis_names = [
    r"$\alpha_{\rm{lin}}(t)$", 
    r"$\alpha_{\rm{quad}}(t)$", 
    r"$\alpha_{\rm{cubic}}(t)$", 
    r"$\alpha_{\rm{4th}}(t)$",
]
highlight_colors = [
    "#ed1564",
    "#1aab00",
]
palette = [
    "#a4daf5",
    "#79b4d1",
    "#5b97b5",
    "#346a85",
    "#19455c",
    "#063b57",
    "#000000",
]
cmap = LinearSegmentedColormap.from_list("custom_gradient", palette)
num_colors = len(keys_raw)
gradient_colors = [cmap(i / max(num_colors - 1, 1)) for i in range(num_colors)]
gradient_colors = [mpl.colors.to_hex(c) for c in gradient_colors]

num_colors_plt2_only = len(keys_raw_plt2_only)
gradient_colors_plt2_only = [cmap(i / max(num_colors_plt2_only - 1, 1)) for i in range(num_colors_plt2_only)]
gradient_colors_plt2_only = [mpl.colors.to_hex(c) for c in gradient_colors_plt2_only]

Nci = len(coeff_inds)
fig, ax = plt.subplots(Nci, 4, figsize=(22, 4*Nci), sharex=False)
scales_arr = np.array(keys_raw)
for i, coeff_ind in enumerate(coeff_inds):
    idx_ = coeff_ind
    scl_ball = sh_scales[idx_].item()
    slc = (tslc, pslc, idx_)
    vmin, vmax = index_skope_gscale(50)[slc].min() * 4 * scl_ball, index_skope_gscale(50)[slc].max() * 4 * scl_ball
    vminp = np.inf
    vmaxp = -np.inf

    for ki in range(kspha_bases.shape[-1]):
        vmin = min(vmin, kspha_bases[..., ki][slc].min().item() * scl_ball)
        vmax = max(vmax, kspha_bases[..., ki][slc].max().item() * scl_ball)

    for ki, k in enumerate(keys_raw):
        scl = k / 100
        ax[i, 0].plot(tt, index_skope_gscale(k)[slc] * scl_ball, label=r"$\gamma=$" + f"{k/100:0.2f}", color=gradient_colors[ki])
        vminp = min(vminp, index_skope_gscale(k)[slc].min().item() * scl_ball)
        vmaxp = max(vmaxp, index_skope_gscale(k)[slc].max().item() * scl_ball)
    ax[i, 0].set_ylim(vminp * 1.1, vmaxp * 1.1)
    ax[i, 0].grid()
    for ti, tn in enumerate(tinds):
        ax[i, 0].axvline(tt[tn], color=highlight_colors[ti], alpha=0.5, linewidth=2)
        delta = 0.25
        ax[i, 0].fill_between([tt[tn] - delta, tt[tn] + delta], vminp * 1.1, vmaxp * 1.1, color=highlight_colors[ti], alpha=0.2)

        # plot prediction curve
        cx = np.linspace(25, 100, 100) / 100
        pval = kspha_bases[slc][tn].cpu().numpy()
        cy = pval[0] * cx
        if fit_order >= 2:
            cy += pval[1] * cx ** 2
        if fit_order >= 3:
            cy += pval[2] * cx ** 3
        if fit_order >= 4: 
            cy += pval[3] * cx ** 4
        if fit_bias:
            cy += pval[-1]
        ax[i, 1].plot(cx, cy * scl_ball, color=highlight_colors[ti], linewidth=1, linestyle=":", alpha=0.7, label=f"t={int(tt[tn])}ms Trend")

        tarr = [index_skope_gscale(k)[slc][tn] * scl_ball for k in keys_raw_plt2_only]
        keys_raw_frac = np.array(keys_raw_plt2_only) / 100
        ax[i, 1].plot(keys_raw_frac, tarr, label=f"t={int(tt[tn])}ms Meas.", color=highlight_colors[ti], linewidth=3)
        for ki, k in enumerate(keys_raw_plt2_only):
            ax[i, 1].plot(k/100, index_skope_gscale(k)[slc][tn] * scl_ball, color=gradient_colors_plt2_only[ki], marker="o", markersize=10)

        # show pred value too
        ax[i, 1].plot(1, kspha_full[slc][tn] * scl_ball, color=gradient_colors[-1], marker="o", markersize=10, label=f"t={int(tt[tn])}ms Pred.", linestyle=None)

    # ax[i, 1].set_ylim(vminp * 1.1, vmaxp * 1.1)
    ax[i, 1].set_xticks([.3, .4, .5, 1])
    ax[i, 1].set_ylim(vmin, vmax)
    ax[i, 1].grid()

    # prediction model
    for fi in range(fit_order):
        ax[i, 2].plot(tt, (kspha_bases[..., fi][slc] * scl_ball), label=basis_names[fi], color=basis_colors[fi], linewidth=2)
    if fit_bias and plot_bias:
        ax[i, 2].plot(tt, (kspha_bases[..., -1][slc] * scl_ball), label=r"$\alpha_{\rm{bias}}(t)$", color='k', alpha=0.5, linewidth=2)

    # show predicted
    ax[i, 3].plot(tt, index_skope_gscale(100)[slc] * scl_ball, label=f"Raw", color="#b30202", alpha=0.7)
    ax[i, 3].plot(tt, kspha_full[slc] * scl_ball, label=f"Predicted", color=gradient_colors[-1], alpha=0.85)

    # shade area between as light red 
    ax[i, 3].fill_between(tt, kspha_full[slc] * scl_ball, index_skope_gscale(100)[slc] * scl_ball, color="#f7ab14", alpha=0.2, label="Difference")

    # ax[i, 3].plot(tt, (index_skope_gscale(100)[slc] * scl_ball) - (kspha_full[slc] * scl_ball).cpu().numpy(), label=f"diff", color=gradient_colors[-1], alpha=0.85)
    
    for j in range(2,4):
        ax[i, j].set_ylim(vmin, vmax)
        ax[i, j].grid()
    ax[i,0].set_ylabel(rf"${SH_COEFFICIENT_NAMES[idx_]}$ [rad]", fontsize=14)
    

ax[0,0].legend(loc="lower left", fontsize=14)
ax[0,1].legend(loc="lower left", fontsize=14)
ax[0,2].legend(loc="lower left", fontsize=14)
ax[0,3].legend(loc="lower left", fontsize=14)
for j in range(Nci):
    for i in [0, 2, 3]:
        ax[j, i].set_xticks([0, 5, 10, 15, 20])
        ax[j,i].set_xlabel("Time [ms]", fontsize=14)
    ax[j, 1].set_xlabel(r"$\gamma$-scale", fontsize=14)

ax[0,0].set_title(r"DFC Measurements at Reduced $\gamma$-scales", fontsize=16)
ax[0,1].set_title(r"Coeff value vs. $\gamma$-scale for Example Times", fontsize=16)
ax[0,2].set_title(r"Gradient $\gamma$-scale Trends", fontsize=16)
ax[0,3].set_title(r"DFC at Full Scale ($\gamma=1$)", fontsize=16)
plt.tight_layout()
plt.show()