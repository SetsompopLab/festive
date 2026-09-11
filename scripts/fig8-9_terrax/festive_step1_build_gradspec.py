"""
Step 1: This script builds a gradspec sequence file for a 300um 16-shot spiral.
The gradspec file stores the gradient waveforms and metadata to supply to the FESTiVE scan PSD.
We will scan this using both FESTiVE as well as Skope for comparison.
"""

from pathlib import Path
import shutil
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('WebAgg')

from festive.data_processing.waveforms import derive_gradient_waveforms, upsample_waveform
from festive.grad_design import load_gradspec
from festive.grad_design.dcf import compute_dcf_wrapper
from festive.grad_design.srctar import SourceConfig, save_source_target_gradspec
from festive.grad_design.utils import ensure_modulo_us, plot_waveforms

device_idx = torch.device(0) if torch.cuda.is_available() else torch.device("cpu") # for DCF calculation
data_dir = Path(__file__).parent.parent.parent / "data" / "fig8-9"
OUTPUT_DIR = data_dir / "waveforms"   # where extra info on waveforms will be saved
GRADSPEC_DIR = data_dir / "gradspecs" # clean folder where gradspecs will be saved
FOR_SIEMENS_SYSTEMS = True # whether to save gradspecs for Siemens systems
FOR_GE_SYSTEMS = False     # whether to save gradspecs for GE systems

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRADSPEC_DIR.mkdir(parents=True, exist_ok=True)

"""
Necessary inputs to describe the target waveform
"""
ID         = 6
name       = "spiral_300um"
wave_path  = data_dir / "waveforms" / "grad_16shot_300um.npy"
fov        = (22.0, 22.0)   # [cm]
res        = (0.03, 0.03)   # [cm]
im_size    = (734, 734)     # [pixels]
gmax       = 9.5            # [G/cm]
smax       = 61.0           # [G/cm/ms]
dt_grad    = 10e-6          # [s], gradient sampling rate
dt_adc     = 1e-6           # [s], target ADC sampling rate
nt         = 2321           # [number of samples for recon part]
nt_prewin  = np.zeros((16,), dtype=int)      # samples to cut for pre-winder  from gradient per shot at dt_grad rate
nt_postwin = np.ones((16,), dtype=int) * 100 # samples to cut for post-winder from gradient per shot at dt_grad rate

# load custom waveform. Expect shape [Nt, Nshot, ndim], dtype float32, in G/cm at scanner raster rate
base_grad = np.load(wave_path)

custom_output_dir = OUTPUT_DIR / f"{ID:02d}_{name}"
custom_output_dir.mkdir(parents=True, exist_ok=True)
print(f"Saving gradspec for pre-computed target gradient \"{name}\" with shape {base_grad.shape}")

# save plot of target gradient
tb, gb, sb = derive_gradient_waveforms(base_grad, 'grad', dt_grad * 1e3)
fig = plot_waveforms(tb * np.array(fov), gb, sb, dt_grad * 1e3, 1/im_size[0], gmax, smax, webagg=True)
fig.savefig(custom_output_dir / 'waveforms.png')

# Upsample to imaging sampling rates
ADC_upsample_factor = ensure_modulo_us(dt_grad*1e6, dt_adc*1e6)
grad = upsample_waveform(base_grad, ADC_upsample_factor)
trj, grad, slew = derive_gradient_waveforms(grad, 'grad', dt_adc * 1e3)
trj = trj * np.array(fov)[None,None,]

# compute DCF for recon
dcf = compute_dcf_wrapper(
    trj,
    im_size,
    device_idx = device_idx,
    plot = True,
    verbose = True,
)
fig = plt.gcf()
fig.savefig(custom_output_dir / 'dcf.png')

"""
Params for Source Generation
----------------------------
These parameters define how we construct the source gradient waveforms.
- `Nx` and `Ny` are reccomended to be supplied by the user depending on the 
resolution for the target gradient. These must be odd sized.
- `gmax` and `smax` should be specified depending on the scanner's gradient limits
Recommended to choose limits where the scanner can produce artifact-minimal EPI reconstructions.
"""
source_config = SourceConfig(
    Nx = 241,            # [source matrix size in x]
    Ny = 241,            # [source matrix size in y]
    beta_read = 1.04,    # Over-read factor in readout
    gmax = 5.5,          # [G/cm]
    smax = 16,           # [G/cm/ms]
    gmax_y = None,       # [G/cm,    gmax for phase encode gradients]
    smax_y = 8,          # [G/cm/ms, smax for phase encode gradients]
    gmax_blip = 6,       # [G/cm,    gmax for blip gradients]
    smax_blip = 10,      # [G/cm/ms, smax for blip gradients]
    start_echo_trim = 1, # [number of echoes to trim from start]
    end_echo_trim = 1,   # [number of echoes to trim from end]
    npad_ofs = 1,
    save_epsi_outputs = False,
    verbose = True,
)

# Save Gradspec File
gradspec_file = save_source_target_gradspec(
    output_folder = custom_output_dir, 
    ID = ID, 
    tar_grad = base_grad,
    fov = fov,
    res = res,
    dt_grad_us = dt_grad * 1e6,
    dt_adc_us = dt_adc * 1e6,
    im_size = im_size,
    name = name,
    src_config = source_config,
    tar_grad_nt_prewinder = nt_prewin,
    tar_grad_nt_postwinder = nt_postwin,
    tar_grad_nt_recon = nt,
    recon_tar_grad = grad,
    recon_tar_trj = trj,
    recon_tar_dcf = dcf,
    for_siemens_systems = FOR_SIEMENS_SYSTEMS,
    for_ge_systems = FOR_GE_SYSTEMS,
)
gradspec_file_out = Path(GRADSPEC_DIR / Path(gradspec_file).name)
shutil.copy(gradspec_file, gradspec_file_out)
plt.close('all')

# Inspect created gradspec
gs = load_gradspec(gradspec_file)

# Print Gradspec Info
print(gs)

# This will plot the gradspec interactively, to show the source / target gradients and trajectories overlayed in time and k-space.
# Sliders allow you to adjust the shot index, as well as the offsets in k-space that allow narrow source coverage to calibrate the full target.
gs.plot()