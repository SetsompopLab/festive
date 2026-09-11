import numpy as np
import matlab.engine
import torch
from scipy.signal import savgol_filter
from pathlib import Path

from skope_helpers import fit_skope_multiprobe_wrapper, SKOPE_ROOT

device_idx = 1
device = torch.device(device_idx)

# Constants
delay_time_us = 300 # us
cut_time_us = 144 + 40 + 40 #[us]
eng = matlab.engine.start_matlab()

skope_folder = SKOPE_ROOT / "raw"
save_path = SKOPE_ROOT / "proc"
out_dir = skope_folder / "proc"
out_dir.mkdir(exist_ok=True, parents=True)

# sequence stuff
grad_dt = 10 # us
Navg = 1
Nt_samp = 2421
Nshot = 16

skope_files = skope_folder.glob("*_ID6_*.kspha")
skope_ids = []
skope_gscales = []
skope_save_names = []

for skope_file in skope_files:
    skope_file_name = skope_file.name
    skope_id = int(skope_file_name.split("_")[0])
    skope_gscale = int(skope_file_name.split("_")[-1].split(".")[0])
    skope_ids.append(skope_id)
    skope_gscales.append(skope_gscale)
    skope_save_names.append(skope_file_name)

# sort by gscales
skope_gscales, skope_ids, skope_save_names = zip(*sorted(zip(skope_gscales, skope_ids, skope_save_names)))

kspha_scales = []
kcoco_scales = []

Ntr = 16
Nt = Nt_samp * grad_dt
for i in range(len(skope_ids)):
    skope_id = skope_ids[i]
    skope_gscale = skope_gscales[i]
    skope_save_name = skope_save_names[i]
    print(skope_id, skope_gscale, skope_save_name)
    
    kspha, kcoco = fit_skope_multiprobe_wrapper(str(skope_folder),
                                                skope_id,
                                                Ntr=Ntr,
                                                Navg_per_tr_sequential=1,
                                                verbose=True,
                                                fitOrder=3,
                                                cropIdx=Nt + delay_time_us,
                                                calibIds=None,
                                                eng=eng)

    kspha = np.transpose(kspha[:, :, 0], (0, 2, 1)) # (T, shots, S)
    kcoco = np.transpose(kcoco[:, :, 0], (0, 2, 1)) # (T, shots, 4)

    # polynomial filter
    kcoco = savgol_filter(kcoco.copy(), 51, 7, axis=0)
    kspha = savgol_filter(kspha.copy(), 51, 7, axis=0)

    # set relative to DC at the start 
    kspha = kspha - np.mean(kspha[0:max(cut_time_us//2, 1)], axis=0)[None,]
    kcoco = kcoco - np.mean(kcoco[0:max(cut_time_us//2, 1)], axis=0)[None,]

    # trim
    kspha = kspha[cut_time_us:] # (T, shots, S)
    kcoco = kcoco[cut_time_us:] # (T, shots, 4)

    kspha_scales.append(kspha)
    kcoco_scales.append(kcoco)


# stack on last axis
kspha_scales = np.stack(kspha_scales, axis=-1)
kcoco_scales = np.stack(kcoco_scales, axis=-1)

print(f"saving to kspha: {kspha_scales.shape}, kcoco: {kcoco_scales.shape}")

# save
np.save(save_path / f"skope_kspha_scales_id6.npy", kspha_scales)
np.save(save_path / f"skope_kcoco_scales_id6.npy", kcoco_scales)
np.save(save_path / f"skope_id6_scales.npy", np.array(skope_gscales))
