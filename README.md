# festive-mri
Code release for FESTiVE MRM Paper: Fast Estimation of Spatial-Temporal imperfections that Vary Encoding

## Setup

### Installation

The environment targets Linux x86_64 with an NVIDIA GPU and PyTorch 2.7.1.
You may need to adjust the CUDA version for your platform when using `env.yml`.
Run the setup commands from the repository root so that the editable package
installation (`-e .`) finds this release.

1. Clone the repository
```bash
git clone https://github.com/SetsompopLab/festive.git
cd festive
```

2. Create and activate the mamba environment:
```bash
mamba env create -f env.yml
mamba activate festive
```

## Contents

The FESTiVE package is in [src](src). The scripts used to generate each figure in the paper are in [scripts](scripts). The excpetion is the results for Figure 7; this in vivo data remains un-published and intends to be released at a future date with a follow-up publication.

| Figure | Coverage | Scripts |
| --- | --- | --- |
| 2 | Kernel simulation | [Simulate](scripts/fig2_sim/sim_kernels.py) |
| 4, S3 | UHP spiral and rosette | [Fit](scripts/fig4_uhp/step1_festive.py) · [Plot](scripts/fig4_uhp/step2_plot_coeffs_vs_skope.py) · [Reconstruct](scripts/fig4_uhp/step3_recon.py) |
| 5 | MAGNUS short phantom and simulation | [Fit](scripts/fig5-7_magnus/step1_festive.py) · [Plot](scripts/fig5-7_magnus/step2_plot_coeffs_vs_skope.py) · [Reconstruct](scripts/fig5-7_magnus/step3_recon.py) |
| 6 | Precomputed MAGNUS ablation | [Plot](scripts/fig5-7_magnus/step4_plot_ablation.py) |
| 8–9, S9–10 | Terra.X phantom and in vivo | [Fit](scripts/fig8-9_terrax/festive_step2_recon.py) · [Plot](scripts/fig8-9_terrax/festive_step4_coeffs_vs_skope.py) · [Reconstruct](scripts/fig8-9_terrax/festive_step3_recon_vs_skope.py) |
| S2 | Matrix and HOFFT comparison | [Compare](scripts/fig8-9_terrax/festive_supp_matrix_vs_hofft.py) |
| S5 | Skope rescaling | [Predict](scripts/fig8-9_terrax/skope/skope_step3_rescale_predict.py) |

For UHP, select `--run-name spiral` or `--run-name rosette` in each step.

Note that running the scripts requires downloading our data, which is listed in the section below. After downloading, unzip the tarball to the root of this project directory (so data should live at ./data/fig{#})

### Downloading data

TODO

### Sequence Availability
Due to vendor code sharing agreements, the root pulse sequences are unavailable publically. If you have a research agreements with GE or Siemens and would like to use the compiled FESTIVE sequence for your own system gradient characterization, please reach out to the corresponding author.

Both EPIC and IDEA load the gradient waveforms from a vendor-neutral `GRADSPEC` file at scan time. See [srctar.py](src/festive/grad_design/srctar.py) and the [Terra.X 300 µm example](scripts/fig8-9_terrax/festive_step1_build_gradspec.py).

## License and patents

The FESTiVE code is available under the [MIT License](LICENSE). Research use is welcome.
A U.S. patent application has been filed for the underlying technology. Commercial
products that implement patented methods may require a separate patent license
and fees. Please contact the corresponding author about commercial licensing.
