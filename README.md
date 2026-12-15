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

### Downloading data

The accompanying dataset is available from the [Stanford Digital Repository](https://purl.stanford.edu/bj377cx2915).

From the repository root, run:

```bash
bash scripts/download_data.sh
```

The script downloads the 52 GB archive, verifies its SHA-256 checksum, extracts it into `./data/`, and removes the downloaded archive.
Approximately 120 GB of free disk space is required during installation,
and 62 GB afterward. Interrupted downloads can be resumed by rerunning the command.

## Contents

The FESTiVE package is in [src](src). The [scripts](scripts) directory contains the experiments listed below. We plan to release the MAGNUS in vivo diffusion data for Figures 7, S7 and S8 separately with a follow-up publication.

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

For Skope rescaling (S5), start at step 3 with the supplied processed measurements. [Steps 1–2](scripts/fig8-9_terrax/skope/README.md) require external software.

### Sequence Availability
Vendor agreements restrict public distribution of the pulse sequence source code. If you have a research agreement with GE or Siemens, contact the corresponding author about using the compiled FESTiVE sequence on your system.

Both EPIC and IDEA load the gradient waveforms from a vendor-neutral `GRADSPEC` file at scan time. See [srctar.py](src/festive/grad_design/srctar.py) and the [Terra.X 300 µm example](scripts/fig8-9_terrax/festive_step1_build_gradspec.py).

## License and patents

The FESTiVE code is available under the [MIT License](LICENSE). Research use is welcome.
A U.S. patent application has been filed for the underlying technology. Commercial
products that implement patented methods may require a separate patent license
and fees. Please contact the corresponding author about commercial licensing.
