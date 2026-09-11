# festive-mri
Code release for FESTiVE MRM Paper: Fast Estimation of Spatial-Temporal imperfections that Vary Encoding

## Setup

### Installation

The environment targets Linux x86_64 with an NVIDIA GPU and a driver compatible
with CUDA 12.6. `env.yml` installs the CUDA libraries and the CUDA-enabled
PyTorch 2.7.1 wheels. Run the setup commands from the repository root so that
the editable package installation (`-e .`) finds this release. 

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

In this repo, we provide all source code (in `src`) and the scripts used to generate Figures 2, 4, 9, and 10 of the paper (in scripts/paper) relevant for all algorithms for field recovery and image reconstruction.

Note that running the scripts requires downloading our data, which is tarballed at {TODO:PATH}. After downloading, unzip the tarball to the root of this project directory (so data should live at ./data/fig{#})

Scripts listed in `scripts` are organized by system / figure from the paper. For example, `fig4_uhp` shows the pipelines and parameters used in the spiral and rosette UHP experiments.

### Donwloading data

TODO

### Sequence Availability
Due to vendor code sharing agreements, the root pulse sequences are unavailable publically. If you have a research agreements with GE or Siemens and would like to use the compiled FESTIVE sequence for your own system gradient characterization, please reach out to the corresponding author.

The festive gradient characterization sequence is available in both EPIC and IDEA. Both sequences take a vendor-neutral data file called a `GRADSPEC` containing the gradient waveforms, and use this in the pulse sequence implementation at scan time. Details on saving a GRADSPEC file are in `festive.grad_design.src_tar.py`. See `./scripts/paper/fig9-10_terrax/festive_step1_build_gradspec.py` for an example of saving this gradspec for the TerraX 300um characterization example from the MRM paper.
