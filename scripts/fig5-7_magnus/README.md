# MAGNUS phantom: Figures 5–6 and long calibration

Scripts for the FESTiVE part of the MAGNUS experiment. See `./data/fig5-7` for the corresponding data.

This contains the short and long calibration scan variants, skope comparisons, as well as the results from the ablation in figure 6.

## Scripts

- [step1_festive.py](step1_festive.py) estimates the field from measured data or a Skope-based simulation.
- [step2_plot_coeffs_vs_skope.py](step2_plot_coeffs_vs_skope.py) plots the Figure 5 coefficients.
- [step3_recon.py](step3_recon.py) compares the Figure 5 reconstructions using the short calibration.
- [step4_plot_ablation.py](step4_plot_ablation.py) plots the precomputed Figure 6 ablation.

