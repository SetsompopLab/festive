## Skope processing

To reproduce the rescaling analysis in Figure S5, run [step 3](skope_step3_rescale_predict.py) using the processed measurements in `data/fig8-9/skope/proc/`.

The first two steps document how those inputs were prepared. They require MATLAB and external tools.

1. [skope_step1_est_eddy.m](skope_step1_est_eddy.m) uses Siemens POET simulation outputs and UndoECC tools to estimate the vendor's zeroth-order eddy-current correction.
2. [skope_step2_save_ksphas_scales.py](skope_step2_save_ksphas_scales.py) uses the MATLAB Engine for Python and licensed Skope software to process measurements across gradient scales.
3. [skope_step3_rescale_predict.py](skope_step3_rescale_predict.py) predicts the full-scale coefficients and joins the prediction to the measured trace for reconstruction.

The stitched measurements were processed using the original authors' toolbox.
