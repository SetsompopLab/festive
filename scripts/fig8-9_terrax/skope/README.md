## Skope Processing

### Scripts

`skope_step1_est_eddy.m` - This file takes in the output of a simulation of the sequence from Siemens' POET tool, which is a set of DSV files, and generates the estimated vendor-corrected B0 eddy current term that will need to be removed from the raw skope measurements.

`skope_step2_save_ksphas_scale.py` - This file saves all of the .kspha from each of the scales collected in the rescale experiment into one numpy array.

`skope_step3_rescale_predict.py` - This script runs the rescale prediction model to get the final skope coefficients used in recon.

### Disclaimer

Step1 and Step2 are not currently re-runnable as they require an external library for extracting skope coefficients supplied by Skope (requires liscence).

However Step 3 demonstrates how to actually run our rescale prediction using collected and processed skope ksphas at the different gradient scales as described.

For skope stitching, our implementation merely uses code from the source paper.