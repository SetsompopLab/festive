# FESTiVE training options

The public `FestiveReconPipelineConfig` exposes three independent choices:

```python
cfg = FestiveReconPipelineConfig(
    num_steps=5000,
    loss_weighting="none",          # "none", "high_k", or "time_count"
    kernel_initialization="none",   # "none" or "clustered"
    early_temporal_subsample=True,
)
```

Weighting and initialization remain **opt-in**. They may improve coefficient
metrics without improving reconstructed images; compare matched step budgets,
multiple slices and repeated seeds before changing an experiment's defaults.

- `time_count`: multiply each valid example's existing loss weight by the inverse
  count at its **actual acquired timestamp**, then normalize the positive weights
  to mean one. This is not inverse-RMS weighting. Existing zero weights stay zero.
- `high_k`: multiply by `1 + (|k| / max_valid|k|)**2`, then normalize to mean one.
  Radius uses the offset-adjusted target trajectory, not just its nominal center
  interleave. The maximum:minimum multiplier is 2:1 when k=0 is sampled.
- `clustered`: initialize latent kernels from bounded farthest-point/Lloyd
  feature clustering and local ridge data solves, followed by the
  `FestiveTransform` phasor projection/inverse. It uses valid examples, explicit
  acquired-slice indices and coil maps; no reference coefficients enter the
  initializer. All parameters train immediately; **there is no frozen warmup**.
  Constant kernel geometry and a latent-kernel model are required. This option
  is mutually exclusive with the older explicit `init_kernel_weights` setting.

Direct `FestivePipeline` users set `loss_weighting` and
`early_temporal_subsample` in `FestivePipelineConfig`, and `kernel_initialization`
in `FestiveModelConfig`. Direct `GrappaEstimator` users pass the existing
`train_weights`, and explicit per-example `slice_indices` for multislice clustered
initialization. Initializers choose the nearest observed feature point's slice,
without assuming that the first feature represents z or that slices are sorted.

## Training and inference behavior

- `num_steps` now means **exact optimizer updates**, including a partial final
  epoch. Without it, `epochs` retains its meaning. For compatibility,
  `max_step_per_epoch` still limits **examples per epoch**, despite its name.
- Shuffles/indexing stay on the fit device; loss logging defaults to every 100
  steps, plus first/last. Adam/SGD options, unreduced criteria, regularizers and
  their epoch schedules remain configurable. Times and source vectors are masked
  and batched consistently for regularizers. Nonuniform weights require a
  per-example criterion (`reduction="none"`). The returned loss list retains its
  historical division by the number of sampled examples per epoch; diagnostics
  in `training_info`/`training.json` additionally record unscaled objectives.
- Early temporal selection is enabled by default **only when phase rescaling
  would discard those timepoints anyway**. Temporal-unwrapping paths automatically
  retain full sampling. The original endpoint-inclusive grid, final full-length
  coefficient interpolation and saved full-length raw temporal factors are
  preserved; only the large intermediate phase expansion is reduced.
- Weighted SH least squares now weights both design and observations, with
  masking/subsampling aligned, finite nonnegative weight validation and preserved
  precision. The existing binary image-magnitude masking default is unchanged;
  no continuous-weighting flag or experimental regularizer is introduced.

Focused numerical checks: `python -m unittest discover -s dev -p test_estimation.py -v`.
The production MAGNUS grid and multislice figures are in
`scripts/paper/fig5-7_magnus/combination_study/`; the earlier experimental snapshot
and results remain unchanged under `ablations/`.
