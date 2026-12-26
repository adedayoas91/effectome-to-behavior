# Empirical analysis notebooks

## C. elegans motif rollout

[Validation](c_elegans/10_validation/README.md) · [Visualization](c_elegans/11_visualization/README.md)

Run these notebooks in order with the project Python 3.14 `.venv` kernel.

1. [00 · Data and timing](c_elegans/00_data_and_timing.ipynb) verifies the
   pinned input files and freezes the chronological partitions and forecast timing.
   The default uses all five worms. Set `WORM_INDICES = (0,)` for a quick pilot.
   Set `CSL_METHODS = ("fast_cgc", "pcmci")`, for example, to fit two of the
   five methods. Both datasets use the [shared CSL configuration](../conf/cross_method/empirical_csl.yaml).
2. [01 · Fit and forecast](c_elegans/01_fit_and_forecast.ipynb) trains the
   shared motif-probability readout and fits conventional c-GC, conventional
   c-GC*, fastC-GC, fastC-GC*, and PCMCI+ independently at lags 1 and 2. Each method
   has its own support, pooled and trailing local fits, and selector decisions.
3. [02 · Score and disconnections](c_elegans/02_score_and_disconnections.ipynb)
   compares held-out multiclass Brier scores against pooled, local, decoded
   persistence, and training-prevalence forecasts. A nonempty
   `DISCONNECT_ROIS` requests paired model-based motif-probability shifts.

From the application repository, install the application and conventional CPU
environments.

```bash
uv sync --python 3.14 --locked --extra notebooks --extra csl
uv sync --project tools/conventional-cgc --python 3.13.5 --locked
```

The default inputs are `NoStim_Data.mat`, `ClassIDs_279.mat`, and
`Order279.mat` in `data/c_elegans/bundle_net_raw/`. Set `DATA_ROOT` in
notebook 00 if the same files are stored elsewhere. The source and checksums
are pinned in [the C. elegans data configuration](../conf/data/c_elegans.yaml).

The workflow uses the source `deltaFOverF` traces before the added BunDLe-Net
filter. Each worm has its own readout and held-out forecast origins. Estimators
within that worm share the readout, partitions, ROI order, and standardized
innovations. Their graph supports and forecast results are saved separately.
The targets are supplied neural-derived fictive motor motifs, and the
forecasts give probabilities for those motifs. Forecast scores describe
held-out annotation prediction. Optional disconnections describe probability
shifts in the fitted model.

The four GC methods construct five past states and export lags 1 and 2.
PCMCI+ uses `tau_min=1` and `tau_max=2` and uses the sixth frame as
the first target in each discovery window, matching the GC methods'
usable target times. On the distributed worm and fish windows, the
conventional CPU methods have saturated conditioning regressions at this
setting. Notebook 01 records them as unavailable and fits the other methods
with the declared windows. [Shared CSL configuration](../conf/cross_method/empirical_csl.yaml)

The [separate five-estimator notebook](c_elegans/00_compare_all_five_estimators.ipynb)
uses 295-second discovery histories and saves its own fits under
`outputs/celegans-rollout/motif-csl-long-01/`. It uses the same held-out
forecast origins and the same five-past, two-lag settings. Each worm has two
overlapping discovery windows. With the existing 25% vote threshold, an edge
selected in either window enters the forecast support. The standard
C. elegans notebook sequence uses 102.4-second histories.

Both empirical fit notebooks default to `WORKERS = 10`. The setting controls
parallel connectivity fitting across windows for the GC estimators and PCMCI+.
Set `WORKERS = 1` for serial fitting. The worker count can change when resuming
the same run with the same code and fit settings.

Set the same `RUN_ID` in all three notebooks. The default output directory
is `outputs/celegans-rollout/motif-csl-01/`, with `preflight.json` and
`summary.json` at the run level. Each `worm-<index>/` directory contains a
`methods.json` coverage report. Each fitted method has its own subdirectory
with `native-support.json`, `forecasts.json`, `scores.csv`, and optional
`disconnections.json`. Read the coverage report before comparing methods.
Use a fresh `RUN_ID` for changes to input settings, selected worms, or
the workflow configuration.

Open the [intervention explorer](../docs/celegans_intervention_explorer.md)
after notebook 01 to compare two fitted methods at a time. Both matrices and
the corresponding motif shifts use the same origin and neuron selection.

The older worm estimator, clustering, and visualization lanes remain in Git
history. Regenerate the C. elegans notebooks with
`python -m notebooks._build_celegans_rollout`.

## V2a-RSN shared-transition notebooks

[Validation](v2a_rsns/10_validation/README.md) · [Visualization](v2a_rsns/11_visualization/README.md)

1. [00 · Data and timing](v2a_rsns/00_data_and_timing.ipynb) verifies the
   source files and records the selected recordings and analysis profile.
2. [01 · Fit and forecast](v2a_rsns/01_fit_and_forecast.ipynb) fits the shared
   training-owned manifold and separate CSL estimators within each fish.
3. [02 · Compare connectivity](v2a_rsns/02_compare_connectivity.ipynb) reads the
   saved graphs and scores, displays matrices at matched held-out origins, and
   exports a report for each recording.

Use the same `RUN_ID` in all three notebooks. The default `v2a-csl-01`
includes `220119_F2_run11` and `220127_F4_run2`. Set `SELECTED_RECORDINGS`
or change the profile in notebook 00. Set `CSL_METHODS` there to select
estimators for this run. The `v2a_csl` profile uses complete 60-second
histories. Choose `PROFILE = "development"` in notebook 00 and a separate
run ID to use the historical eight-estimator comparison. In notebook 02,
set `EVALUATION_EVENT`, `GRAPH_LAG`, and optionally `FOCUS_ROIS` to inspect
outgoing targets. Regenerate the numbered V2a-RSN notebooks with
`python -m notebooks._build_v2a_rollout`.

Run setup is stored in `outputs/v2a-rsns/<RUN_ID>/setup/`. Each recording
stores fit checkpoints and reports in
`outputs/analysis/v2a-rsns/<recording>/<RUN_ID>/cross-method/`. Rerun
notebook 01 with the same `RUN_ID` and `FORCE=False` to reuse completed
recording comparisons.

[Fresh-start run guide](../exec_order.md) · [Retired per-recording notebooks in Git](https://github.com/adedayoas91/effectome-to-behavior/tree/36d1573fbf1be1b4d8fa05d63b96eb4acc3c36f1/notebooks/v2a_rsns)

The V2a configs use raw fluorescence and registered coordinates for identified
ROIs. They reproduce the selection in `ica-denoising` by taking the listed
emitters followed by the listed receivers and keeping each ID's first occurrence.
Tail angle is aligned to the original SCAPE clock before the flagged columns are
removed from both signals. Notebook 00 reports the source, retained, and
dropped frame counts. Recordings 03 and 04 are present locally but deferred.

The numbered workflow uses 60 seconds of history and a 5.164-second cadence.
Original timestamps and frame IDs preserve gaps that windows and transitions
respect. Choose the `development` profile for 120-second histories.

## Standalone tools

Run [state calibration](../synthetic/10_validation/state_calibration.ipynb) for the
simulation-based state diagnostic. The visualization below uses saved
manifold checkpoints.

### Interactive 3D manifold trajectories

The tracked [`11_visualization/manifold_trajectory_3d.ipynb`](c_elegans/11_visualization/manifold_trajectory_3d.ipynb)
and `scripts/plot_manifold_trajectory.py` helper turn a completed three-dimensional
manifold checkpoint into a draggable Matplotlib view, a static PNG, and a rotating
GIF. The notebook provides start-step, segment-count, and active-effectome sliders
plus Previous/Next buttons. It shows the active effectome and the mean effectome
for the selected consecutive window beside the trajectory.

Temporal joins use endpoint-preserving centripetal Catmull--Rom curves rather
than straight chords. The curves pass through every observed manifold point,
with tangent arrows showing direction. They stop across recording gaps,
bad-frame boundaries, and cross-fit fold boundaries. Black rings mark behavior
or state changes.

From the package root, a saved legacy C. elegans checkpoint can still generate motif, graph-state, and HMM-state views:

```bash
uv run python scripts/plot_manifold_trajectory.py \
  --run-root outputs/analysis/bundle-net-c-elegans/bundle-net-worm-0/reference \
  --method cgc \
  --color-by motif graph hmm \
  --show
```

Drag a native plot window to rotate it and scroll to zoom. The files are written beneath
`outputs/analysis-output/manifold-3d/`. Use `--arrow-stride N` only when showing
every arrow is visually too dense; the default is one arrow per step. GIF speed
and smoothness are controlled by `--frames`, `--fps`, and `--dpi`. The smoothing
is visual interpolation only; it does not create additional observations or
establish continuous-time dynamics.
