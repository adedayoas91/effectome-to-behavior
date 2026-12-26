# Empirical analysis notebooks

## C. elegans motif rollout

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

The [separate five-estimator notebook](c_elegans_long_discovery/00_compare_all_five_estimators.ipynb)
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
set `EVALUATION_EVENT` and optionally `FOCUS_ROIS` to inspect outgoing targets.
The former per-recording notebook 09 paths now link to the numbered workflow.
[Fresh-start run guide](../exec_order.md)

The individual V2a inspection notebooks retain fastC-GC, fastC-GC*, partial correlation,
constant and windowed sparse VAR, switching VAR, and smooth and fused TVVAR.
The numbered stage directory supplies execution order and the filename
identifies the estimator. PCMCI+ with ParCorr is part of the five-way
shared profile. The JPCMCI+ adapter is available for explicitly pooled context
analyses. V2a-RSN datasets 03 and 04 are deferred until their paths and schemas
have been confirmed.

### Output layout

Every useful stage artifact is stored beneath the dataset and recording that
produced it:

```text
outputs/analysis/<dataset_id>/<recording_id>/<run_id>/
├── shared/
│   └── stages/{raw_recording,recording,windows,...}/
├── cgc/
│   └── stages/{windows_input,connectivity,connectivity.chunk-*,graph_states,...}/
├── cgc_star/
│   └── stages/{windows_input,connectivity,connectivity.chunk-*,graph_states,...}/
└── correlation_partial/
    └── stages/{windows_input,connectivity,connectivity.chunk-*,graph_states,...}/
```

Each stage directory contains `artifact.pkl` and `status.json`. The status file
records the state, timestamps, configuration and input signature; the artifact
contains the full typed analysis result, including anchors and provenance. Only
load pickle artifacts created by this trusted local project.

### Interactive 3D manifold trajectories

The tracked [`11_visualization/manifold_trajectory_3d.ipynb`](11_visualization/manifold_trajectory_3d.ipynb)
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

The V2a configs use raw fluorescence and registered coordinates for identified
ROIs. They reproduce the selection in `ica-denoising` by taking the listed
emitters followed by the listed receivers and keeping each ID's first occurrence.
Tail angle is aligned to the original SCAPE clock before the flagged columns are
removed from both signals. Notebook 00 reports the source, retained, and
dropped frame counts. Recordings 03 and 04 are present locally but deferred.

The shared windows retain unscaled, identity-preprocessed neural histories.
The primary evaluator and strict sensitivity notebook fit their scales on the
owned training partition and apply the frozen transform to held-out histories.
Per-window standardization is a separate legacy sensitivity profile and is
rejected by these revised entry points.

The numbered workflow uses 60 seconds of history and a 5.164-second
target/stride. The historical evaluation profile uses 120-second histories.
Both resolve durations at the original sampling rate and can yield overlapping
histories. Stored timestamps and source-frame IDs keep the physical gaps
visible. Windows and transitions stop at those gaps. The loader also supports
`mask` and `boundaries` for alternate bad-frame handling.

### Order for the optional per-recording analyses

1. Run the recording's `00_preprocessing/preprocess.ipynb` to prepare its legacy
   shared recording and window checkpoints.
2. Run `08_evaluation/primary_m0_m1.ipynb` for the outer-owned primary comparison.
   The historical descriptive stages below are optional and their stitched
   outputs do not establish prospective validation.
3. Run the wanted method notebooks in `01_effectomes/` in parallel. Each writes
   to its own method namespace.
4. After a method's effectome completes, run its same-named notebooks under
   `02_clustering/`, `03_probabilistic_states/`, `04_communities/`, and
   `05_manifolds/` in parallel.
5. Run `06_linking/<method>.ipynb` after that method's clustering,
   community, and manifold notebooks. The HMM is a descriptive optional comparison and is not a computational
   dependency of linking.
6. Run `07_counterfactuals/<method>.ipynb` directly
   after preprocessing for a strict development sensitivity analysis. It builds
   a separate `outer_owned_features` checkpoint from raw windows, using a trailing
   evaluation block with full raw-history purging. Scaling, PCA and role centroids
   use training histories only. The constant VAR fits training histories once;
   the other audited directed lanes refit from issued causal histories. This
   notebook does not reuse the descriptive community, manifold or linking fits.
   Review the derived training/evaluation counts before expensive work, or supply
   explicit frozen index arrays. Candidate screening, surrogate fitting, matched
   control eligibility, dose settings and the declared complete multiplicity family
   remain tied to that outer scope. No passing candidate produces an unavailable
   result; the top screened-out neuron is never substituted.
   These notebooks report predictor-feature sensitivity, not biological interventions.
   Partial correlation stops at `06` because an undirected baseline cannot support
   directional candidate-driver claims.

The two V2a recording-level `00_preprocessing/preprocess.ipynb` notebooks are independent and may
also run in parallel. Afterward, any ready stage in one recording is independent
of stages writing to another recording because each notebook writes under its own
`outputs/analysis/<dataset_id>/<recording_id>/...` namespace.

### Resume contract

- Keep `FORCE=False` for normal execution and resume. Every generated notebook
  starts by printing its `run_dir`, expected stages, current `completed`,
  `failed`, `running`, and `not started` states, and whether `FORCE` will
  recompute matching checkpoints.
- Completed stages are reused only when their configuration and declared input
  hashes match. Same-shaped changed window data also invalidates connectivity
  chunks through an in-memory content digest.
- Candidate and sensitivity cache identities include the outer partitions,
  fit scope, frozen candidate set, dose/control settings and hypothesis family.
  Changing an ownership argument requires rebuilding the corresponding owned bundle.
- Connectivity is checkpointed in independent chunks, so an interrupted run
  resumes from the first missing or invalid chunk.
- Atomic replacement prevents incomplete artifacts from appearing completed.
- A lock prevents concurrent writers to the same dataset/recording/run/method/stage.
  Different methods, stages, or recordings have independent locks.
- If a run is interrupted, rerun the same notebook from the top. Failed stage
  records are shown in the header and are recomputed automatically as long as no
  stale `.lock` remains from a still-running process. Remove a lock only after
  confirming the original process has stopped.

### Faster-machine run checklist

1. Copy the repository, `data/`, and any wanted `outputs/analysis/` checkpoints.
2. Install the locked environment with the `dev`, `csl`, `community`, and
   `notebooks` extras. All default notebook lanes use installed packages; the
   optional BunDLe reproduction additionally requires the `bundle` extra.
3. Open notebooks in the order above. Leave `FORCE=False` for resume.
4. Watch each notebook's first printed header before running expensive cells; it
   should point to the intended dataset/recording/method namespace.
5. For parallel execution, use different method or recording namespaces. Do not
   run two notebooks that write the same `run_id/method/stage`.

### Method boundaries

- The `c-GC` / `c-GC-star` directories now use installed fastC-GC / fastC-GC*
  with complete FFT circular-shift enumeration. Restart kernels on the Python
  3.14 `.venv` after migration. Legacy analytic and sampled circular-shift tests
  remain explicit sensitivity options. The fast estimator changes the screening
  method; old graph outputs are not interchangeable with new outputs.
- Lag-resolved signed ridge-VAR weights are primary; lag-collapsed matrices are
  downstream graph summaries.
- The probabilistic notebook fits a diagonal-Gaussian HMM. Its dwell diagnostic
  may justify a later HSMM but is not an HSMM fit.
- Prospective manifold cross-fitting currently supports classical PCA only.
- The prospective manifold outcome is the within-fold Euclidean displacement
  from the current anchor to the next valid anchor; its magnitude is invariant
  to fold-chart rotation/reflection. The exact BunDLe reference is descriptive.

### Installed backend environment

The V2a and shared legacy notebooks use Python 3.14 kernel metadata and a
shared setup check for fastcgc, Tigramite, scikit-learn, kmedoids, igraph, and
leidenalg. From the package root, run:

```bash
uv sync --python 3.14 --locked --extra dev --extra csl --extra community --extra notebooks
```

Select the project `.venv` kernel and restart it. Existing outputs were preserved;
they may reflect earlier code and are not evidence that the new backends have
been run on biological data. No upstream repository checkout or path injection
is needed. Internal project path discovery remains for opening notebooks from
their nested dataset directories.

PCMCI+ and JPCMCI+ are available through the installed Tigramite adapters and
`pcmci`/`jpcmci` configuration keys. They are not substituted for the existing
eight notebook lanes; JPCMCI+ remains reserved for explicitly scoped
pooled/context-aware analyses.
Leiden uses igraph/leidenalg, K-means and spectral clustering use scikit-learn,
and the optional distance-based k-medoids path uses the installed kmedoids solver.
Temporal role inference remains a distinct project-specific model.

The current [execution-order guide](../exec_order.md) includes the raw-calibration
notebook and distinguishes the primary experiment from optional summaries.
State notebooks now perform nested purged comparisons rather than force three
states; role notebooks preserve signed lag profiles. Full-series descriptive
outputs and existing stored cell outputs do not establish latent regimes.

State notebooks preserve the full raw-history purge. If a recording cannot
support the nested splits, they checkpoint `status="unavailable"` with the
reason, and linking reports the same limitation. No descriptive fit replaces
that missing evaluation. Both supplied V2a recordings currently have this
limitation at the default 120-second history; preprocessing, primary endpoint
evaluation, PCA, neuron roles, and owned feature sensitivity remain separate.
