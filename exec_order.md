# Experiment execution order

For a fresh start, run the synthetic support benchmark, the synthetic
cross-estimator replay, the C. elegans motif rollout, and then each V2a-RSN
recording. Use unused run IDs to start from raw inputs without reusing
checkpoints. See the [synthetic development archive](synthetic/archive/README.md)
for the earlier manuscript simulation panels and driver studies.

## 1. Set up the application and encoder runtimes

From the application repository on `dev`:

```bash
uv sync --python 3.14 --locked --extra dev --extra csl --extra community --extra notebooks
uv sync --project tools/behavior-encoder --python 3.12 --locked
uv sync --project tools/conventional-cgc --python 3.13.5 --locked
```

Choose the application Python 3.14 `.venv` kernel for all notebooks. The
encoder environment is used by the synthetic fits. The conventional CPU
environment is used wherever the five CSL estimators are run.
The simulator generates its own inputs. On a new machine, copy the existing
`data/c_elegans/bundle_net_raw/` and `data/v2a-RSNs/` directories into the
application repository before running the empirical notebooks.

## 2. Run the synthetic support comparison

1. [00 · Simulator and sanity](synthetic/00_simulator_and_sanity.ipynb).
2. [01 · Run support benchmark](synthetic/01_run_support_benchmark.ipynb).
3. [02 · Validate and visualize](synthetic/02_validate_and_visualize.ipynb).

Use `PROFILE = "confirmation"` and the same fresh `RUN_ID`, for example
`"support-fresh"`, in notebooks 01 and 02. This runs 20 seeds across three
scenarios. Notebook 02 writes the plots and interactive `interventions.html`
under `outputs/effectome-rollout-support/confirmation/support-fresh/validation/`.
[Support benchmark settings](synthetic/README.md)

## 3. Run the synthetic cross-estimator replay

1. [00 · Preflight](synthetic/csl_robustness/00_preflight.ipynb).
2. [01 · Run cross-estimator comparison](synthetic/csl_robustness/01_run_cross_estimator.ipynb).
3. [02 · Compare effects](synthetic/csl_robustness/02_compare_effects.ipynb).

Use `PROFILE = "retrospective"` and an unused `RUN_ID`, for example
`"csl-fresh"`, in all three. Point `SOURCE_ROOT` at the support run from
step 2. With the example ID, use
`SOURCE_ROOT = Path("outputs/effectome-rollout-support/confirmation/support-fresh")`.
Notebook 01 computes the five-estimator replay and writes to
`outputs/effectome-rollout-csl/retrospective/csl-fresh/`. Notebook 02 verifies
the results and plots effect trajectories. For a one-seed rehearsal, use
`PROFILE = "smoke"` in both synthetic notebook suites and point
`SOURCE_ROOT` at that smoke support run.

The [paired trailing-refit replay](synthetic/README.md#replay-with-a-trailing-window-fit)
for Trial 16 is a separate CLI step for checkouts that contain
`synthetic/csl_rollout_refit.py`. Use the new CSL run for `--archive`, its
support run for `--readouts`, and an unused directory for `--output`.

## 4. Run the C. elegans motif rollout

1. [00 · Data and timing](notebooks/c_elegans/00_data_and_timing.ipynb).
2. [01 · Fit and forecast](notebooks/c_elegans/01_fit_and_forecast.ipynb).
3. [02 · Score and disconnections](notebooks/c_elegans/02_score_and_disconnections.ipynb).

Set the same fresh `RUN_ID`, for example `"motif-csl-01"`, in all
three notebooks. Notebook 00 verifies `NoStim_Data.mat`, `ClassIDs_279.mat`,
and `Order279.mat` and freezes timing for all five worms by default.
Set `DATA_ROOT` in notebook 00 if those files are elsewhere. Notebook 01 fits
a shared readout and independent graphs for conventional c-GC, conventional
c-GC*, fastC-GC, fastC-GC*, and PCMCI+ at lags 1 and 2. To run fewer
estimators, set `CSL_METHODS` in notebook 00 to a tuple such as
`("fast_cgc", "pcmci")`. Both datasets use the
[shared CSL method configuration](conf/cross_method/empirical_csl.yaml).
Notebook 01 defaults to `WORKERS = 10` in both empirical workflows. It runs
independent connectivity fits across windows using up to that many worker
processes and limits numerical-library threads to one per worker.
Notebook 02 scores them and can compute model disconnections for ROIs listed
in `DISCONNECT_ROIS`. Results are in
`outputs/celegans-rollout/motif-csl-01/`.
[Adaptation and provenance notes](docs/celegans_rollout.md)

After notebook 01, the [intervention explorer](docs/celegans_intervention_explorer.md)
can use that run directly.

```bash
.venv/bin/python -m scripts.celegans_intervention_explorer --run-id motif-csl-01
```

For the separate five-estimator run, execute the cells in order in the
[295-second discovery notebook](notebooks/c_elegans_long_discovery/00_compare_all_five_estimators.ipynb).
It writes to `outputs/celegans-rollout/motif-csl-long-01/`. It uses two
overlapping discovery windows per worm and keeps the standard held-out
forecast times. Open its results in the explorer with
`--run-id motif-csl-long-01`.

## 5. Run the V2a-RSN shared-transition workflow

1. [00 · Data and timing](notebooks/v2a_rsns/00_data_and_timing.ipynb) verifies
   the source recordings and saves the run settings and raw recording checkpoints.
2. [01 · Fit and forecast](notebooks/v2a_rsns/01_fit_and_forecast.ipynb) fits
   the selected CSL estimators against the same held-out transition events within
   each recording. It saves the matrices and per-method scores.
3. [02 · Compare connectivity](notebooks/v2a_rsns/02_compare_connectivity.ipynb)
   loads the fitted checkpoints and compares aligned ROI matrices and prediction
   results. Set `EVALUATION_EVENT`, `GRAPH_LAG`, and optionally `FOCUS_ROIS` to inspect
   outgoing targets and omission scores by recording. You can rerun 02
   after changing those settings.

Use the same fresh `RUN_ID` in all three notebooks, for example
`"v2a-csl-01"`. Notebook 00 selects both recordings by default
(`220119_F2_run11` and `220127_F4_run2`). Set `SELECTED_RECORDINGS` in 00
to run a subset. The input loader matches the ICA selection: it keeps
identified emitters followed by receivers, deduplicates ROI IDs in that
order, and drops flagged frames from fluorescence and aligned tail angle.
The default `v2a_csl` profile uses complete 60-second histories within
contiguous stretches of the original recording. Set `CSL_METHODS` in
notebook 00 to select a subset of the five default CSL methods. Choose
`PROFILE = "development"` with a separate run ID for the historical
eight-estimator comparison.

Run setup is stored under `outputs/v2a-rsns/<RUN_ID>/setup/`. Per-recording
fits and comparison figures are under
`outputs/analysis/v2a-rsns/<recording>/<RUN_ID>/cross-method/`.
[V2a inputs and workflow](notebooks/README.md#v2a-rsn-shared-transition-notebooks)

## 6. Optional V2a analyses

| Notebook/stage | Purpose and prerequisites |
|---|---|
| `08_evaluation/primary_m0_m1.ipynb` | Complementary continuous-tail endpoint comparison after the per-recording preprocessing notebook |
| `01_effectomes/<method>.ipynb` | Individual-estimator inspection after preprocessing |
| `02_clustering/<method>.ipynb` | Native graph codes after that method's `01` |
| `03_probabilistic_states/<method>.ipynb` | Optional descriptive HMM after `01` |
| `04_communities/<method>.ipynb` | Optional neuronal roles/structure after `01` |
| `05_manifolds/<method>.ipynb` | Optional method-specific charts after `01`; not the shared reference |
| `06_linking/<method>.ipynb` | Historical stitched analysis after `02`, `04`, `05`; not the canonical comparison |
| `07_counterfactuals/<method>.ipynb` | Separate feature sensitivity after preprocessing; no biological intervention claim |

For these optional lanes, use the relevant per-recording directory and start
with its `00_preprocessing/preprocess.ipynb`.
Partial correlation remains undirected and has no directional `07`. Exact BunDLe
reproduction is optional and needs a supported PyTorch platform. Structural
Leiden and temporal roles answer different questions. Endpoint-directed graph
selection remains a separately declared sensitivity in copied raw manifests.

## 7. Candidate replication and manuscript reporting

Inspect calibration, effect sizes, controls, graph/state uncertainty, time-window
sensitivity and availability before selecting candidate neurons or groups.
Simulation seeds support simulation replication; methods and overlapping windows
do not supply independent biological samples. Independent animals, verified
behavior endpoints and intervention validation remain separate scientific gates.

Different recordings may run independently. Never run two writers against the
same recording/run/stage namespace. CLI and notebook artifact layouts differ.
Historical stored outputs retain their original scope; restart and rerun before
interpreting them under the revised framework.
