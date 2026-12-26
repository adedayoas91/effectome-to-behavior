# Synthetic rollout validation

The three notebooks at this level generate and validate the source support
run with the tuned pooled/local selector frozen. For the five-estimator
replay, use the numbered notebooks in [csl_robustness](#cross-estimator-intervention-benchmark).
[Original benchmark design and frozen criteria](../docs/effectome_rollout_support.md)

## Faster-machine setup

From the application repository, sync the two locked environments:

```sh
uv sync --python 3.14 --locked --extra notebooks
uv sync --project tools/behavior-encoder --python 3.12 --locked
```

Select the project Python 3.14 `.venv` kernel. The encoder runs in its
separate Python 3.12 environment. The simulator generates its own recordings.

## Run order

| Notebook | Result |
|---|---|
| [00 · Simulator and sanity](00_simulator_and_sanity.ipynb) | Planted mask diagrams, driver and nuisance controls, a fastC-GC training-window check, and runtime verification |
| [01 · Run support benchmark](01_run_support_benchmark.ipynb) | Paired forecasts for learned, dense, shuffled and direct-history arms, plus simulator and fitted disconnections for the generative arms |
| [02 · Validate and visualize](02_validate_and_visualize.ipynb) | Replayed seed scores and decisions, PNG/PDF figures, and a standalone interactive intervention view |

Notebook 01 starts the **confirmation** profile on Run All. It uses 20
fresh seeds across three scenarios. Set `WORKERS` in notebook 01 for the
available cores and memory. For a short run, set `PROFILE = "smoke"` in
notebooks 01 and 02. Use the same `RUN_ID` in both. Re-running notebook 01
under a matching protocol reuses completed cases.

Notebook 00 fits a small fastC-GC training example. Notebook 01 computes
the effectomes used by the benchmark. It learns a consensus directed mask
from training histories, then fits a pooled signed mechanism and refits
its weights on the trailing observations at every forecast origin. The
mask stays fixed across those origins. Each case keeps the native training
evidence in `native-training.json` and the pooled fits and their forecast
outputs in `support-case.json`. Notebook 02 reads and audits the saved
comparisons. The three notebooks provide their own graph fits.

## Outputs and visualization

The default confirmation directory is
`outputs/effectome-rollout-support/confirmation/support-01/`.
Notebook 01 streams progress and saves it to `run.log`. Inspect
`support-report.json` for case counts and `seed-metrics.csv` for the paired
metrics. The smoke profile writes to a separate `smoke/` branch.

After all cases complete, notebook 02 verifies the case identities and
artifact hashes, reconstructs the selected forecasts, and recalculates
the forecast and intervention scores. Its `validation/` directory contains:

- `forecast_accuracy.png` and `.pdf` for full and early driver forecasts
  and both controls.
- `paired_support_gains.png` and `.pdf` for seed-paired gains against
  the frozen practical margins.
- `disconnection_calibration.png` and `.pdf` for signed fitted versus
  simulator effects on active driver-switch pairs. The scatter uses mean
  shuffle vectors. The seed scores average errors across shuffle draws.
- `interventions.html`, an offline browser view of each saved neuron or
  group at a matched origin. Select the scenario, seed, fitted arm, trial
  and origin to compare both behavioral coordinates with simulator truth.
- `validation.json` for the verified decisions and figure paths.

The figures and browser view are available for smoke and confirmation.
Smoke uses one process seed and has no inferential decision. A completed
confirmation reports the paired tests even when their margins are unmet.

## Cross-estimator intervention benchmark

The cross-estimator benchmark reuses the saved synthetic trials, readout,
and matched intervention origins. It varies the support of a pooled
mechanism across conventional c-GC and c-GC*, fastC-GC and fastC-GC*, and
lag-one PCMCI+ with partial correlation. It compares native and
density-matched supports, relaxed fastC-GC consensus, dense ridge, and
shuffles that preserve both in-degree and out-degree.
[Conventional and fast methods](https://arxiv.org/abs/2610.37883) · [PCMCI+](https://proceedings.mlr.press/v124/runge20a.html)

The smoke profile uses a completed support smoke run as input. The
retrospective profile uses the completed support confirmation panel. Both
profiles use the conventional CPU environment and the application
environment with Tigramite.

```sh
uv sync --python 3.14 --locked --extra notebooks --extra csl
uv sync --project tools/conventional-cgc --python 3.13.5 --locked
```

Run the new notebooks in order with the application Python 3.14 kernel.
They default to the 20-seed retrospective profile and run ID `csl-01`.

| Notebook | Result |
|---|---|
| [00 · Preflight](csl_robustness/00_preflight.ipynb) | Checks installed backends, source paths, and how many source cases are ready |
| [01 · Run the comparison](csl_robustness/01_run_cross_estimator.ipynb) | Runs or resumes all 60 cases and logs progress |
| [02 · Compare effects](csl_robustness/02_compare_effects.ipynb) | Checks saved case identities, summarizes directed edge overlap and effect agreement, and plots paired intervention curves against the simulator |

Notebook 01 reuses completed source cases under
`outputs/effectome-rollout-support/confirmation/support-01/`. Copy that
directory to the faster machine or set `SOURCE_ROOT` in notebooks 00 and 01
to the completed source directory. If the source needs to be generated,
install the encoder with
`uv sync --project tools/behavior-encoder --python 3.12 --locked` and leave
`BUILD_MISSING_SOURCE = True` in notebook 01. The notebook then creates
the prerequisite cases before starting the cross-estimator comparison.
Set the same `PROFILE` and `RUN_ID` in the three notebooks. Use
`PROFILE = "smoke"` for the one-seed profile and a fresh run ID after
changing estimator settings or repairing an unavailable backend.

The equivalent CLI for a machine with completed source cases is

```sh
.venv/bin/python -m synthetic.behavior_rollout_csl --profile retrospective --run --workers 3
.venv/bin/python -m synthetic.behavior_rollout_csl --profile retrospective --status
```

Supply `--source-root` for a support run saved at a different location.
Each backend's availability is recorded in `report.json`.

The default results directory is
`outputs/effectome-rollout-csl/<profile>/csl-01/`. It contains the frozen
protocol, seed metrics, and one folder per scenario and seed. Each case
keeps native support evidence, fitted and simulator trajectories in
`curves.npz`, and metrics in `case.json`. Effect curves use disconnected
minus intact behavior. The benchmark reports forecast MAE, intervention
error by lead, the number of cuts with zero outgoing edges, agreement in
direction and timing, and how closely one-member restorations match the
simulator. The retrospective profile reports descriptive paired results
on the archived seeds.

The first smoke run completed all five estimators in all three scenarios
with 24 intervention origins each. The native graphs agreed exactly in
both controls. In the driver-switch scenario the only difference was one
link in conventional c-GC*. Relaxed fastC-GC returned the same support
as native fastC-GC in each case. The smoke results describe near-identical
learned graphs. The active-cut errors use the archived oracle-active
definition based on the terminal window.
[Smoke report](../outputs/effectome-rollout-csl/smoke/csl-01/report.json)

### Replay with a trailing-window fit

The refit comparison reuses notebook 01's native and dense supports,
held-out origins, and simulator targets. For each support, it reruns the
pooled fit and fits a second mechanism on the 256 observations ending at
each origin. Both fits use the same frozen readout, ridge penalty, and
rollout innovations. The replay scores the driver pair and each driver
individually, and records intact forecasts for the same origins.

```sh
.venv/bin/python -m synthetic.csl_rollout_refit \
  --archive outputs/effectome-rollout-csl/retrospective/csl-01 \
  --readouts outputs/effectome-rollout-support/confirmation/support-01 \
  --output outputs/effectome-rollout-csl/retrospective/csl-01/trailing-refit-paired \
  --workers 4
```

Choose a new output directory for each replay. To reproduce the archived
pooled forecasts as closely as possible, use the same upstream support
directory that was used on the original machine. The replay report logs
the readout digest and the numerical drift from the archived pooled curves
for every case. The paired comparison always uses one readout for both fits.

The 11 earlier notebooks and their development guide are available in the
[synthetic notebook archive in Git](https://github.com/adedayoas91/effectome-to-behavior/blob/36d1573fbf1be1b4d8fa05d63b96eb4acc3c36f1/synthetic/archive/README.md).
Regenerate the support notebooks with
`.venv/bin/python -m synthetic._build_support_notebooks`. Regenerate the
cross-estimator notebooks with
`.venv/bin/python -m synthetic._build_csl_rollout_notebooks`.

[Validation notebooks and reports](10_validation/README.md) · [Visualization](11_visualization/README.md)
