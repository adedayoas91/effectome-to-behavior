# C. elegans motif rollout

The empirical pilot transfers the pooled and local neural mechanisms and
completed-forecast selector from the synthetic rollout. Each NoStim worm gets
a shared behavioral readout and separate fits for conventional c-GC,
conventional c-GC*, fastC-GC, fastC-GC*, and PCMCI+ with ParCorr.
The recordings
have different neuron sets and sampling rates, and their supplied targets
are eight neural-derived fictive motor motifs. The score measures prediction
of those annotations from held-out fluorescence histories. [NoStim source](https://github.com/akshey-kumar/BunDLe-Net/tree/cbefad93fe98b5860c7e219e5af9a7bb0a177143/data/raw) · [Kato et al.](https://pubmed.ncbi.nlm.nih.gov/26478179/) · [Synthetic tuning](effectome_rollout_tuning.md)

## Adjustments for these recordings

- **Use the supplied dF/F series.** Check the three pinned source hashes.
  Load `deltaFOverF` and retain the existing raw-name neuron exclusions and
  recording-local ROI IDs. Fit the neural scale on the mechanism training
  block. The prospective path skips the full-recording reversed filter
  and bleach-corrected trace field used in the historical replication.
  The source file is an upstream fluorescence export. The provenance of
  the supplied annotation may include temporal context beyond its sample.
  [Data configuration](../conf/data/c_elegans.yaml)
- **Split chronologically.** Use the first 35% of each recording to fit the
  readout, the next 30% to discover support and fit the pooled dynamics,
  and the remainder for forecasting. The first held-out origin follows
  one complete trailing history inside the final block. Training
  windows follow the native clock and use no motor-state or switch labels.
  The pooled fit uses the contiguous mechanism training block once,
  even though its discovery windows overlap.
- **Convert timing to native frames.** Use a 25.6-second trailing fit,
  102.4-second discovery histories stepped by 25.6 seconds, a 0.8-second
  horizon, 0.4-second terminal interval, and 1.6-second forecast cadence.
  Resolve each duration independently against the worm's sampling rate.
  For worm 0 this gives 74 history frames, a two-frame horizon, one
  terminal frame, and a five-frame cadence. Preflight saves the frame
  counts and the realized durations for each recording.
  [Pilot settings](../conf/behavior_rollout_pipeline/celegans.yaml)
- **Forecast categorical probabilities.** A pointwise supervised nonlinear
  readout uses a two-dimensional bottleneck and softmax over motifs seen
  in its fitting block. The numerical artifact stores the class order,
  fitted weights and optimizer diagnostics. The readout standardizes its
  inputs using the readout training block. It gives L-BFGS up to 5,000
  iterations at the existing tolerance. The previous 1,000-iteration cap
  interrupted the fits for worms 0, 1, and 2. The full observed neural state
  evolves in the ridge-fitted additive tanh mechanism. Both candidates
  decode each simulated terminal frame before averaging across
  frames and draws. Missing training motifs retain probability zero and
  their appearance in the holdout contributes to the reported error.
  [scikit-learn optimizer settings](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- **Keep the forecast decision causal in time.** The tuned rule uses six
  completed forecasts, zero threshold, three consecutive losses to fall
  back, and one favorable recovery forecast. It compares the squared
  probability error of both forecasts against the frozen readout applied
  to the newly available neural target samples. The supplied test labels
  enter scoring after the forecasts are issued. The real recordings have
  no simulator switch times or paired intervention truth.
  [Forecast selection](effectome_rollout_online.md) · [fastC-GC](https://arxiv.org/abs/2610.37883)

## Compare the connectivity estimates

The C. elegans and V2a-RSN notebooks use the same estimator settings and
native backends. C. elegans uses the directed PCMCI+ edges to select
mechanism terms. V2a-RSN uses the signed MCI statistics for its
shared-transition features. [Shared CSL configuration](../conf/cross_method/empirical_csl.yaml)

Each method estimates separate directed supports at lags 1 and 2 on the same
training windows. The four GC methods construct five past states
(`n_pasts=5`) and retain two lags (`n_lags=2`). PCMCI+ searches lags 1–2 and
uses reference points from the sixth frame onward, aligning the tested
target samples with GC while retaining Tigramite's native lagged conditioning.
[Tigramite data frame and cutoff](https://jakobrunge.github.io/tigramite/index.html)

The current empirical windows saturate the conventional CPU methods' unregularized
conditioning regressions with five past states. Fits that fail the residual check
are recorded as unavailable. Both fast variants use the upstream regularized
residual calculation.

For each native support, fit the same two-lag signed additive mechanism
and apply the same forecast policy. We preserve any agreement or differences
in the learned supports, including empty outgoing rows. The rollout comparison
uses the original ROI order, readout, origins, and standardized innovations.
The policy may choose a pooled fit for one estimator and a local fit for
another at the same origin. The explorer labels both fits alongside their
signed weight matrices and paired motif probability changes.

The five-method run writes individual artifacts under
`outputs/celegans-rollout/<RUN_ID>/worm-<index>/<method>/`. The
`worm-<index>/methods.json` report lists completed methods and the reasons
for any unavailable results. The methods run independently, so a failed
backend remains visible alongside the methods that completed.

## Run and interpret

Run the three [numbered notebooks](../notebooks/README.md#c-elegans-motif-rollout)
in `notebooks/c_elegans/` using the project Python 3.14 environment.
Notebook 00 verifies inputs and saves the run's preflight. Notebook 01
learns one mask per method and worm, then fits and forecasts with both mechanisms.
Notebook 02 compares multiclass Brier scores against the always-pooled,
always-local, decoded persistence and training prevalence baselines.
Decoded persistence repeats the motif distribution from the last observed
neural frame. The score is the sum of squared errors against the terminal
one-hot motif distribution or its mean across terminal samples, averaged
over origins. Origins overlap in time, so per-worm scores are descriptive.

The default run processes all five worms and leaves disconnection evaluation
off. To inspect effects, set `DISCONNECT_ROIS` in notebook 02 to source
ROI IDs listed in preflight. Each declared ROI is disconnected individually.
The comparison removes outgoing cross-neuron terms from the selected fit,
retains self-history and incoming terms, and uses paired innovations.
It measures a change in estimated motif probabilities in the fitted model.
ROI IDs are local to each recording, so an ID shared by two worms may denote
different neurons. Run a single worm for a named ROI comparison.

Use a new `RUN_ID` if the chosen recordings, data path, implementation, or
settings change. To refit a run made with the 1,000-iteration cap, set a
fresh ID such as `motif-rollout-02` in all three notebooks and start at 00.
Set `CSL_METHODS` in notebook 00 to select a subset for a run.
Open the default run in the explorer with `--run-id motif-csl-01`
or the new ID used in notebooks 00–02. Re-running notebook 01 under the same
protocol reuses the completed forecasts per method. The notebook outputs are
JSON and CSV under `outputs/celegans-rollout/<RUN_ID>/`. Git history retains
the retired estimator notebooks.

## Historical verification of the fastC-GC pilot

All three notebooks executed in order in fresh Python 3.14 Jupyter kernels.
The original verification run used the 1,000-iteration cap and saved 1,073
forecasts. An independent replay checked
the forecast timing, probability normalization, selector decisions and
per-origin scores. A recording-local ROI disconnection also replayed with
the same factual states and innovation draws in every worm.
[Verification summary](../outputs/celegans-rollout/verification-01/summary.json)

| Worm | Origins | Pooled Brier | Local Brier | Selected Brier | Decoded persistence | Training prevalence |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 205 | 0.9655 | 1.0883 | 1.0806 | 1.1411 | 0.8048 |
| 1 | 205 | 1.1976 | 1.1761 | 1.1939 | 1.2349 | 0.9855 |
| 2 | 200 | 1.1300 | 1.1836 | 1.2024 | 1.2807 | 0.9536 |
| 3 | 216 | 0.6712 | 0.9125 | 0.8891 | 0.9601 | 0.7140 |
| 4 | 247 | 1.0033 | 1.0026 | 0.9907 | 1.0616 | 0.7392 |

The selected forecasts improved on decoded persistence in all five worms.
Training prevalence beat the selected forecast in every worm. The readout
optimizer reached the configured iteration limit in worms 0, 1 and 2.
Worms 0, 1 and 3 lacked the `nostate` motif in readout training and encountered
it at 5, 4 and 8 evaluated origins, respectively. This pilot establishes
executable fits and reports their held-out errors under the frozen settings.

### Readout convergence rerun

With a 5,000-iteration cap, all five readouts converged and the workflow
scored 1,073 forecast origins. The same held-out comparison gave these
selected forecast Brier scores. Lower is better.

| Worm | Readout iterations with the higher cap | Brier at 1,000 cap | Brier at 5,000 cap |
|---|---:|---:|---:|
| 0 | 1,165 | 1.0806 | 1.0562 |
| 1 | 1,124 | 1.1939 | 1.2085 |
| 2 | 1,844 | 1.2024 | 1.2464 |
| 3 | 881 | 0.8891 | 0.8891 |
| 4 | 786 | 0.9907 | 0.9907 |

Mean selected-forecast Brier across worms rose from 1.0713 to 1.0782.
Training prevalence scored lower than the selected forecast for all five
worms. The iteration increase lets the optimizer finish and addresses the
warning seen in notebook 01.
[Local rerun summary](../outputs/celegans-rollout/motif-rollout-02/summary.json)
