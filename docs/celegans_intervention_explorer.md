# C. elegans intervention explorer

The local browser app compares the selected model's all-on forecast with a
forecast after removing the outgoing connections of any set of recorded
neurons. Pick a worm and a held-out forecast origin, then use the neuron
switches to disconnect or restore individual ROIs. Multiple switches form
one joint intervention. Search by recording-local ROI ID, recorded label,
or canonical name. The outgoing-links filter shows ROIs with fitted targets.
Saved groups belong to the selected run and worm and are stored in the
browser. The trajectory displays the two learned coordinates and uses
elapsed seconds as the third axis. Drag the 3D plot or focus it and use
the arrow keys to rotate. Select **2D** for a flat view of the learned
coordinates. In either view, selecting a point changes the forecast origin.
Use **+** and **−** to zoom around the selected origin. With the plot
focused, scroll to zoom around the pointer or use the **+** and **−** keys.
**Reset view** restores the original framing and the default 3D rotation.

## Launch

Run from the application repository in the project Python 3.14 environment.

```sh
.venv/bin/python -m scripts.celegans_intervention_explorer --run-id motif-csl-01
```

Open the local address printed by the command. The default port is 8765.
Use the `RUN_ID` printed in notebook 01. With no run argument, the explorer
opens the replayable run whose forecasts were saved most recently. For a run
outside `outputs/celegans-rollout/`, pass its directory with `--run-root`.
A run needs the outputs of notebooks 00 and 01 plus the pinned source files.
The explorer replays the saved fits with the settings captured in that run,
including when the current fitting settings have changed. Replay checks the
implementation, data configuration, and package versions.
Stop it with Ctrl+C. [C. elegans notebook workflow](../notebooks/README.md#c-elegans-motif-rollout)

## What the controls do

- **Estimator and comparison.** Pick the primary estimate and a second method
  for the same worm. Both replays use the current origin and disconnected ROI
  set. The matrices use a shared signed scale and ROI order, and the result
  table compares each method's paired motif probability changes. The displayed
  Brier scores summarize each method's factual forecasts on held-out origins.
  Graph overlap describes shared directed edges.

- **Forecast origin.** Use the last observed neural state and the exact
  pooled or local mechanism selected at that origin by the frozen policy.
  Refit the local parameters on the original trailing history when needed.
- **Connections off.** Zero the selected sources' outgoing cross-neuron
  weights at every fitted lag. Self-history and incoming effects from outside the selected
  group still contribute to its activity. Restore a switch to restore
  that source's fitted outgoing weights.
- **Motif probabilities.** Start both rollouts at the same neural state and
  reuse the same standardized innovations. The original readout maps
  both simulated futures to motif probabilities. Report the modified
  forecast minus the all-on forecast in percentage points. A source
  with zero outgoing support leaves the forecast unchanged.
- **Effectome connectivity matrix.** Show the signed cross-neuron weights
  of the selected pooled or trailing local fit. Rows are sources and
  columns are targets, in recording-local ROI order. Use **Lag** to show
  the weights for a specific delay in frames. Blue indicates a
  negative weight and orange a positive weight. The color scale is
  symmetric around zero and saturates at the 90th percentile of nonzero
  weight magnitudes for each fit. Grey marks switched-off rows, and
  inspecting a cell shows its fitted weight and whether the intervention
  zeroed it. Self-history is fitted separately. Use the menu to zoom into
  the grid and **Reset view** to fit the full matrix again.

This is an intervention on the fitted dynamics for the supplied fictive
motor motifs. The current pilot's held-out scores provide the context for
interpreting these probability shifts. [Pilot results and provenance](celegans_rollout.md#verification-on-the-five-bundled-recordings)

## Intervention dynamics

Select a forecast origin, switch off one or more neuron outputs, and choose
a target motif. Select **Run analysis** in **Intervention dynamics**. Saved
groups apply to this analysis through the same switches.

- **Response over time.** Keep the readout output at each native forecast
  step and average probabilities over the paired draws. The intact and
  disconnected rollouts start with the same observed neural state and
  reuse the saved random seed. The response is the disconnected minus
  intact probability at each step. The new panel uses the saved forecast
  horizon. Its comparison table reports the probability at the last
  displayed step. The original motif table averages the terminal window.
  [Structural interventions](https://doi.org/10.1214/09-SS057)
- **Entry and occupancy.** Assign the most probable motif to each simulated
  frame for these two summaries. Entry is the first future frame in the
  target motif and can follow an intermediate motif. Median entry time
  conditions on trajectories that reach the target. An origin already
  in the target reports occupancy alone. Mean occupancy is the average
  time spent in the target over all paired draws.
- **Group and member comparisons.** Compare all outputs on, the group off,
  each member off individually, and each member's outputs restored with
  the rest of the group off. The restore difference uses the group-off
  condition as its reference. For a two-member group, the interaction is
  the joint probability change minus the two individual changes.
  [Additive interaction](https://doi.org/10.1515/em-2013-0005)
- **Comparable starts.** Replay the same group at every held-out origin
  in that worm with the selected origin's recorded motif. Report the
  median, interquartile range and directional counts for the change at
  the last displayed step. Origins can overlap in time. This is a
  descriptive distribution across starts.

The panel first scores the intact forecast at each lead using multiclass
Brier loss across the worm's held-out origins. The reference is motif
prevalence from the readout training block. By default, the panel stops
at the first lead that fails to improve on prevalence. Enable
**Show exploratory forecasts** and run the analysis again to inspect the
full saved horizon. The lead scores measure factual forecast performance.
Biological interpretation of the model's disconnection effects requires
corresponding perturbation data.

In `motif-rollout-02`, both saved leads scored worse than prevalence in
all five worms. With exploratory forecasts enabled, disconnecting ADLR
and RMER at worm 0, sample 2142, reduced the predicted `slow` probability
by 9.71 points at 0.34 s and 12.75 points at 0.69 s. The median change at
0.69 s across the 52 matching `fwd` starts was close to zero. This comparison
illustrates why the single-origin and matched-origin views are both shown.

The time-resolved rollout also accepts continuous readouts. In a smoke
replay of the existing synthetic driver-switch case, seed 91000, trial 24,
sample 767, it retained both behavioral coordinates at all eight steps.
Averaging the terminal window reproduced the saved fitted and simulator
effects for the driver pair within `1e-10`. The two one-member restorations
reproduced the corresponding single-neuron contrasts.
[Synthetic benchmark](effectome_rollout_support.md)

## Example from the verification run

Choose worm 0 and sample 2142, the seventh forecast origin. Turn off ROI 3
(ADLR) and ROI 23 (RMER). The fitted local mechanism loses three outgoing
links. Its forecast of the slow motif changes from 37.8% to 24.1%,
a decrease of 13.70 percentage points. Restoring both switches recovers the
original forecast. The example illustrates the effect of a specified edit
at one observed origin.
