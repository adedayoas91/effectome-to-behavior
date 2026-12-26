"""Generate the within-worm motif rollout and the longer-window comparison."""

from __future__ import annotations

import json
from pathlib import Path

from notebooks._build_notebooks import code_cell, markdown_cell

ROOT = Path(__file__).resolve().parent / "c_elegans"

BOOTSTRAP = """\
import sys
from pathlib import Path

from IPython.display import display

if sys.version_info[:2] != (3, 14):
    raise RuntimeError("Select the project Python 3.14 .venv kernel.")

working_directory = Path.cwd().resolve()
try:
    REPO = next(
        path
        for path in (working_directory, *working_directory.parents)
        if (path / "pyproject.toml").is_file() and (path / "src" / "effectome").is_dir()
    )
except StopIteration as error:
    raise RuntimeError("Open this notebook from inside the effectome application repository.") from error

project_src = str(REPO / "src")
if project_src not in sys.path:
    sys.path.insert(0, project_src)

print("Notebook kernel", sys.executable)
"""

RUN_SETTINGS = """\
RUN_ID = "motif-csl-01"
OUTPUT_ROOT = REPO / "outputs" / "celegans-rollout" / RUN_ID
print("Run directory", OUTPUT_ROOT)
"""


def write_notebook(name: str, cells: list[dict], *, root: Path | None = None) -> None:
    """Write one clean notebook with stable cell identifiers."""
    payload = {
        "cells": [{"id": f"worm-rollout-{index}", **cell} for index, cell in enumerate(cells)],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3.14 (effectome .venv)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    destination = ROOT if root is None else root
    destination.mkdir(parents=True, exist_ok=True)
    (destination / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    write_notebook(
        "00_data_and_timing.ipynb",
        [
            markdown_cell(
                "# 00 · Data and timing",
                "",
                "Start here. Check the pinned BunDLe-Net NoStim files and freeze the worm list,",
                "chronological splits, forecast timing, and selected CSL estimator configurations.",
                "",
                "Select the project Python 3.14 `.venv` kernel. The default processes all five",
                "worms separately. Use `WORM_INDICES = (0,)` for a quick pilot.",
                "Set `CSL_METHODS` to a subset of the",
                "[shared method list](../../conf/cross_method/empirical_csl.yaml).",
                "Set a new `RUN_ID` when changing these settings, then use the same",
                "ID in notebooks 01 and 02.",
                "[Environment and data setup](../README.md#c-elegans-motif-rollout)",
            ),
            code_cell(BOOTSTRAP),
            code_cell(
                RUN_SETTINGS
                + """\

# None uses data/c_elegans/bundle_net_raw in the application repository.
DATA_ROOT = None
WORM_INDICES = (0, 1, 2, 3, 4)
CSL_METHODS = None  # All five by default. Example subset: ("fast_cgc", "pcmci")
"""
            ),
            code_cell(
                """\
import pandas as pd

from effectome.workflows.celegans_rollout import preflight

plans = preflight(
    REPO, OUTPUT_ROOT, worm_indices=WORM_INDICES, data_root=DATA_ROOT, method_names=CSL_METHODS,
)
overview_columns = ["recording_id", "neurons", "frames", "fps", "absent_training_motifs"]
display(pd.DataFrame(plans).reindex(columns=overview_columns))
for worm_plan in plans:
    display({
        "recording_id": worm_plan["recording_id"],
        "timing": worm_plan["timing"],
        "fictive_motif_counts": worm_plan["fictive_motif_counts"],
    })
print("Saved", OUTPUT_ROOT / "preflight.json")
"""
            ),
            markdown_cell(
                "The target is the supplied eight-class fictive motor motif annotation.",
                "The preflight resolves timing from each worm's observed sampling rate.",
                "Continue to [01 · Fit and forecast](01_fit_and_forecast.ipynb).",
            ),
        ],
    )

    write_notebook(
        "01_fit_and_forecast.ipynb",
        [
            markdown_cell(
                "# 01 · Fit and forecast",
                "",
                "Use the run prepared by [00 · Data and timing](00_data_and_timing.ipynb).",
                "Fit a shared motif readout per worm, then fit the chosen CSL estimators independently",
                "on the same training windows. Each method supplies separate lag-1 and lag-2",
                "support for the signed mechanism. Save pooled and local forecasts at the same origins.",
                "",
                "Set `WORKERS` to cap the number of connectivity windows fitted concurrently.",
                "The selector switches between paired pooled and local forecasts using past",
                "forecasts whose targets have already been observed. The result table shows",
                "which fits finished and the reason for any unavailable method.",
            ),
            code_cell(BOOTSTRAP),
            code_cell(RUN_SETTINGS),
            code_cell(
                """\
import pandas as pd

from effectome.workflows.celegans_rollout import run_forecasts

WORKERS = 10
print(f"Connectivity workers: up to {WORKERS}")
display(pd.DataFrame(run_forecasts(REPO, OUTPUT_ROOT, workers=WORKERS)))
"""
            ),
            markdown_cell("Continue to [02 · Score and disconnections](02_score_and_disconnections.ipynb)."),
        ],
    )

    write_notebook(
        "02_score_and_disconnections.ipynb",
        [
            markdown_cell(
                "# 02 · Score forecasts and inspect disconnections",
                "",
                "Use the same run ID as [01 · Fit and forecast](01_fit_and_forecast.ipynb).",
                "Compare held-out multiclass Brier scores for each estimator's selected, pooled, and local",
                "forecasts against decoded persistence and training prevalence. Lower scores are better.",
                "",
                "Leave `DISCONNECT_ROIS` empty for forecast evaluation. To inspect a paired",
                "model-based disconnection, provide a tuple of original recording-local ROI IDs.",
                "For ROI-specific disconnections, use a run for the worm of interest.",
                "The reported shift describes motif probabilities under the fitted model.",
            ),
            code_cell(BOOTSTRAP),
            code_cell(
                RUN_SETTINGS
                + """\

DISCONNECT_ROIS = ()
"""
            ),
            code_cell(
                """\
import matplotlib.pyplot as plt
import pandas as pd

from effectome.workflows.celegans_rollout import summarize

evaluations = summarize(REPO, OUTPUT_ROOT, disconnect_rois=DISCONNECT_ROIS)
scored = [entry for entry in evaluations if "brier" in entry]
if scored:
    brier = pd.DataFrame([
        {"Recording": entry["recording_id"], "Estimator": entry["method"], **entry["brier"]}
        for entry in scored
    ]).set_index(["Recording", "Estimator"])
    display(brier)
    for recording, scores in brier.groupby(level="Recording", sort=False):
        axes = scores.droplevel("Recording").plot.bar(figsize=(10, 4), rot=15)
        axes.set(title=recording, xlabel="Estimator", ylabel="Held-out Brier score (lower is better)")
        axes.legend(title="Forecast", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.show()
print("Saved", OUTPUT_ROOT / "summary.json")
for evaluation in evaluations:
    display({key: value for key, value in evaluation.items() if key != "brier"})
"""
            ),
        ],
    )

    write_long_discovery_notebook(ROOT)


def write_long_discovery_notebook(root: Path) -> None:
    write_notebook(
        "00_compare_all_five_estimators.ipynb",
        [
            markdown_cell(
                "# C. elegans · Five-estimator comparison",
                "",
                "Fit all five CSL estimators at lags 1 and 2. The 295-second discovery histories give",
                "conventional c-GC and c-GC* enough samples for conditioning on five past frames.",
                "Each worm supplies two overlapping discovery windows. The held-out forecast origins",
                "and pooled and local forecast settings match the standard C. elegans run.",
                "[Environment and data setup](../README.md#c-elegans-motif-rollout)",
            ),
            code_cell(BOOTSTRAP),
            code_cell(
                RUN_SETTINGS.replace("motif-csl-01", "motif-csl-long-01")
                + """\

DATA_ROOT = None
WORM_INDICES = (0, 1, 2, 3, 4)
WORKERS = 10
DISCONNECT_ROIS = ()
"""
            ),
            code_cell(
                """\
import logging
import os
from contextlib import contextmanager

import pandas as pd
from tqdm.auto import tqdm

from effectome.workflows.celegans_rollout import METHOD_LABELS, preflight, run_forecasts, summarize


@contextmanager
def long_discovery():
    key = "EFFECTOME_CELEGANS_DISCOVERY_SECONDS"
    previous = os.environ.get(key)
    os.environ[key] = "295.0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
"""
            ),
            markdown_cell("## 1. Verify and save the run settings"),
            code_cell(
                """\
with long_discovery():
    plans = preflight(
        REPO, OUTPUT_ROOT, worm_indices=WORM_INDICES, data_root=DATA_ROOT, method_names=tuple(METHOD_LABELS),
    )
display(pd.DataFrame([
    {
        "Recording": plan["recording_id"],
        "ROIs": plan["neurons"],
        "Discovery window (frames)": plan["timing"]["discovery_history"],
        "Discovery windows": plan["timing"]["discovery_windows"],
        "Held-out origins": plan["timing"]["forecast_origins"],
    }
    for plan in plans
]))
"""
            ),
            markdown_cell(
                "## 2. Fit and forecast",
                "",
                "Each estimator can fit up to two discovery windows concurrently for the current worm.",
                "The log shows which estimator is running. The bar advances after each fit finishes",
                "or is reused.",
                "Rerun this cell to resume and reuse completed estimator fits.",
            ),
            code_cell(
                """\
fit_logger = logging.getLogger("effectome.workflows.celegans_rollout")
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))
previous_level, previous_propagate = fit_logger.level, fit_logger.propagate
fit_logger.addHandler(handler)
fit_logger.setLevel(logging.INFO)
fit_logger.propagate = False
try:
    with tqdm(total=len(WORM_INDICES) * len(METHOD_LABELS), desc="CSL fits", unit="fit") as progress:
        def on_fit(row):
            progress.update()
            progress.set_postfix(
                worm=row["worm_index"], method=METHOD_LABELS[row["method"]], status=row["status"],
            )

        with long_discovery():
            fits = run_forecasts(REPO, OUTPUT_ROOT, workers=WORKERS, on_fit=on_fit)
finally:
    fit_logger.removeHandler(handler)
    fit_logger.setLevel(previous_level)
    fit_logger.propagate = previous_propagate
    handler.close()
display(pd.DataFrame(fits))
"""
            ),
            markdown_cell(
                "## 3. Compare held-out Brier scores",
                "",
                "Lower scores are better. The table includes any estimator whose fit was unavailable.",
            ),
            code_cell(
                """\
with long_discovery():
    evaluations = summarize(REPO, OUTPUT_ROOT, disconnect_rois=DISCONNECT_ROIS)
display(pd.DataFrame([
    {
        "Worm": row["worm_index"],
        "Estimator": row["method"],
        "Status": row["status"],
        "Reason": row.get("reason"),
        **row.get("brier", {}),
    }
    for row in evaluations
]))
print("Saved", OUTPUT_ROOT / "summary.json")
"""
            ),
        ],
        root=root,
    )


if __name__ == "__main__":
    main()
