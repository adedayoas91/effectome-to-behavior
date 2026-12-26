"""Generate the three numbered V2a-RSN notebooks and historical redirects."""

from __future__ import annotations

from pathlib import Path

from notebooks._build_notebooks import code_cell, markdown_cell, write_notebook

ROOT = Path(__file__).resolve().parent / "v2a_rsns"
RUN_SETTINGS = 'RUN_ID = "v2a-csl-01"\n'


def write_v2a_rollout(root: Path = ROOT) -> None:
    write_notebook(
        root / "00_data_and_timing.ipynb",
        [
            markdown_cell(
                "# 00 · V2a-RSN data and timing",
                "",
                "Choose the recordings and profile here. Keep identified emitter and receiver ROIs in",
                "ICA order and drop flagged frames from fluorescence and aligned tail angle. Original",
                "timestamps and frame indices keep lagged windows within contiguous recording stretches.",
                "The default uses complete 60-second histories and retains lags 1 and 2.",
                "Choose `development` for the historical eight-estimator profile.",
                "Set `CSL_METHODS` to a subset of the selected profile's methods.",
                "The default uses the [shared method list](../../conf/cross_method/empirical_csl.yaml).",
                "Use a fresh run ID when changing the setup.",
            ),
            code_cell(
                '''from IPython.display import display
from pandas import DataFrame

from notebooks._shared import PROJECT_ROOT
from notebooks._v2a_rollout import RECORDING_IDS, prepare_v2a

'''
                + RUN_SETTINGS
                + '''PROFILE = "v2a_csl"
SELECTED_RECORDINGS = RECORDING_IDS  # Select a subset as a tuple of recording IDs.
CSL_METHODS = None  # Use all methods in the profile. Example for v2a_csl: ("fast_cgc", "pcmci")
GROUPS = {}  # Optional: {recording_id: {group_name: [recording-local ROI IDs]}}

summary = prepare_v2a(
    PROJECT_ROOT, RUN_ID, recording_ids=SELECTED_RECORDINGS, profile=PROFILE,
    method_names=CSL_METHODS, groups=GROUPS,
)
display(DataFrame(summary))
'''
            ),
            markdown_cell("Continue to [01 · Fit and forecast](01_fit_and_forecast.ipynb)."),
        ],
    )
    write_notebook(
        root / "01_fit_and_forecast.ipynb",
        [
            markdown_cell(
                "# 01 · V2a-RSN fit and forecast",
                "",
                "Use the same run ID as [00 · Data and timing](00_data_and_timing.ipynb). Fit independent",
                "connectivity matrices and save held-out transition predictions at matched origins.",
                "Within each recording, all methods share one training-owned manifold and event table.",
                "Set `WORKERS` to cap the number of connectivity windows fitted concurrently.",
                "The conventional methods require the separate locked CPU environment. Run",
                "`uv sync --project tools/conventional-cgc --python 3.13.5 --locked` "
                "from the repository root.",
            ),
            code_cell(
                '''from IPython.display import display
from pandas import DataFrame

from notebooks._shared import PROJECT_ROOT
from notebooks._v2a_rollout import fit_v2a

'''
                + RUN_SETTINGS
                + '''FORCE = False
WORKERS = 10

print(f"Connectivity workers: up to {WORKERS}")
display(DataFrame(fit_v2a(PROJECT_ROOT, RUN_ID, force=FORCE, workers=WORKERS)))
'''
            ),
            markdown_cell("Continue to [02 · Compare connectivity](02_compare_connectivity.ipynb)."),
        ],
    )
    write_notebook(
        root / "02_compare_connectivity.ipynb",
        [
            markdown_cell(
                "# 02 · V2a-RSN compare connectivity",
                "",
                "Use the same run ID as [01 · Fit and forecast](01_fit_and_forecast.ipynb).",
                "Read the saved fits, compare selected edges on identical ROI axes, and export the",
                "plots, held-out scores, and neuron/group omission scores.",
                "",
                "The four native GC matrices contain binary edge decisions. PCMCI+ stores signed MCI",
                "dependence statistics. The plot compares selected support, and retains the native values",
                "in the underlying fitted checkpoint. Omission scores measure predictive contributions.",
                "Use `GRAPH_LAG` to view the matrix for one lag in frames.",
            ),
            code_cell(
                '''from IPython.display import display
from pandas import DataFrame

from effectome.workflows.cross_method import write_cross_method_report
from notebooks._shared import PROJECT_ROOT
from notebooks._v2a_connectivity import compare_v2a_connectivity
from notebooks._v2a_rollout import saved_v2a_fits

'''
                + RUN_SETTINGS
                + '''EVALUATION_EVENT = 0  # Zero-based index among held-out events in each recording.
GRAPH_LAG = None  # None shows all retained lags. Choose 1 or 2 for a single lag.
FOCUS_ROIS = {}  # Optional: {recording_id: recording-local ROI ID as a string}
'''
            ),
            code_cell(
                '''for recording_id, report, destination in saved_v2a_fits(PROJECT_ROOT, RUN_ID):
    print(recording_id)
    focus_roi = FOCUS_ROIS.get(recording_id)
    figure, matrix_scores = compare_v2a_connectivity(report, EVALUATION_EVENT, focus_roi, graph_lag=GRAPH_LAG)
    display(figure)
    display(DataFrame(matrix_scores))
    if focus_roi is not None:
        contributions = [
            {"Method": method, **row}
            for method, result in report["methods"].items()
            if result["status"] == "available"
            for row in result["prediction"]["omission_scores"]
            if row["unit"] == f"neuron:{focus_roi}"
        ]
        display(DataFrame(contributions))
    matrix_keys = {"graph_matrices", "lagged_graph_matrices"}
    summaries = {
        method: {key: value for key, value in result.items() if key not in matrix_keys}
        for method, result in report["methods"].items()
    }
    paths = write_cross_method_report({**report, "methods": summaries}, destination)
    lag_suffix = f"-lag-{GRAPH_LAG}" if GRAPH_LAG is not None else ""
    figure_path = destination / f"connectivity-event-{EVALUATION_EVENT}{lag_suffix}.png"
    figure.savefig(figure_path, dpi=160)
    for path in (*paths, figure_path):
        print("Saved", path)
'''
            ),
        ],
    )


if __name__ == "__main__":
    write_v2a_rollout()
