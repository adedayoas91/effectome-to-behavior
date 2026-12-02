"""Generate the run-ready notebooks for the cross-estimator synthetic replay."""

from pathlib import Path

from notebooks._build_notebooks import code_cell, markdown_cell
from synthetic._build_support_notebooks import write_notebook

RUN_SETTINGS = """
from pathlib import Path

from synthetic.csl_notebook_workflow import configure_csl_notebook

PROFILE = "retrospective"  # Use "smoke" here and in the other notebooks for a short run.
RUN_ID = "csl-01"
SOURCE_ROOT = None  # Or Path("/path/to/a/completed/support-01").

EXPERIMENT = configure_csl_notebook(
    PROJECT_ROOT, profile=PROFILE, run_id=RUN_ID, source_root=SOURCE_ROOT,
)
print("Source support run", EXPERIMENT.source_root)
print("Cross-estimator results", EXPERIMENT.run_root)
"""


def main() -> None:
    root = Path(__file__).resolve().parent / "csl_robustness"
    root.mkdir(exist_ok=True)
    write_notebook(
        root / "00_preflight.ipynb",
        [
            markdown_cell(
                "# 00 · Check the cross-estimator run",
                "",
                "The default comparison replays 20 existing synthetic seeds under three "
                "conditions. It asks whether graph estimates with different links give similar "
                "changes in behavior after the same neural outputs are disconnected.",
                "",
                "The estimators are conventional c-GC, c-GC*, fastC-GC, fastC-GC* and lag-one PCMCI+ "
                "with ParCorr. The benchmark compares native and density-matched masks, relaxed "
                "fastC-GC, dense ridge, and shuffles that preserve incoming and outgoing degrees. "
                "It holds the readout, model family, starting states and standardized noise draws fixed.",
                "",
                "Select the repository Python 3.14 kernel. See the [environment setup]"
                "(../README.md#cross-estimator-intervention-benchmark) for the application, "
                "conventional c-GC and behavior encoder environments.",
            ),
            code_cell(RUN_SETTINGS),
            code_cell("""
from IPython.display import display

from synthetic.csl_notebook_workflow import preflight_csl_notebook

display(preflight_csl_notebook(EXPERIMENT))
"""),
            markdown_cell(
                "If the source run is already complete, notebook 01 reuses it. To reuse a copy on "
                "another machine, copy the complete source directory and set `SOURCE_ROOT` to it "
                "in notebooks 00 and 01. On a fresh checkout, notebook 01 can build the source "
                "cases before starting the five-estimator replay.",
                "",
                "Continue to [01 · Run the comparison](01_run_cross_estimator.ipynb).",
            ),
        ],
    )
    write_notebook(
        root / "01_run_cross_estimator.ipynb",
        [
            markdown_cell(
                "# 01 · Run the cross-estimator comparison",
                "",
                "Run All starts the 60-case retrospective replay with the settings below. "
                "With `BUILD_MISSING_SOURCE = True`, the notebook first builds or resumes the "
                "source support run if needed. That stage can take a substantial amount of time. "
                "Use the same profile and run ID in notebook 02.",
            ),
            code_cell(RUN_SETTINGS),
            code_cell("""
import json

from IPython.display import display

from synthetic.csl_notebook_workflow import run_csl_notebook

RUN = True
WORKERS = 3
BUILD_MISSING_SOURCE = True

if RUN:
    display(run_csl_notebook(EXPERIMENT, workers=WORKERS, build_missing_source=BUILD_MISSING_SOURCE))
else:
    report_path = EXPERIMENT.run_root / "report.json"
    if report_path.is_file():
        display(json.loads(report_path.read_text()))
    else:
        print("The cross-estimator run has not started.")
"""),
            markdown_cell(
                "Progress streams in the cell and in `run.log` under the printed results directory. "
                "`report.json` records completed cases and estimator coverage. Run this notebook "
                "again with the same settings to reuse completed cases. Use a fresh run ID after "
                "changing estimator settings or repairing an unavailable backend.",
                "",
                "When `execution_complete` is true, open [02 · Compare effects](02_compare_effects.ipynb).",
            ),
        ],
    )
    write_notebook(
        root / "02_compare_effects.ipynb",
        [
            markdown_cell(
                "# 02 · Compare graphs and intervention effects",
                "",
                "Use the profile and run ID from notebook 01. Check estimator coverage first. "
                "Then compare directed edge overlap with the discrepancy between intervention curves "
                "on paired held-out origins. Similar effects on identical graphs provide a "
                "replay check. Similar effects on different graphs address the robustness question.",
            ),
            code_cell(RUN_SETTINGS),
            code_cell("""
from IPython.display import display

from synthetic.csl_rollout_review import review_csl_run

review = review_csl_run(EXPERIMENT.run_root)
display(review["coverage"])
if not review["unavailable"].empty:
    display(review["unavailable"])

metrics = review["metrics"]
columns = ["support_edges", "outgoing_rows", "forecast_mae", "active_effect_mae", "active_zero_cut_pairs"]
display(metrics.groupby(["scenario", "arm"])[columns].median().round(5))

agreement = review["agreement"]
if not agreement.empty:
    for label, suffix in (("Native supports", "_native"), ("Density-matched supports", "_matched")):
        pairs = agreement[agreement["left"].str.endswith(suffix) & agreement["right"].str.endswith(suffix)]
        if not pairs.empty:
            print(label)
            display(pairs.groupby(["scenario", "left", "right"]).agg(
                paired_seeds=("seed", "nunique"),
                median_graph_jaccard=("graph_jaccard", "median"),
                median_active_curve_difference=("active_effect_difference_mae", "median"),
                median_joint_cut_sign_agreement=("joint_cut_sign_agreement", "median"),
                jointly_meaningful_components=("joint_cut_joint_signal_components", "sum"),
            ).round(5))
"""),
            markdown_cell(
                "The tables summarize the archived process seeds by scenario. "
                "A zero-edge cut leaves that fitted model unchanged. Check the cut counts "
                "and sign denominators before interpreting apparent agreement.",
                "",
                "Choose a scenario, seed, pair of arms, and intervention below to inspect the "
                "matrices and both lead-wise behavior effects alongside the simulator.",
            ),
            code_cell("""
import matplotlib.pyplot as plt

from synthetic.csl_rollout_review import plot_csl_case

SCENARIO = "driver_switch"
SEED = None  # None selects the first available seed for this scenario and pair.
LEFT = "fast_cgc_native"
RIGHT = "pcmci_native"
UNIT = "group:driver_pair"
ORIGIN_INDEX = None  # None selects the first oracle-active origin for this unit, if available.

cases = review["cases"]
selected = cases[
    cases["scenario"].eq(SCENARIO)
    & cases["arms"].map(lambda arms: LEFT in arms and RIGHT in arms)
].sort_values("seed")
if SEED is not None:
    selected = selected[selected["seed"].eq(SEED)]
if selected.empty:
    raise ValueError("Choose a scenario, seed and pair of arms available in the coverage tables.")
case_path = Path(selected.iloc[0]["case_path"])
figure = plot_csl_case(case_path, left=LEFT, right=RIGHT, unit=UNIT, origin_index=ORIGIN_INDEX)
plt.show()
plt.close(figure)
"""),
        ],
    )


if __name__ == "__main__":
    main()
