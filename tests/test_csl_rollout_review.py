"""Verify the notebook review against persisted cross-estimator artifacts."""

import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from effectome.experiments.manifold_validation import _digest
from effectome.workflows.resume import content_fingerprint
from synthetic.csl_rollout_review import plot_csl_case, review_csl_run


@pytest.fixture
def completed_run(tmp_path: Path) -> tuple[Path, Path]:
    protocol = {"profile": "smoke", "methods": {"fast_cgc": {}}}
    signature = content_fingerprint(protocol)
    (tmp_path / "protocol.json").write_text(json.dumps({**protocol, "signature": signature}))
    case_dir = tmp_path / "cases" / "driver_switch-42"
    case_dir.mkdir(parents=True)
    arms = {"fast_cgc_native": 0, "fast_cgc_relaxed": 0, "dense": 2}
    units = ["group:driver_pair", "neuron:0"]
    relative = "cases/driver_switch-42/case.json"
    arrays = {
        "oracle_active": np.array([[False, False], [True, True]]),
        "origin_trials": np.array([24, 25]),
        "origin_samples": np.array([512, 640]),
        "oracle_effects": np.zeros((2, 2, 2, 2)),
    }
    for arm, edges in arms.items():
        arrays[f"{arm}_support"] = np.asarray([[False, edges > 0], [edges > 0, False]])
        arrays[f"{arm}_effects"] = np.zeros((2, 2, 2, 2))
    arrays["dense_effects"][1, 0, :, 0] = [4, 6]
    arrays["dense_effects"][1, 1, :, 0] = [1, 2]
    curves_path = case_dir / "curves.npz"
    np.savez_compressed(curves_path, **arrays)
    case = {
        "signature": signature,
        "scenario": "driver_switch",
        "seed": 42,
        "effect_origins": 2,
        "unavailable": {},
        "artifacts": {"curves.npz": _digest(curves_path)},
        "arms": {
            arm: {"support_edges": edges, "active_effect_mae": 0.1, "active_effect_mae_by_step": [0.1, 0.1]}
            for arm, edges in arms.items()
        },
        "arm_agreement": [
            {"left": left, "right": right, "joint_cut_pairs": 0, "joint_cut_sign_agreement": None}
            for left, right in combinations(sorted(arms), 2)
        ],
        "unit_order": units,
        "primary_units": units,
        "restoration_contrasts": {"group:driver_pair:restore:1": [units[0], units[1], 1]},
        "seconds": [0.1, 0.2],
    }
    case_path = tmp_path / relative
    case_path.write_text(json.dumps(case))
    report = {
        "profile": "smoke", "signature": signature, "execution_complete": True, "planned_cases": 1,
        "completed_cases": 1, "method_coverage": {"fast_cgc": 1},
        "cases": {
            "driver_switch-42": {"metrics": relative, "effect_origins": 2, "arms": 3, "unavailable": {}},
        },
    }
    (tmp_path / "report.json").write_text(json.dumps(report))
    return tmp_path, case_path


def test_review_reports_overlap_without_treating_two_empty_masks_as_agreement(completed_run):
    root, case = completed_run
    review = review_csl_run(root)
    assert review["cases"].iloc[0]["case_path"] == case
    assert review["metrics"].shape[0] == 3
    assert "active_effect_mae_by_step" not in review["metrics"].columns
    comparisons = review["agreement"]
    assert comparisons.loc[comparisons["union_edges"] > 0, "graph_jaccard"].tolist() == [0.0, 0.0]
    assert comparisons.loc[comparisons["union_edges"] == 0, "graph_jaccard"].isna().all()
    assert comparisons["joint_cut_pairs"].tolist() == [0, 0, 0]
    assert review["coverage"].to_dict("records") == [
        {"method": "fast_cgc", "available_cases": 1, "planned_cases": 1},
    ]


def test_review_rejects_incomplete_or_mixed_runs(completed_run):
    root, case = completed_run
    report_path = root / "report.json"
    report = json.loads(report_path.read_text())
    report["execution_complete"] = False
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="incomplete"):
        review_csl_run(root)
    report["execution_complete"] = True
    report_path.write_text(json.dumps(report))
    payload = json.loads(case.read_text())
    payload["signature"] = "different-case"
    case.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="another cross-estimator protocol"):
        review_csl_run(root)


def test_review_rejects_changed_curve_artifact(completed_run):
    root, case = completed_run
    path = case.with_name("curves.npz")
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="failed integrity verification: curves.npz"):
        review_csl_run(root)


def test_plot_prefers_active_origin_and_uses_restore_minus_group_off(completed_run):
    plt.switch_backend("Agg")
    _, case = completed_run
    figure = plot_csl_case(case, left="dense", right="fast_cgc_native", unit="group:driver_pair:restore:1")
    try:
        assert figure.axes[2].get_ylabel() == "Restored minus group off"
        predicted = next(line for line in figure.axes[2].lines if line.get_label() == "dense")
        np.testing.assert_array_equal(predicted.get_ydata(), [-3, -4])
        assert "sample 640" in figure._suptitle.get_text()
    finally:
        plt.close(figure)
