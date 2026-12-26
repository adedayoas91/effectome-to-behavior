"""Planted controls check known mathematics, not discovery from noisy finite samples."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from effectome.experiments.transition_examples import (
    TRANSITION_EXAMPLE_SCENARIOS,
    TransitionExampleConfig,
    make_transition_example,
    make_transition_example_windows,
)


@pytest.mark.parametrize("scenario", TRANSITION_EXAMPLE_SCENARIOS)
def test_examples_have_finite_reproducible_activity_and_no_truth_behavior(scenario):
    config = TransitionExampleConfig(scenario=scenario, n_samples=384, trial_length=128, seed=7)
    recording = make_transition_example(config)
    recording.validate()
    repeated = make_transition_example(config)
    np.testing.assert_array_equal(recording.traces, repeated.traces)
    assert recording.traces.shape == (4, 384)
    assert np.all(np.isfinite(recording.traces))
    np.testing.assert_allclose(np.diff(recording.time), 1 / config.fps)
    assert recording.behavior == {}
    assert recording.metadata["truth_scope"] == "metadata_only_not_predictors_or_behavior"
    for matrix in recording.metadata["true_coefficients"]:
        assert np.max(np.abs(np.linalg.eigvals(matrix))) < 1
    other = make_transition_example(TransitionExampleConfig(
        scenario=scenario, n_samples=384, trial_length=128, seed=8
    ))
    assert not np.array_equal(recording.traces, other.traces)


def test_distinct_rotating_circuits_have_the_same_exact_stationary_gaussian_marginal():
    recording = make_transition_example(TransitionExampleConfig(n_samples=300, regime_dwell=64))
    coefficients = recording.metadata["true_coefficients"]
    innovations = recording.metadata["true_innovation_covariances"]
    covariance = recording.metadata["true_stationary_covariances"]
    assert not np.allclose(coefficients[0], coefficients[1])
    assert np.sign(coefficients[0, 0, 1]) != np.sign(coefficients[1, 0, 1])
    for matrix, noise, stationary in zip(coefficients, innovations, covariance, strict=True):
        np.testing.assert_allclose(stationary, np.eye(recording.n_neurons), atol=1e-12)
        np.testing.assert_allclose(matrix.T @ stationary @ matrix + noise, stationary, atol=1e-12)
    np.testing.assert_array_equal(recording.metadata["true_stationary_means"], np.zeros((2, 4)))
    assert recording.metadata["identical_stationary_marginals"]
    # Do not assert equality of two random empirical means/covariances.


def test_one_to_one_control_has_distinct_stationary_activity_centers():
    recording = make_transition_example(TransitionExampleConfig(scenario="one_to_one", n_samples=300))
    means = recording.metadata["true_stationary_means"]
    assert means[0, 0] < 0 < means[1, 0]
    for mean, matrix, intercept in zip(
        means, recording.metadata["true_coefficients"], recording.metadata["true_intercepts"], strict=True
    ):
        np.testing.assert_allclose(mean @ matrix + intercept, mean, atol=1e-12)
    assert not recording.metadata["identical_stationary_marginals"]


def test_fixed_circuit_initial_conditions_are_declared_independent_trial_boundaries():
    recording = make_transition_example(TransitionExampleConfig(
        scenario="fixed_circuit", n_samples=384, trial_length=128
    ))
    assert recording.metadata["true_coefficients"].shape == (1, 4, 4)
    np.testing.assert_array_equal(recording.metadata["true_regime"], np.zeros(384, dtype=int))
    np.testing.assert_array_equal(recording.traces[0, [0, 128, 256]], [4.0, -4.0, 4.0])
    windows = make_transition_example_windows(recording, history_length=32, target_length=8, stride=16)
    for anchor in windows.anchors:
        assert any(
            start <= anchor.context_start < anchor.context_stop <= stop
            for start, stop in recording.metadata["valid_ranges"]
        )
    assert any(anchor.gap_before for anchor in windows.anchors)
    assert not windows.metadata["neural_standardization"]["enabled"]
    assert windows.metadata["preprocess_dependency"]["future_support"] == 0
    assert windows.behavior_per_window == {}


@pytest.mark.parametrize("kwargs", [
    {"scenario": "unregistered"}, {"n_neurons": 1}, {"n_samples": 2},
    {"contraction": 1}, {"fixed_contraction": float("nan")},
    {"rotation_angle": 0}, {"noise_std": -1}, {"fps": 0}, {"seed": -1},
])
def test_invalid_example_design_is_rejected(kwargs):
    with pytest.raises(ValueError):
        TransitionExampleConfig(**kwargs)


def test_synthetic_builders_create_output_free_notebooks_without_clearing_saved_runs(tmp_path, monkeypatch):
    from notebooks._build_notebooks import write_notebook
    from synthetic import (
        _build_behavior_supervised_notebook,
        _build_behavior_transition_notebook,
        _build_csl_sanity_notebook,
        _build_driver_notebook,
        _build_manifold_notebook,
        _build_mechanism_notebook,
        _build_replication_notebook,
        _build_validation_notebook,
    )

    def redirected(path, cells):
        write_notebook(tmp_path / path.name, cells)

    for module in (_build_csl_sanity_notebook, _build_driver_notebook, _build_mechanism_notebook,
                   _build_replication_notebook, _build_validation_notebook, _build_manifold_notebook,
                   _build_behavior_supervised_notebook, _build_behavior_transition_notebook):
        monkeypatch.setattr(module, "write_notebook", redirected)
        module.main()
    fitting_switches = {
        "01_four_csl_sanity.ipynb": {"RUN_SANITY"},
        "04_framework_validation.ipynb": {"RUN_VALIDATION"},
        "05_driver_recovery.ipynb": {"RUN_DRIVER_VALIDATION"},
        "06_mechanism_driver_validation.ipynb": {"RUN", "RUN_HISTORY_COMPARISON"},
        "07_mechanism_replication.ipynb": {"RUN"},
        "08_learned_manifold_validation.ipynb": {"RUN"},
        "09_behavior_supervised_validation.ipynb": {"RUN"},
        "10_behavior_transition_experiment.ipynb": {"RUN"},
    }
    generated = list(tmp_path.glob("*.ipynb"))
    assert {path.name for path in generated} == fitting_switches.keys()
    for path in generated:
        notebook = json.loads(path.read_text())
        assert notebook["metadata"]["language_info"]["version"].startswith("3.14")
        enabled = set()
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert cell["execution_count"] is None
            assert cell["outputs"] == []
            tree = ast.parse("".join(cell["source"]))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    if node.value.value is True:
                        enabled.update(target.id for target in node.targets if isinstance(target, ast.Name))
        assert fitting_switches[path.name] <= enabled


def _notebook_switches(source: str, switches: dict[str, bool]) -> ast.Module:
    """Test explicit inspection mode without launching the user's fitting workload."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in switches:
                node.value = ast.copy_location(ast.Constant(switches[target.id]), node.value)
    return ast.fix_missing_locations(tree)


def test_mechanism_notebook_runs_oracle_panel_from_nested_working_directory(tmp_path, monkeypatch):
    from notebooks._build_notebooks import write_notebook
    from synthetic import _build_mechanism_notebook

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root / "synthetic" / "results")
    path = tmp_path / "06_mechanism_driver_validation.ipynb"
    monkeypatch.setattr(_build_mechanism_notebook, "write_notebook",
                        lambda _destination, cells: write_notebook(path, cells))
    _build_mechanism_notebook.main()
    notebook = json.loads(path.read_text())
    namespace = {"__name__": "__main__"}
    output = tmp_path / "oracle-only"
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        tree = _notebook_switches(source, {
            "RUN": True, "ORACLE_ONLY": True, "RUN_HISTORY_COMPARISON": False,
        })
        exec(compile(tree, f"mechanism-notebook:cell-{index}", "exec"), namespace)
        if 'PROFILE = "smoke"' in source:
            namespace["OUTPUT"] = output
            namespace["HISTORY_OUTPUT"] = tmp_path / "history"
    report = json.loads((output / "mechanism-validation.json").read_text())
    assert report["execution_complete"]
    assert report["available_method_runs"] == report["attempted_method_runs"] == 4
    assert report["planned_methods"] == ["known_support", "empty_support"]
    assert (output / "run.log").is_file()
    assert not report["scientific_validation_passed"]


def test_native_notebook_fitting_stops_when_conventional_runtime_is_missing(tmp_path):
    from effectome.workflows.cross_method import load_cross_method_profile
    from notebooks._shared import require_conventional_runtime

    _, methods = load_cross_method_profile("csl_sanity")
    with pytest.raises(RuntimeError, match="uv sync --project tools/conventional-cgc"):
        require_conventional_runtime(methods, project_root=tmp_path)
    require_conventional_runtime({"fast_cgc": methods["fast_cgc"]}, project_root=tmp_path)
