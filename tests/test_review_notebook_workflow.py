"""Notebook entry points use the reviewed optional-state and role contracts."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from notebooks._build_notebooks import (
    notebook_community,
    notebook_linking,
    notebook_manifold,
    notebook_probabilistic,
    notebook_state_calibration,
    notebook_states,
)

REPO = Path(__file__).resolve().parents[1]


def _source(payload):
    return "\n".join("".join(cell["source"]) for cell in payload["cells"])


def _keyword_calls(payload, function):
    for cell in payload["cells"]:
        if cell["cell_type"] == "code":
            tree = ast.parse("".join(cell["source"]))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == function
                ):
                    yield {keyword.arg: keyword.value for keyword in node.keywords}


def test_state_templates_use_nested_prospective_selection_instead_of_forced_states():
    for method, label in (("cgc", "fastC-GC"), ("correlation_partial", "Partial Correlation Baseline")):
        payload = {"cells": notebook_states(method, label)}
        graph, = _keyword_calls(payload, "GraphStateConfig")
        assert ast.literal_eval(graph["n_states"]) == 1, method
        assert ast.literal_eval(graph["metric"]) == "frobenius", method
        assert ast.literal_eval(graph["analysis_scope"]) == "prospective", method
        assert ast.literal_eval(graph["feature_representation"]) == "signed_lag_offdiag", method
        evaluation, = _keyword_calls(payload, "run_graph_states_and_transitions")
        assert "selection_cfg" in evaluation, method
        assert ast.literal_eval(evaluation["analysis_scope"]) == "prospective", method
        assert ast.literal_eval(evaluation["on_unavailable"]) == "return", method
        assert "if states is None:" in _source(payload), method
        source = _source(payload)
        assert "continuous baselines" in source and "Raw-history purging" in source, method
        assert "Label-permutation tests do not establish neural regimes" in source, method


def test_role_and_hmm_templates_keep_their_distinct_optional_scope():
    roles = {"cells": notebook_community("cgc", "fastC-GC")}
    configuration, = _keyword_calls(roles, "CommunityConfig")
    extras = ast.literal_eval(configuration["extra"])
    assert extras["n_communities"] == 1
    assert extras["feature_representation"] == "signed_in_out"
    source = _source(roles)
    assert "Temporal Neuron Roles" in source and "Leiden" in source
    hmm = {"cells": notebook_probabilistic("cgc", "fastC-GC")}
    configuration, = _keyword_calls(hmm, "ProbabilisticStateConfig")
    assert ast.literal_eval(configuration["n_states"]) == 1
    assert "Optional descriptive HMM" in _source(hmm)


def test_generator_and_new_raw_calibration_notebook_use_the_same_contract():
    for cells in (
        notebook_states("cgc", "fastC-GC"), notebook_community("cgc", "fastC-GC"),
        notebook_probabilistic("cgc", "fastC-GC"), notebook_state_calibration(),
    ):
        for cell in cells:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
    graph, = _keyword_calls({"cells": notebook_states("cgc", "fastC-GC")}, "GraphStateConfig")
    assert ast.literal_eval(graph["n_states"]) == 1
    path = REPO / "synthetic" / "10_validation" / "state_calibration.ipynb"
    payload = json.loads(path.read_text())
    source = _source(payload)
    assert 'state_calibration_profile("smoke")' in source
    assert "run_state_calibration(CALIBRATION_CFG)" in source
    assert "write_state_calibration_report" in source
    assert "not a validated neural-regime claim" in source


def test_manifold_defaults_are_supported_and_linking_handles_unavailable_states():
    manifold = _source({"cells": notebook_manifold("cgc", "fastC-GC")})
    assert 'MANIFOLD_CONFIG_NAME = "classical"' in manifold
    assert '"bundle_net_reference_recording" / "artifact.pkl"' not in manifold
    for directed in (True, False):
        linking = _source({"cells": notebook_linking("cgc", "fastC-GC", directed=directed)})
        assert 'if report.get("status") == "unavailable":' in linking
