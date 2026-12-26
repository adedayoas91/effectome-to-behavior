"""Verify the native-support and density-control contracts."""

import json
from pathlib import Path

import numpy as np
import pytest

from effectome.connectivity import ConnectivityConfig, ConnectivityFactory
from effectome.data_module.schema import Window, WindowedSegments
from effectome.experiments.behavior_transition_graphs import discover_pcmci_transition_supports
from synthetic import csl_rollout_support as support


def test_native_relaxed_and_matched_masks_only_use_positive_votes():
    fast = np.zeros((4, 4, 4), dtype=bool)
    fast[:, 0, 1] = True
    fast[:, 1, 2] = True
    fast[:2, 0, 2] = True
    fast[0, 2, 1] = True
    other = np.zeros_like(fast)
    other[0, 2, 1] = True
    masks, diagnostics = support.build_masks(
        {"fast_cgc": fast, "pcmci": other}, native_frequency=0.75, relaxed_frequency=0.5,
        shuffle_count=1, seed=2,
    )

    assert np.argwhere(masks["fast_cgc_native"]).tolist() == [[0, 1], [1, 2]]
    assert np.argwhere(masks["fast_cgc_relaxed"]).tolist() == [[0, 1], [0, 2], [1, 2]]
    assert diagnostics["matched_edge_count"] == 1
    assert np.argwhere(masks["fast_cgc_matched"]).tolist() == [[0, 1]]
    assert np.argwhere(masks["pcmci_matched"]).tolist() == [[2, 1]]
    assert not masks["pcmci_native"].any()
    assert masks["dense"].sum() == 12


def test_degree_shuffles_are_reproducible_and_check_equal_graphs():
    baseline = np.roll(np.eye(3, dtype=bool), 1, axis=1)
    votes = {"fast_cgc": np.stack([baseline, baseline])}
    args = {"native_frequency": 0.75, "relaxed_frequency": 0.5, "shuffle_count": 8, "seed": 3}
    first, diagnostics = support.build_masks(votes, **args)
    second, second_diagnostics = support.build_masks(votes, **args)

    assert diagnostics == second_diagnostics
    for name, shuffle in diagnostics["shuffle_diagnostics"].items():
        mask = first[name]
        assert not np.diag(mask).any()
        np.testing.assert_array_equal(mask.sum(axis=0), baseline.sum(axis=0))
        np.testing.assert_array_equal(mask.sum(axis=1), baseline.sum(axis=1))
        np.testing.assert_array_equal(mask, second[name])
        assert shuffle["overlap_edges"] == (mask & baseline).sum()
        assert shuffle["changed"] == bool((mask != baseline).any())
    assert any(value["changed"] for value in diagnostics["shuffle_diagnostics"].values())

    locked = np.zeros((1, 3, 3), dtype=bool)
    locked[0, 0, 1:] = True
    _, shuffled = support.build_masks({"fast_cgc": locked}, **args)
    assert shuffled["shuffle_diagnostics"]["shuffle_1"] == {
        "accepted_swaps": 0, "overlap_edges": 2, "changed": False, "duplicate_of": "fast_cgc_native",
    }


def test_empty_or_unavailable_reference_is_reported_without_empty_matched_arms():
    empty = np.zeros((2, 3, 3), dtype=bool)
    options = dict(native_frequency=0.75, relaxed_frequency=0.5, shuffle_count=1, seed=3)
    masks, diagnostics = support.build_masks({"pcmci": empty}, **options)
    assert set(masks) == {"pcmci_native", "dense"}
    assert diagnostics["matched_edge_count"] is None
    assert "unavailable" in diagnostics["matched_unavailable"]
    masks, diagnostics = support.build_masks({"fast_cgc": empty}, **options)
    assert "fast_cgc_matched" not in masks
    assert diagnostics["matched_edge_count"] == 0


@pytest.mark.parametrize(
    ("votes", "message"),
    [(np.zeros((2, 3, 3)), "boolean"), (np.eye(3, dtype=bool)[None], "self edges")],
)
def test_invalid_vote_matrices_are_rejected(votes, message):
    with pytest.raises(ValueError, match=message):
        support.build_masks({"fast_cgc": votes}, native_frequency=0.75, relaxed_frequency=0.5,
                            shuffle_count=1, seed=3)


def test_pcmci_retains_only_significant_directed_lag_one_parents_and_binds_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    pcmci = pytest.importorskip("tigramite.pcmci")
    graph = np.full((3, 3, 2), "", dtype="<U3")
    p_values = np.full(graph.shape, 0.001)
    statistics = np.full(graph.shape, -0.5)
    graph[0, 1, 1] = graph[1, 2, 1] = graph[0, 2, 0] = graph[2, 2, 1] = "-->"
    graph[2, 0, 1] = "x->"
    p_values[1, 2, 1] = 0.2
    calls = []

    def estimate(self, **kwargs):
        calls.append(kwargs)
        return {"graph": graph, "p_matrix": p_values, "val_matrix": statistics}

    monkeypatch.setattr(pcmci.PCMCI, "run_pcmciplus", estimate)
    histories = np.random.default_rng(42).normal(size=(1, 15, 3))
    def read(data):
        return support.collect_supports(
            data, [Window(0, 15)], {"pcmci": ConnectivityConfig(name="pcmci")}, 10, tmp_path, "id",
        )

    votes, unavailable = read(histories)
    assert np.argwhere(votes["pcmci"]).tolist() == [[0, 0, 1]]
    assert "conventional_cgc" in unavailable
    assert "pcmci" not in unavailable
    np.testing.assert_array_equal(votes["pcmci"], read(histories)[0]["pcmci"])
    assert calls == [{"tau_min": 1, "tau_max": 1, "pc_alpha": 0.05}]

    evidence = json.loads((tmp_path / "pcmci.json").read_text())
    assert evidence["native_diagnostics"]["windows"][0]["val_matrix"][0][1][1] == -0.5
    assert evidence["native_diagnostics"]["windows"][0]["graph"][2][0][1] == "x->"
    estimator = ConnectivityFactory(ConnectivityConfig(name="pcmci"))
    signed = estimator.estimate(histories[0])
    assert calls == [{"tau_min": 1, "tau_max": 1, "pc_alpha": 0.05}] * 2
    assert signed[0, 1] == signed[2, 0] == -0.5
    assert signed[1, 2] == 0.0
    assert not np.diag(signed).any()
    votes, failures = read(histories + 1)
    assert not votes
    assert "another study" in failures["pcmci"]


def test_pcmci_preserves_two_positive_lags_and_matches_first_tested_sample(tmp_path, monkeypatch):
    pcmci = pytest.importorskip("tigramite.pcmci")
    graph = np.full((2, 2, 3), "", dtype="<U3")
    graph[0, 1, 0] = graph[0, 1, 1] = graph[1, 0, 2] = graph[1, 1, 2] = "-->"
    probabilities = np.where(graph == "-->", 0.01, 1.0)
    statistics = np.where(graph == "-->", -0.5, 0.0)
    calls = []

    def estimate(self, **kwargs):
        np.testing.assert_array_equal(self.dataframe.reference_points, np.arange(5, 16))
        assert kwargs["tau_min"] == 1 and kwargs["tau_max"] == 2
        # Tigramite's native 2*tau_max cutoff is four. Reference points align it to five.
        array, *_ = self.dataframe.construct_array([(0, -2)], [(1, 0)], [], tau_max=2)
        assert array.shape[-1] == 11
        calls.append(kwargs)
        return {"graph": graph, "p_matrix": probabilities, "val_matrix": statistics}

    monkeypatch.setattr(pcmci.PCMCI, "run_pcmciplus", estimate)
    config = ConnectivityConfig(name="pcmci", max_lag=2, extra={"tau_min": 1, "min_reference_sample": 5})
    histories = np.random.default_rng(42).normal(size=(1, 16, 2))
    windows = [Window(0, 16)]
    evidence = tmp_path / "pcmci.json"
    votes = discover_pcmci_transition_supports(histories, windows, config, evidence, "same")
    np.testing.assert_array_equal(
        votes, discover_pcmci_transition_supports(histories, windows, config, evidence, "same"),
    )
    series = ConnectivityFactory(config).run(WindowedSegments(
        segments=histories, windows=windows, behavior_per_window={}, n_neurons=2, fps=10,
    ))
    assert len(calls) == 2
    assert np.argwhere(votes).tolist() == [[0, 0, 0, 1], [0, 1, 1, 0]]
    np.testing.assert_array_equal(series.lagged_matrices, -0.5 * votes)


def test_failed_conventional_backend_stays_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def discover(histories, windows, method, fps, evidence, signature):
        if method.name == "conventional_cgc":
            raise FileNotFoundError("missing pinned conventional runtime")
        return np.zeros((1, 2, 2), dtype=bool)

    monkeypatch.setattr(support, "discover_transition_supports", discover)
    methods = {name: ConnectivityConfig(name=name) for name in ("conventional_cgc", "fast_cgc")}
    votes, unavailable = support.collect_supports(
        np.zeros((1, 15, 2)), [Window(0, 15)], methods, 10, tmp_path, "id",
    )
    assert set(votes) == {"fast_cgc"}
    assert unavailable["conventional_cgc"] == "FileNotFoundError: missing pinned conventional runtime"

