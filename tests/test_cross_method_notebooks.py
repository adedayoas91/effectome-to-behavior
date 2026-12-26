"""Canonical recording notebooks share one raw-owned reference and preserve old results."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from effectome.connectivity import ConnectivityConfig
from effectome.data_module import WindowConfig
from effectome.experiments.transition_examples import TransitionExampleConfig, make_transition_example
from effectome.utils.io import save_artifact
from effectome.workflows.cross_method import CrossMethodConfig, load_cross_method_profile
from notebooks import _shared as shared_module
from notebooks import _v2a_rollout as rollout
from notebooks._build_notebooks import SHARED_TRANSITION_NOTICE_MARKER, migrate_shared_transition_notices
from notebooks._build_v2a_rollout import write_v2a_rollout
from notebooks._shared import _complete_history_ranges, make_run, run_shared_transition_comparison
from notebooks._v2a_connectivity import compare_v2a_connectivity


def test_v2a_recordings_have_canonical_entrypoint_and_each_stage_points_to_it():
    root = Path(__file__).resolve().parents[1] / "notebooks" / "v2a_rsns"
    notebook_names = [
        "00_data_and_timing.ipynb", "01_fit_and_forecast.ipynb", "02_compare_connectivity.ipynb",
    ]
    assert sorted(path.name for path in root.glob("*.ipynb")) == notebook_names
    expected_calls = ("prepare_v2a(", "fit_v2a(", "saved_v2a_fits(")
    for path, call in zip(notebook_names, expected_calls, strict=True):
        source = json.loads((root / path).read_text())["cells"]
        code = "\n".join("".join(cell["source"]) for cell in source if cell["cell_type"] == "code")
        assert 'RUN_ID = "v2a-csl-01"' in code and call in code
        assert sum(name in code for name in expected_calls) == 1
        if path == notebook_names[0]:
            assert "CSL_METHODS = None" in code and "method_names=CSL_METHODS" in code
        if path == notebook_names[1]:
            assert "WORKERS = 10" in code and "workers=WORKERS" in code
    for recording in (
        root / "220119_F2_run11",
        root / "220127_F4_run2",
    ):
        canonical = recording / "09_cross_method/shared_transitions.ipynb"
        redirect = json.loads(canonical.read_text())["cells"]
        assert all(cell["cell_type"] == "markdown" for cell in redirect)
        destinations = re.findall(r"\]\(([^)]+)\)", "".join(redirect[0]["source"]))
        assert [(canonical.parent / path).resolve() for path in destinations] == [
            root / path for path in notebook_names
        ]
        for path in recording.rglob("*.ipynb"):
            if path != canonical:
                assert SHARED_TRANSITION_NOTICE_MARKER in path.read_text(), path


def test_numbered_v2a_runs_reopen_saved_fits_for_review(tmp_path, monkeypatch):
    repo = tmp_path / "project"
    recording_id = rollout.RECORDING_IDS[0]
    conf = repo / "conf"
    (conf / "data").mkdir(parents=True)
    (conf / "windowing").mkdir()
    (conf / "data" / f"{recording_id}.yaml").write_text(
        f"name: v2a_rsns\ndataset_id: v2a-rsns\nrecording_id: {recording_id}\npath: raw.dat\n"
    )
    (conf / "windowing" / "v2a_csl.yaml").write_text(
        "mode: temporal\nhistory_length: 48\ntarget_length: 8\nstride: 16\nrespect_boundaries: true\n"
    )
    (repo / "raw.dat").touch()
    recording = make_transition_example(TransitionExampleConfig(n_samples=640))
    recording.behavior["continuous"] = np.ones(640)
    monkeypatch.setattr(shared_module, "get_loader", lambda _name: lambda _cfg: recording)
    monkeypatch.setattr(
        rollout, "load_cross_method_profile",
        lambda *_args, **_kwargs: (
            CrossMethodConfig(n_dims=2), {"partial": ConnectivityConfig(name="correlation", partial=True)}
        ),
    )
    notebook_dir = tmp_path / "notebooks"
    write_v2a_rollout(notebook_dir)
    assert all(
        c["execution_count"] is None and not c["outputs"]
        for path in notebook_dir.glob("*.ipynb")
        for c in json.loads(path.read_text())["cells"]
        if c["cell_type"] == "code"
    )
    run_id = "v2a-csl-01"
    with pytest.raises(FileNotFoundError, match="preflight"):
        rollout.fit_v2a(repo, run_id)
    inputs = rollout.prepare_v2a(repo, run_id, recording_ids=(recording_id,))
    assert inputs[0]["Candidate windows"] > 0
    with pytest.raises(FileNotFoundError, match="cross_method_comparison"):
        list(rollout.saved_v2a_fits(repo, run_id))
    results = rollout.fit_v2a(repo, run_id)
    assert results[0]["Status"] == "available"
    run = make_run(repo / "outputs" / "analysis" / "v2a-rsns" / recording_id, run_id, "cross-method")
    record_path = run.run_dir / "stages" / "cross_method_comparison" / "status.json"
    fitted_record = record_path.read_bytes()

    def unexpected_fit(*args, **kwargs):
        pytest.fail("A fit was triggered by notebook 02")

    monkeypatch.setattr(rollout, "run_shared_transition_comparison", unexpected_fit)
    monkeypatch.setattr(shared_module, "PROJECT_ROOT", repo)
    review = json.loads((notebook_dir / "02_compare_connectivity.ipynb").read_text())
    namespace = {}
    for cell in [cell for cell in review["cells"] if cell["cell_type"] == "code"][1:]:
        exec("".join(cell["source"]), namespace)
    plt.close("all")
    assert record_path.read_bytes() == fitted_record
    assert (run.run_dir / "reports" / "connectivity-event-0.png").stat().st_size > 0
    assert (run.run_dir / "reports" / "neuron_group_contributions.csv").is_file()


def test_scope_migration_preserves_code_metadata_and_stored_error_outputs(tmp_path):
    path = tmp_path / "05_manifolds/cgc.ipynb"
    path.parent.mkdir()
    payload = {
        "metadata": {"language_info": {"version": "3.14.7"}},
        "cells": [
            {"cell_type": "markdown", "source": ["# Historical analysis\n"], "metadata": {}},
            {
                "cell_type": "code",
                "source": ["x=1\n"],
                "execution_count": 1,
                "metadata": {"user": True},
                "outputs": [
                    {"output_type": "error", "ename": "Example", "evalue": "stored", "traceback": []}
                ],
            },
        ],
    }
    path.write_text(json.dumps(payload))
    assert migrate_shared_transition_notices(tmp_path) == [path]
    updated = json.loads(path.read_text())
    assert updated["metadata"] == payload["metadata"]
    assert updated["cells"][1] == payload["cells"][1]
    assert migrate_shared_transition_notices(tmp_path) == []


def test_canonical_helper_rebuilds_raw_windows_and_tracks_cache_settings(tmp_path):
    raw = make_transition_example(TransitionExampleConfig(n_samples=640))
    path = save_artifact(raw, tmp_path / "raw.pkl")
    run = make_run(tmp_path / "output", "shared", "cross-method")
    config = CrossMethodConfig(n_dims=2)
    window = WindowConfig(
        mode="temporal", history_length=48, target_length=8, stride=16, standardize_per_window=True
    )
    methods = {"partial": ConnectivityConfig(name="correlation", partial=True)}
    first = run_shared_transition_comparison(
        run, raw_recording_path=path, window_cfg=window, comparison_cfg=config, method_configs=methods
    )
    second = run_shared_transition_comparison(
        run, raw_recording_path=path, window_cfg=window, comparison_cfg=config, method_configs=methods
    )
    assert run.last_record.reused
    np.testing.assert_array_equal(first["reference"]["state_centers"], second["reference"]["state_centers"])
    third = run_shared_transition_comparison(
        run,
        raw_recording_path=path,
        window_cfg=window,
        comparison_cfg=replace(config, n_manifold_states=2),
        method_configs=methods,
    )
    assert not run.last_record.reused
    assert len(third["reference"]["state_centers"]) == 2


def test_v2a_native_profile_and_complete_ranges():
    _, models = load_cross_method_profile("v2a_csl")
    assert tuple(models) == (
        "conventional_cgc", "conventional_cgc_star", "fast_cgc", "fast_cgc_star", "pcmci",
    )
    assert all(model.max_lag == 2 for model in models.values())
    assert all(model.extra["n_pasts"] == 5 for name, model in models.items() if name != "pcmci")
    assert models["pcmci"].extra == {"tau_min": 1, "min_reference_sample": 5}
    _, same_models = load_cross_method_profile("empirical_csl")
    assert same_models == models
    raw = make_transition_example(TransitionExampleConfig(n_samples=640))
    raw.traces[0, 100] = np.nan
    raw.metadata["gap_intervals"] = [(220, 223)]
    raw.metadata["bad_frame_intervals"] = [(325, 326)]
    raw.metadata["valid_ranges"] = [(45, 150), (150, 600)]
    contiguous = _complete_history_ranges(raw)
    assert contiguous.metadata["valid_ranges"] == [(45, 100), (101, 150), (150, 220), (223, 325), (326, 600)]
    assert raw.metadata["valid_ranges"] == [(45, 150), (150, 600)]
    assert contiguous.traces is raw.traces and contiguous.time is raw.time


@pytest.mark.parametrize("selection", [(), ("fast_cgc", "fast_cgc"), ("correlation_partial",)])
def test_empirical_csl_rejects_empty_duplicate_and_undeclared_methods(selection):
    with pytest.raises(ValueError, match="CSL_METHODS"):
        load_cross_method_profile("empirical_csl", method_names=selection)


def test_v2a_comparison_uses_one_origin_and_reports_unavailable_lanes(tmp_path):
    raw = make_transition_example(TransitionExampleConfig(n_samples=640))
    raw.traces[0, 100] = np.nan
    report = run_shared_transition_comparison(
        make_run(tmp_path / "output", "shared", "cross-method"),
        raw_recording_path=save_artifact(raw, tmp_path / "raw.pkl"),
        window_cfg=WindowConfig(mode="temporal", history_length=48, target_length=8, stride=16),
        comparison_cfg=CrossMethodConfig(n_dims=2),
        method_configs={"partial": ConnectivityConfig(name="correlation", partial=True)},
        retain_graphs=True,
        complete_histories=True,
    )
    report["methods"]["fast_cgc"] = {"status": "unavailable", "reason": "Fit failed"}
    figure, rows = compare_v2a_connectivity(report, evaluation_event=0, focus_roi=report["neuron_ids"][0])
    try:
        prediction = report["methods"]["partial"]["prediction"]
        assert rows[0]["Held-out log-loss gain"] == prediction["log_loss_gain"]
        assert rows[1] == {"Method": "fastC-GC", "Status": "Fit failed"}
        event = report["events"]["evaluation_rows"][0]
        origin = report["events"]["origins"][event]
        expected = report["methods"]["partial"]["graph_matrices"][origin] != 0
        np.fill_diagonal(expected, False)
        np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), expected)
    finally:
        plt.close(figure)
