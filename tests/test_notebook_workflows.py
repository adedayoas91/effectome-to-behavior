"""Smoke tests for flattened, CSL-first resumable notebook helpers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

import notebooks._shared as shared
from effectome.community import CommunityConfig
from effectome.connectivity import ConnectivityConfig
from effectome.data_module import PreprocessConfig, WindowConfig
from effectome.data_module.schema import WindowedSegments
from effectome.dynamics import GraphStateConfig, ProbabilisticStateConfig, TransitionConfig
from effectome.manifold import ManifoldConfig
from effectome.utils.io import save_artifact
from notebooks import _build_celegans_rollout, _build_notebooks
from notebooks._build_notebooks import (
    DatasetSpec,
    datasetize_cells,
    notebook_attribution,
    notebook_preprocessing,
)
from notebooks._shared import (
    make_run,
    run_bundle_net_reference_preprocessing,
    run_community,
    run_connectivity,
    run_graph_states_and_transitions,
    run_preprocessing,
    run_probabilistic_states,
)

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
WORM_ROLLOUT = NOTEBOOKS / "c_elegans"
WORM_LONG_DISCOVERY = WORM_ROLLOUT / "00_compare_all_five_estimators.ipynb"
WORM_VISUALIZATION = WORM_ROLLOUT / "11_visualization" / "manifold_trajectory_3d.ipynb"
V2A_ROLLOUT = NOTEBOOKS / "v2a_rsns"
STANDALONE_NOTEBOOKS = (
    NOTEBOOKS.parent / "synthetic" / "10_validation" / "state_calibration.ipynb",
    WORM_VISUALIZATION,
)
LEGACY_WORM_SPEC = DatasetSpec(
    slug="c_elegans",
    label="C. elegans",
    config_name="c_elegans",
    relative_directory=Path("c_elegans"),
    dataset_id="bundle-net-c-elegans",
    recording_id="bundle-net-worm-0",
    behavior_keys=("motif",),
    primary_behavior="motif",
    endpoint_type="categorical",
    feature_sensitivity_endpoint="manifold",
    bundle_net_reference=True,
)


def _subset_windows(windows, n_windows: int = 6) -> WindowedSegments:
    return WindowedSegments(
        segments=np.asarray(windows.segments[:n_windows]),
        windows=list(windows.windows[:n_windows]),
        behavior_per_window={
            key: np.asarray(values[:n_windows]) for key, values in windows.behavior_per_window.items()
        },
        n_neurons=windows.n_neurons,
        fps=windows.fps,
        metadata=dict(windows.metadata),
        anchors=list(windows.anchors[:n_windows]),
        provenance=windows.provenance,
    )


@pytest.fixture(scope="module")
def legacy_v2a_templates(tmp_path_factory):
    root = tmp_path_factory.mktemp("legacy-notebook-templates")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(_build_notebooks, "ROOT", root)
        _build_notebooks.main()
    return root / "v2a_rsns"


def test_worm_rollout_has_three_ordered_notebooks_using_one_run(tmp_path, monkeypatch):
    expected_workflow = {
        "00_data_and_timing.ipynb": "method_names=CSL_METHODS",
        "01_fit_and_forecast.ipynb": "run_forecasts(REPO, OUTPUT_ROOT, workers=WORKERS)",
        "02_score_and_disconnections.ipynb": "summarize(REPO, OUTPUT_ROOT, disconnect_rois=DISCONNECT_ROIS)",
    }
    paths = [WORM_ROLLOUT / name for name in expected_workflow]
    assert sorted(WORM_ROLLOUT.rglob("*.ipynb")) == sorted([*paths, WORM_LONG_DISCOVERY, WORM_VISUALIZATION])
    assert sorted(
        path.name for path in WORM_ROLLOUT.iterdir() if path.is_dir() and not path.name.startswith(".")
    ) == ["10_validation", "11_visualization"]
    monkeypatch.setattr(_build_celegans_rollout, "ROOT", tmp_path)
    _build_celegans_rollout.main()
    for path in paths:
        payload = json.loads((tmp_path / path.name).read_text(encoding="utf-8"))
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert [cell["source"] for cell in saved["cells"]] == [cell["source"] for cell in payload["cells"]]
        cells = [cell for cell in payload["cells"] if cell["cell_type"] == "code"]
        assert all(cell["execution_count"] is None and cell["outputs"] == [] for cell in cells)
        code = "\n".join("".join(cell["source"]) for cell in cells)
        assert 'RUN_ID = "motif-csl-01"' in code
        assert 'OUTPUT_ROOT = REPO / "outputs" / "celegans-rollout" / RUN_ID' in code
        assert expected_workflow[path.name] in code
        if path.name == "01_fit_and_forecast.ipynb":
            assert "WORKERS = 10" in code
        assert "from effectome.workflows.celegans_rollout import" in code
    assert "WORM_INDICES = (0, 1, 2, 3, 4)" in paths[0].read_text(encoding="utf-8")
    assert "CSL_METHODS = None" in paths[0].read_text(encoding="utf-8")


def test_long_worm_discovery_notebook_uses_a_separate_run_and_scoped_timing(tmp_path, monkeypatch):
    name = "00_compare_all_five_estimators.ipynb"
    _build_celegans_rollout.write_long_discovery_notebook(tmp_path)
    expected = json.loads((tmp_path / name).read_text(encoding="utf-8"))
    assert expected == json.loads(WORM_LONG_DISCOVERY.read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in expected["cells"] if cell["cell_type"] == "code"]
    assert 'RUN_ID = "motif-csl-long-01"' in code[1]
    assert 'logging.StreamHandler(sys.stdout)' in code[4]
    assert 'with tqdm(total=len(WORM_INDICES) * len(METHOD_LABELS)' in code[4]
    assert 'run_forecasts(REPO, OUTPUT_ROOT, workers=WORKERS, on_fit=on_fit)' in code[4]
    key = "EFFECTOME_CELEGANS_DISCOVERY_SECONDS"
    monkeypatch.delenv(key, raising=False)
    namespace = {}
    exec(code[2], namespace)
    config = NOTEBOOKS.parent / "conf/behavior_rollout_pipeline/celegans.yaml"
    with namespace["long_discovery"]():
        assert OmegaConf.load(config).timing.discovery_seconds == 295.0
    assert key not in os.environ
    assert OmegaConf.load(config).timing.discovery_seconds == 102.4


def test_long_worm_discovery_fit_cell_displays_logs_and_progress(tmp_path, capsys):
    import logging

    payload = json.loads(WORM_LONG_DISCOVERY.read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in payload["cells"] if cell["cell_type"] == "code"]
    namespace = {"sys": sys}
    exec(code[2], namespace)

    class Progress:
        def __init__(self):
            self.count = 0
            self.total = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def update(self):
            self.count += 1

        def set_postfix(self, **_kwargs):
            pass

    progress = Progress()
    methods = {"fast_cgc": "fastC-GC", "pcmci": "PCMCI+"}

    def fake_run_forecasts(_repo, _output_root, *, workers, on_fit):
        assert workers == 2
        rows = []
        for method in methods:
            logging.getLogger("effectome.workflows.celegans_rollout").info("Worm 0 fitting %s", method)
            row = {"worm_index": 0, "method": method, "status": "available"}
            on_fit(row)
            rows.append(row)
        return rows

    namespace.update({
        "REPO": tmp_path,
        "OUTPUT_ROOT": tmp_path / "run",
        "WORM_INDICES": (0,),
        "METHOD_LABELS": methods,
        "WORKERS": 2,
        "run_forecasts": fake_run_forecasts,
        "tqdm": lambda *, total, **_kwargs: setattr(progress, "total", total) or progress,
        "display": lambda _value: None,
    })
    logger = logging.getLogger("effectome.workflows.celegans_rollout")
    previous_level, previous_propagate, previous_handlers = logger.level, logger.propagate, logger.handlers[:]
    exec(code[4], namespace)

    assert progress.total == progress.count == 2
    assert "Worm 0 fitting fast_cgc" in capsys.readouterr().out
    assert (logger.level, logger.propagate, logger.handlers) == (
        previous_level, previous_propagate, previous_handlers,
    )


def test_standalone_notebooks_bootstrap_repository_imports():
    for path in STANDALONE_NOTEBOOKS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        first_code_cell = next(
            cell for cell in payload["cells"] if cell["cell_type"] == "code"
        )
        source = "".join(first_code_cell["source"])

        assert "_REPOSITORY_ROOT = next(" in source, path
        assert 'str(_REPOSITORY_ROOT / "src")' in source, path
        assert "str(_REPOSITORY_ROOT)" in source, path


def test_standalone_notebooks_explain_live_and_resumed_progress():
    for path in STANDALONE_NOTEBOOKS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        markdown = "\n".join(
            "".join(cell["source"])
            for cell in payload["cells"]
            if cell["cell_type"] == "markdown"
        )
        assert "iterative stages also display live progress bars" in markdown, path
        assert "Reused, failed, running, and missing checkpoints are reported explicitly" in markdown, path


def test_standalone_notebooks_print_resume_header():
    for path in STANDALONE_NOTEBOOKS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        code = "\n".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"]
            if cell.get("cell_type") == "code"
        )
        assert "print_notebook_header" in code, path
        assert "expected_stages=" in code, path
        assert "force=" in code, path


def test_notebook_setup_imports_from_nested_directories():
    paths = [
        *sorted(V2A_ROLLOUT.glob("*.ipynb")),
        *sorted(WORM_ROLLOUT.glob("*.ipynb")),
    ]

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        code_cells = [cell for cell in payload["cells"] if cell["cell_type"] == "code"]
        setup_source = "\n".join("".join(cell["source"]) for cell in code_cells[:2])
        if path.parent == V2A_ROLLOUT:
            setup_source = setup_source.split("RUN_ID =", 1)[0]

        completed = subprocess.run(
            [sys.executable, "-I", "-c", setup_source],
            cwd=path.parent,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )

        assert completed.returncode == 0, f"{path}:\n{completed.stderr}"


def test_legacy_preprocess_templates_use_configured_output_ids(legacy_v2a_templates):
    expectations = {
        legacy_v2a_templates / "220119_F2_run11" / "00_preprocessing" / "preprocess.ipynb": (
            'DATASET_OUTPUT_ID = "v2a-rsns"',
            'RECORDING_ID = "220119_F2_run11"',
            'EXPECTED_BEHAVIOR_KEYS = ["continuous"]',
        ),
        legacy_v2a_templates / "220127_F4_run2" / "00_preprocessing" / "preprocess.ipynb": (
            'DATASET_OUTPUT_ID = "v2a-rsns"',
            'RECORDING_ID = "220127_F4_run2"',
            'EXPECTED_BEHAVIOR_KEYS = ["continuous"]',
        ),
    }

    for path, snippets in expectations.items():
        notebook = json.loads(path.read_text(encoding="utf-8"))
        text = "\n".join(
            "".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        for snippet in snippets:
            assert snippet in text, f"{path.name} missing {snippet}"
        assert (
            'WINDOW_CONFIG_PATH = PROJECT_ROOT / "conf" / "windowing" '
            '/ "primary_physical.yaml"'
        ) in text
        assert "WINDOW_CFG = WindowConfig(**WINDOWING_CFG)" in text


def test_legacy_worm_preprocessing_template_keeps_retrospective_reference():
    c_elegans_text = "\n".join(
        "".join(cell["source"])
        for cell in notebook_preprocessing(LEGACY_WORM_SPEC)
        if cell["cell_type"] == "code"
    )
    assert "run_bundle_net_reference_preprocessing" in c_elegans_text
    assert "bundle_net_reference_recording" in c_elegans_text
    assert "bundle_net_training_pairs" in c_elegans_text
    assert "BUNDLE_NET_EXCLUDE_NEURONS" in c_elegans_text
    assert "BUNDLE_NET_EXCLUDE_NAME_SOURCE" in c_elegans_text
    assert 'DATA_CFG["exclude_neuron_names"]' in c_elegans_text
    assert 'DATA_CFG["exclude_neuron_name_source"]' in c_elegans_text
    assert 'DATA_CFG["bundle_net_reference"]["exclude_neuron_names"]' not in c_elegans_text
    assert "source -> {recording.n_neurons} analysis" in c_elegans_text


def test_legacy_worm_counterfactual_template_targets_manifold():
    cells = datasetize_cells(notebook_attribution("cgc", "fastC-GC"), LEGACY_WORM_SPEC)
    text = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    assert 'BEHAVIOR_KEY = "motif"' in text
    assert 'endpoint="manifold"' in text


def test_legacy_counterfactual_templates_label_feature_sensitivity_claim_boundary(legacy_v2a_templates):
    paths = sorted(legacy_v2a_templates.rglob("07_counterfactuals/*.ipynb"))
    assert paths

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        markdown = "\n".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"]
            if cell.get("cell_type") == "markdown"
        )
        code = "\n".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"]
            if cell.get("cell_type") == "code"
        )
        assert "predictor-feature sensitivity only" in markdown, path
        assert "does not identify a biological intervention" in markdown, path
        assert "run_feature_sensitivity" in code, path
        assert "run_counterfactual_perturbation" not in code, path
        assert "biological_intervention_identified" in code, path


def test_legacy_v2a_manifold_templates_load_supported_pca_profile(legacy_v2a_templates):
    root = legacy_v2a_templates / "220119_F2_run11" / "05_manifolds"
    for method in ("cgc", "cgc_star", "correlation_partial"):
        payload = json.loads((root / f"{method}.ipynb").read_text(encoding="utf-8"))
        text = "\n".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"]
            if cell.get("cell_type") == "code"
        )
        assert 'MANIFOLD_CONFIG_NAME = "classical"' in text
        assert 'MANIFOLD_BEHAVIOR_KEY = "continuous"' in text
        assert "OmegaConf.load(MANIFOLD_CONFIG_PATH)" in text


def test_bunddle_notebook_manifold_uses_target_window_indexing(
    monkeypatch, tmp_path, synthetic_recording, windows
):
    target_length = 15
    connectivity = SimpleNamespace(
        anchors=[],
        n_windows=2,
        window_starts=np.array(
            [0, synthetic_recording.n_timepoints - 80],
            dtype=np.int64,
        ),
        provenance=windows.provenance,
    )

    class FakeBunddleEmbedder:
        def fit(self, neural, _behavior, *, progress_callback=None):
            del neural, progress_callback
            return self

        def transform(self, neural):
            return np.zeros(
                (neural.shape[0] - target_length + 1, 3),
                dtype=np.float32,
            )

        def transform_targets(self, _neural, target_slices, _behavior):
            return np.zeros((len(target_slices), 3), dtype=np.float32)

        def save(self, path):
            return path

    class ImmediateRun:
        run_id = "reference"
        run_dir = tmp_path

        def __init__(self, method):
            self.method = method

        def execute(self, _stage, compute, **_kwargs):
            return compute()

    monkeypatch.setattr(shared, "ManifoldFactory", lambda _cfg: FakeBunddleEmbedder())
    monkeypatch.setattr(shared, "_checkpoint_input", lambda *_args, **_kwargs: synthetic_recording)
    monkeypatch.setattr(
        shared,
        "require_stage",
        lambda _run, _stage: (connectivity, tmp_path / "connectivity.pkl"),
    )

    for method in ("cgc", "cgc_star", "correlation_partial"):
        artifact = shared.run_manifold(
            ImmediateRun(method),
            recording_path=tmp_path / "recording.pkl",
            manifold_cfg=ManifoldConfig(
                name="bunddle",
                n_dims=3,
                behavior_key="motif",
                target_length=target_length,
                target_seconds=None,
                cross_fit=False,
            ),
            linking_cfg={},
            history_length=80,
        )

        assert artifact.full_embedding.shape[0] == synthetic_recording.n_timepoints - 14
        assert artifact.metadata["full_embedding_indexing"] == "target_window_end"
        assert artifact.metadata["full_embedding_sample_offset"] == 14


def test_legacy_effectome_templates_load_connectivity_profiles(legacy_v2a_templates):
    root = legacy_v2a_templates / "220119_F2_run11" / "01_effectomes"
    expected = {
        "cgc": "cgc.yaml",
        "cgc_star": "cgc_star.yaml",
        "correlation_partial": "correlation.yaml",
        "sparse_var": "sparse_var.yaml",
        "windowed_sparse_var": "windowed_sparse_var.yaml",
        "switching_var": "switching_var.yaml",
        "tvvar_smooth": "tvvar_smooth.yaml",
        "tvvar_fused": "tvvar_fused.yaml",
    }
    for method, config_name in expected.items():
        payload = json.loads((root / f"{method}.ipynb").read_text(encoding="utf-8"))
        text = "\n".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"]
            if cell.get("cell_type") == "code"
        )
        markdown = "\n".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"]
            if cell.get("cell_type") == "markdown"
        )
        assert f'/ "{config_name}"' in text
        assert "ConnectivityConfig(**CONNECTIVITY_YAML)" in text
        if method in {"cgc", "cgc_star"}:
            assert "CHECKPOINT_CHUNK_SIZE = 16" in text
            assert "chunk_size=CHECKPOINT_CHUNK_SIZE" in text
            assert "`shared/windows` checkpoint must exist" in markdown


def test_attribution_helper_uses_window_aligned_behavior(monkeypatch, tmp_path):
    window_behavior = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    connectivity = SimpleNamespace(
        directed=True,
        behavior_per_window={"motif": window_behavior},
    )
    artifacts = {
        "outer_owned_features": SimpleNamespace(
            connectivity=connectivity, community=object(), manifold=object(),
            fit_indices=np.arange(3), evaluation_indices=np.arange(3, 5),
            fit_scope_id="outer-0",
        ),
    }
    paths = {name: tmp_path / f"{name}.pkl" for name in artifacts}
    observed: dict[str, np.ndarray] = {}

    class ImmediateRun:
        run_id = "reference"
        method = "cgc"
        run_dir = tmp_path

        def execute(self, _stage, compute, **_kwargs):
            return compute()

    monkeypatch.setattr(
        shared,
        "require_stage",
        lambda _run, stage: (artifacts[stage], paths[stage]),
    )
    monkeypatch.setattr(
        shared,
        "_checkpoint_input",
        lambda *_args, **_kwargs: SimpleNamespace(
            behavior={"motif": np.arange(100, dtype=np.int64)}
        ),
    )

    def capture(_series, _community, _manifold, behavior, _behavior_key, **_kwargs):
        observed["behavior"] = np.asarray(behavior)
        return "candidate-result"

    monkeypatch.setattr(shared, "qualify_candidate_drivers", capture)
    result = shared.run_candidate_drivers(
        ImmediateRun(),
        recording_path=tmp_path / "recording.pkl",
        behavior_key="motif",
        fit_indices=np.arange(3),
        evaluation_indices=np.arange(3, 5),
        fit_scope_id="outer-0",
    )

    assert result == "candidate-result"
    assert np.array_equal(observed["behavior"], window_behavior)


def test_legacy_method_templates_reference_shared_artifacts_under_dataset_output_root(legacy_v2a_templates):
    notebook = legacy_v2a_templates / "220119_F2_run11" / "01_effectomes" / "cgc.ipynb"
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    text = "\n".join(
        "".join(cell.get("source", [])) for cell in payload["cells"] if cell.get("cell_type") == "code"
    )

    assert 'OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "analysis" / DATASET_OUTPUT_ID / RECORDING_ID' in text
    assert 'WINDOWS_PATH = OUTPUT_ROOT / RUN_ID / "shared" / "stages" / "windows" / "artifact.pkl"' in text
    assert "ARTIFACT_ROOT" not in text


def test_preprocessing_notebook_helper_checkpoints_shared_inputs(tmp_path):
    run = make_run(tmp_path / "analysis" / "synthetic" / "recording-0", "reference", "shared")
    recording, prepared = run_preprocessing(
        run,
        data_cfg={
            "name": "synthetic",
            "dataset_id": "synthetic-test",
            "recording_id": "recording-0",
            "n_neurons": 5,
            "n_timepoints": 90,
            "n_states": 2,
            "regime_dwell": 30,
            "behavior_drivers": 2,
            "seed": 0,
        },
        preprocess_cfg=PreprocessConfig(),
        window_cfg=WindowConfig(
            length=30,
            history_length=30,
            target_length=5,
            stride=5,
            mode="temporal",
        ),
    )

    assert recording.identity.recording_id == "recording-0"
    assert prepared.n_windows == 13
    assert run.completed_stages() == ["raw_recording", "recording", "windows"]

    reference, pairs = run_bundle_net_reference_preprocessing(
        run,
        preprocess_cfg=PreprocessConfig(bundle_net_bandpass=True),
        target_length=15,
    )
    assert reference.metadata["preprocess_dependency"]["kind"] == "global_noncausal_iir"
    assert pairs.x_t.shape == (75, 15, 5)
    assert run.completed_stages() == [
        "bundle_net_reference_recording",
        "bundle_net_training_pairs",
        "raw_recording",
        "recording",
        "windows",
    ]


def test_notebook_helpers_run_resumable_method_lane(monkeypatch, tmp_path, windows):
    small = _subset_windows(windows, n_windows=6)
    windows_path = save_artifact(small, tmp_path / "artifacts" / "windows.pkl")
    run = make_run(tmp_path / "runs", "demo", "cgc")
    progress_events: list[tuple[int, int, bool]] = []

    class ProgressRecorder:
        def __init__(self, _description, _unit):
            pass

        def __call__(self, completed, total, reused=False):
            progress_events.append((completed, total, reused))

        def close(self):
            pass

    monkeypatch.setattr(shared, "_ProgressReporter", ProgressRecorder)

    connectivity_cfg = ConnectivityConfig(
        name="cgc",
        max_lag=1,
        extra={"support_test": "analytic", "n_perm": 0, "n_lags": 1, "seed": 0},
    )
    connectivity = run_connectivity(
        run,
        windows_path=windows_path,
        connectivity_cfg=connectivity_cfg,
        chunk_size=3,
    )
    resumed = run_connectivity(
        run,
        windows_path=windows_path,
        connectivity_cfg=connectivity_cfg,
        chunk_size=3,
    )
    assert connectivity.n_windows == 6
    assert resumed.n_windows == 6
    assert progress_events == [
        (3, 6, False),
        (6, 6, False),
        (3, 6, True),
        (6, 6, True),
    ]
    assert run.completed_stages() == [
        "connectivity",
        "connectivity.chunk-00000",
        "connectivity.chunk-00001",
        "windows_input",
    ]

    states, transitions = run_graph_states_and_transitions(
        run,
        graph_cfg=GraphStateConfig(n_states=2, metric="causal_kernel", select_k=False, seed=0),
        transition_cfg=TransitionConfig(n_null=8, seed=0),
    )
    probabilistic = run_probabilistic_states(
        run,
        probabilistic_cfg=ProbabilisticStateConfig(n_states=2, n_components=2, n_iter=10, seed=0),
    )
    community = run_community(
        run,
        community_cfg=CommunityConfig(
            name="temporal",
            resolution=1.0,
            symmetrize=False,
            use_absolute=False,
            seed=0,
            extra={"n_communities": 2, "temporal_penalty": 1.0, "n_runs": 2, "max_iter": 10},
        ),
    )

    assert states.labels.shape[0] == connectivity.n_windows
    assert transitions.transition_matrix.shape == (2, 2)
    assert probabilistic.labels.shape[0] == connectivity.n_windows
    assert community.labels.shape[0] == connectivity.n_windows
