import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from effectome.workflows.resume import content_fingerprint
from synthetic import behavior_rollout_csl as replay
from synthetic import csl_notebook_workflow as workflow


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    config = Path(__file__).resolve().parents[1] / "conf/behavior_rollout_pipeline"
    destination = tmp_path / "conf/behavior_rollout_pipeline"
    destination.mkdir(parents=True)
    for name in ("support.yaml", "csl_robustness.yaml"):
        shutil.copyfile(config / name, destination / name)
    return tmp_path


@pytest.fixture
def plan(repo: Path) -> workflow.CslNotebookRun:
    return workflow.configure_csl_notebook(repo, profile="smoke", run_id="csl-01")


@pytest.fixture
def checked_runtimes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workflow, "_application", lambda: {"python": "3.14"})
    monkeypatch.setattr(workflow, "_conventional", lambda _: {"conventional_cgc": {}})


def _write_source(plan: workflow.CslNotebookRun, count: int) -> None:
    payload = {
        "profile": "smoke",
        "generator": asdict(replay.GENERATOR),
        "history": replay.HISTORY,
        "stride": replay.STRIDE,
        "partitions": {"readout_stop": replay.READOUT_TRIALS, "training_stop": replay.POOLED_STOP},
        "effect_floor": replay.ACTIVE_FLOOR,
        "settings": {"seed_start": 90999, "seed_count": 1, "shuffled_masks": 2, "rollouts": 32},
        "scenarios": replay.TRANSITION_SCENARIOS,
    }
    plan.source_root.mkdir(parents=True, exist_ok=True)
    protocol = {"signature": content_fingerprint(payload), **payload}
    (plan.source_root / "support-protocol.json").write_text(json.dumps(protocol))
    for scenario in replay.TRANSITION_SCENARIOS[:count]:
        folder = plan.source_root / "cases" / f"{scenario}-90999"
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("support-case.json", "encoder.json", "native-training.json"):
            (folder / name).write_text("{}")


def test_configure_resolves_profile_and_portable_source_override(repo: Path) -> None:
    plan = workflow.configure_csl_notebook(
        repo, profile="retrospective", run_id="comparison", source_root=Path("backup/support"),
    )
    assert plan.source_profile == "confirmation"
    assert plan.source_root == repo / "backup/support"
    assert plan.run_root == repo / "outputs/effectome-rollout-csl/retrospective/comparison"
    with pytest.raises(ValueError, match="single directory"):
        workflow.configure_csl_notebook(repo, profile="retrospective", run_id="../comparison")
    with pytest.raises(ValueError, match="Choose PROFILE"):
        workflow.configure_csl_notebook(repo, profile="wrong", run_id="csl-01")


def test_preflight_validates_archive_and_skips_unneeded_encoder(
    plan: workflow.CslNotebookRun, checked_runtimes: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_source(plan, 3)

    def unexpected_probe() -> dict:
        raise AssertionError("a complete source panel should not probe the encoder")

    monkeypatch.setattr(workflow, "behavior_runtime_info", unexpected_probe)
    result = workflow.preflight_csl_notebook(plan)
    assert result["source_complete"] is True
    assert result["completed_source_cases"] == result["expected_source_cases"] == 3
    assert result["source_signature"]
    assert result["behavior_encoder"]["required"] is False
    assert result["behavior_encoder"]["available"] is None

    protocol = plan.source_root / "support-protocol.json"
    protocol.write_text(protocol.read_text().replace('"rollouts": 32', '"rollouts": 5'))
    with pytest.raises(ValueError, match="Invalid source protocol.*fresh source directory"):
        workflow.preflight_csl_notebook(plan)


def test_preflight_reports_partial_archive_and_missing_encoder(
    plan: workflow.CslNotebookRun, checked_runtimes: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_source(plan, 1)

    def missing_encoder() -> dict:
        raise FileNotFoundError("missing encoder runtime")

    monkeypatch.setattr(workflow, "behavior_runtime_info", missing_encoder)
    result = workflow.preflight_csl_notebook(plan)
    assert result["source_complete"] is False
    assert result["completed_source_cases"] == 1
    assert len(result["missing_source_cases"]) == 2
    assert result["behavior_encoder"]["required"] is True
    assert result["behavior_encoder"]["available"] is False
    assert result["behavior_encoder"]["error"] == "missing encoder runtime"
    with pytest.raises(RuntimeError, match="complete SOURCE_ROOT or enable BUILD_MISSING_SOURCE"):
        workflow.run_csl_notebook(plan, build_missing_source=False)


@pytest.mark.parametrize("initial_count", [0, 3])
def test_run_prepares_only_missing_sources_before_replay(
    initial_count: int,
    plan: workflow.CslNotebookRun,
    checked_runtimes: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if initial_count:
        _write_source(plan, initial_count)
    monkeypatch.setattr(workflow, "behavior_runtime_info", lambda: {"python_version": "3.12"})
    observed = []
    report = {"execution_complete": True, "completed_cases": 3}

    def stream(command: list[str], repo: Path, log_path: Path) -> None:
        observed.append(command)
        assert repo == plan.repo
        assert log_path == plan.run_root / "run.log"
        if command[3] == "synthetic.behavior_rollout_support":
            assert command[-2:] == ["--output-root", str(plan.source_root)]
            _write_source(plan, 3)
        else:
            assert command[-4:] == [
                "--source-root", str(plan.source_root), "--output-root", str(plan.run_root),
            ]
            (plan.run_root / replay.REPORT).write_text(json.dumps(report))

    monkeypatch.setattr(workflow, "_stream_command", stream)
    assert workflow.run_csl_notebook(plan, workers=4) == report
    expected = ["synthetic.behavior_rollout_csl"]
    if not initial_count:
        expected.insert(0, "synthetic.behavior_rollout_support")
    assert [command[3] for command in observed] == expected
    assert all(command[command.index("--workers") + 1] == "4" for command in observed)


def test_run_preserves_incompatible_partial_source(
    plan: workflow.CslNotebookRun, checked_runtimes: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_source(plan, 1)
    protocol = plan.source_root / "support-protocol.json"
    original = protocol.read_bytes()
    monkeypatch.setattr(workflow, "behavior_runtime_info", lambda: {})

    def failing_child(command: list[str], _repo: Path, _log_path: Path) -> None:
        assert command[3] == "synthetic.behavior_rollout_support"
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(workflow, "_stream_command", failing_child)
    with pytest.raises(RuntimeError, match="complete copy or a fresh directory"):
        workflow.run_csl_notebook(plan)
    assert protocol.read_bytes() == original


def test_stream_writes_stdout_and_stderr_to_log(repo: Path, capsys: pytest.CaptureFixture) -> None:
    log = repo / "run.log"
    command = [sys.executable, "-u", "-c", "import sys; print('progress'); print('warning', file=sys.stderr)"]
    workflow._stream_command(command, repo, log)
    assert capsys.readouterr().out == "progress\nwarning\n"
    assert log.read_text().endswith("progress\nwarning\n")
