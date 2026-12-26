"""Prepare, fit, and review the numbered V2a-RSN notebook run."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from effectome.connectivity import ConnectivityConfig
from effectome.connectivity._window_workers import connectivity_window_workers
from effectome.connectivity.native_gc import conventional_gc_runtime
from effectome.data_module import PreprocessConfig, WindowConfig
from effectome.workflows import ResumableRun
from effectome.workflows.cross_method import CrossMethodConfig, load_cross_method_profile
from notebooks._shared import (
    load_artifact_json,
    make_run,
    print_notebook_header,
    require_conventional_runtime,
    require_stage,
    run_preprocessing,
    run_shared_transition_comparison,
    stage_artifact_path,
    stage_status_path,
)

RECORDING_IDS = ("220119_F2_run11", "220127_F4_run2")
PROFILES = {"v2a_csl": "v2a_csl", "development": "primary_physical"}
DATASET_ID = "v2a-rsns"


@dataclass(frozen=True)
class V2aPreflight:
    recording_ids: tuple[str, ...]
    profile: str
    data_configs: dict[str, dict[str, Any]]
    windows: WindowConfig
    comparison: CrossMethodConfig
    methods: dict[str, ConnectivityConfig]
    groups: dict[str, dict[str, list[str]]]


def _setup_run(repo: Path, run_id: str) -> ResumableRun:
    return make_run(repo / "outputs" / DATASET_ID, run_id, "setup")


def _recording_run(repo: Path, run_id: str, recording_id: str, method: str) -> ResumableRun:
    return make_run(repo / "outputs" / "analysis" / DATASET_ID / recording_id, run_id, method)


def _data_config(repo: Path, recording_id: str) -> dict[str, Any]:
    path = repo / "conf" / "data" / f"{recording_id}.yaml"
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(config, dict):
        raise TypeError(f"Expected a mapping in {path}")
    if config.get("dataset_id") != DATASET_ID or config.get("recording_id") != recording_id:
        raise ValueError(f"{path} does not match the V2a-RSN dataset and recording")
    config["path"] = str((repo / str(config["path"])).resolve())
    return {str(key): value for key, value in config.items()}


def prepare_v2a(
    repo: Path,
    run_id: str,
    *,
    recording_ids: tuple[str, ...] = RECORDING_IDS,
    profile: str = "v2a_csl",
    method_names: Sequence[str] | None = None,
    groups: dict[str, dict[str, list[str]]] | None = None,
) -> list[dict[str, Any]]:
    """Freeze recording, estimator, and timing choices after preparing the input checkpoints."""
    if not recording_ids or len(recording_ids) != len(set(recording_ids)):
        raise ValueError("Select one or more distinct V2a recordings.")
    if any(recording_id not in RECORDING_IDS for recording_id in recording_ids):
        raise ValueError(f"Choose recording IDs from {RECORDING_IDS}.")
    if profile not in PROFILES:
        raise ValueError(f"Choose a V2a profile from {tuple(PROFILES)}.")
    groups = groups or {}
    if set(groups) - set(recording_ids):
        raise ValueError("Groups must refer to recordings selected for this run.")
    data_configs = {recording_id: _data_config(repo, recording_id) for recording_id in recording_ids}
    path = repo / "conf" / "windowing" / f"{PROFILES[profile]}.yaml"
    window_data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(window_data, dict):
        raise TypeError(f"Expected a mapping in {path}")
    comparison, methods = load_cross_method_profile(
        "empirical_csl" if profile == "v2a_csl" else profile,
        config_root=repo / "conf",
        method_names=method_names,
    )
    settings = V2aPreflight(
        recording_ids, profile, data_configs, WindowConfig(**{str(k): v for k, v in window_data.items()}),
        comparison, methods, groups,
    )
    run = _setup_run(repo, run_id)
    if stage_artifact_path(run, "preflight").is_file() and run.load_completed("preflight") != settings:
        raise ValueError("This V2a run has different settings. Choose a new RUN_ID.")

    raw_paths = {}
    summary: list[dict[str, Any]] = []
    for recording_id in recording_ids:
        shared = _recording_run(repo, run_id, recording_id, "shared")
        print_notebook_header(
            shared, title=f"{recording_id} input and timing",
            expected_stages=("raw_recording", "recording", "windows"), force=False,
        )
        recording, windows = run_preprocessing(
            shared,
            data_cfg=data_configs[recording_id],
            preprocess_cfg=PreprocessConfig(),
            window_cfg=settings.windows,
        )
        if "continuous" not in recording.behavior:
            raise ValueError(f"{recording_id} is missing the continuous behavior signal.")
        raw_paths[recording_id] = stage_artifact_path(shared, "raw_recording")
        source_frames = recording.metadata.get("source_frame_count", recording.n_timepoints)
        summary.append({
            "Recording": recording_id,
            "Profile": profile,
            "CSL methods": ", ".join(settings.methods),
            "ROIs": recording.n_neurons,
            "Source frames": source_frames,
            "Retained frames": recording.n_timepoints,
            "Dropped bad frames": source_frames - recording.n_timepoints,
            "Sampling (Hz)": recording.fps,
            "Requested history (s)": settings.windows.history_seconds,
            "Requested target (s)": settings.windows.target_seconds,
            "Candidate windows": len(windows.windows),
            "Raw checkpoint": str(raw_paths[recording_id]),
        })
    run.execute("preflight", lambda: settings, config=settings, dependencies=raw_paths)
    print("Saved run setup:", stage_artifact_path(run, "preflight"))
    return summary


def fit_v2a(repo: Path, run_id: str, *, force: bool = False, workers: int = 1) -> list[dict[str, Any]]:
    """Fit the selected profiles within each recording, using the frozen preflight."""
    settings, _ = require_stage(_setup_run(repo, run_id), "preflight")
    require_conventional_runtime(settings.methods, project_root=repo)
    summary: list[dict[str, Any]] = []
    with connectivity_window_workers(workers), conventional_gc_runtime():
        for recording_id in settings.recording_ids:
            shared = _recording_run(repo, run_id, recording_id, "shared")
            run = _recording_run(repo, run_id, recording_id, "cross-method")
            _, raw_path = require_stage(shared, "raw_recording")
            print_notebook_header(
                run, title=f"{recording_id} estimator comparison",
                expected_stages=("raw_recording_input", "cross_method_windows", "cross_method_comparison"),
                force=force,
            )
            report = run_shared_transition_comparison(
                run,
                raw_recording_path=raw_path,
                window_cfg=settings.windows,
                comparison_cfg=settings.comparison,
                method_configs=settings.methods,
                groups=settings.groups.get(recording_id),
                retain_graphs=True,
                complete_histories=settings.profile == "v2a_csl",
                force=force,
            )
            summary.extend(
                {
                    "Recording": recording_id,
                    "Method": name,
                    "Status": result["status"],
                    "Held-out events": len(report["events"]["evaluation_rows"]),
                    "Held-out log-loss gain": result.get("prediction", {}).get("log_loss_gain"),
                    "Reason": result.get("reason"),
                }
                for name, result in report["methods"].items()
            )
    return summary


def saved_v2a_fits(repo: Path, run_id: str) -> Iterator[tuple[str, dict[str, Any], Path]]:
    """Yield saved per-recording fits and report paths without changing fit checkpoints."""
    settings, _ = require_stage(_setup_run(repo, run_id), "preflight")
    for recording_id in settings.recording_ids:
        shared = _recording_run(repo, run_id, recording_id, "shared")
        run = _recording_run(repo, run_id, recording_id, "cross-method")
        report, _ = require_stage(run, "cross_method_comparison")
        raw_status = load_artifact_json(stage_status_path(shared, "raw_recording"))
        fit_status = load_artifact_json(stage_status_path(run, "cross_method_comparison"))
        raw_dependency = fit_status["signature_payload"]["dependencies"]["raw_recording"]
        if raw_status["status"] != "completed" or raw_status["artifact_sha256"] != raw_dependency["sha256"]:
            raise ValueError(f"{recording_id} raw checkpoint changed. Rerun notebook 01 for this RUN_ID.")
        yield recording_id, report, run.run_dir / "reports"
