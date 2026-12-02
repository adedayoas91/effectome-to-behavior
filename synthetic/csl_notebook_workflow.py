"""Prepare and run the cross-estimator synthetic notebooks."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from dataclasses import asdict, dataclass
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from effectome.manifold.behavior_dynamics import behavior_runtime_info
from effectome.workflows.cross_method import load_cross_method_profile
from synthetic.behavior_rollout_csl import REPORT, TRANSITION_SCENARIOS, Profile, _source_protocol

_APP_SETUP = "uv sync --python 3.14 --locked --extra notebooks --extra csl"
_CONVENTIONAL_SETUP = "uv sync --project tools/conventional-cgc --python 3.13.5 --locked"
_ENCODER_SETUP = "uv sync --project tools/behavior-encoder --python 3.12 --locked"


@dataclass(frozen=True)
class CslNotebookRun:
    repo: Path
    profile: str
    run_id: str
    source_profile: str
    source_root: Path
    run_root: Path


def configure_csl_notebook(
    repo: Path, *, profile: str, run_id: str, source_root: Path | None = None,
) -> CslNotebookRun:
    """Resolve the notebook's replay and upstream support-run locations."""
    repo = repo.resolve()
    settings = OmegaConf.load(repo / "conf/behavior_rollout_pipeline/csl_robustness.yaml")
    if profile not in settings.profiles:
        raise ValueError(f"Choose PROFILE from {', '.join(settings.profiles)}.")
    if not run_id.strip() or run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
        raise ValueError("Choose a single directory name for RUN_ID.")
    source_profile = str(settings.profiles[profile].source_profile)
    if source_root is None:
        source_root = repo / "outputs/effectome-rollout-support" / source_profile / "support-01"
    else:
        source_root = repo / source_root.expanduser()
    run_root = (repo / "outputs/effectome-rollout-csl" / profile / run_id).resolve()
    source_root = source_root.resolve()
    if source_root == run_root:
        raise ValueError("Choose distinct source and replay output directories.")
    return CslNotebookRun(repo, profile, run_id, source_profile, source_root, run_root)


def _source_inventory(plan: CslNotebookRun) -> dict[str, Any]:
    settings = OmegaConf.load(plan.repo / "conf/behavior_rollout_pipeline/support.yaml")
    profile = Profile(**settings.profiles[plan.source_profile])
    expected_cases = [f"{scenario}-{seed}" for seed in profile.seeds for scenario in TRANSITION_SCENARIOS]
    guidance = "Point SOURCE_ROOT at a complete copy or choose a fresh source directory."
    missing = []
    completed = []
    for case in expected_cases:
        folder = plan.source_root / "cases" / case
        if (folder / "support-case.json").is_file():
            for name in ("encoder.json", "native-training.json"):
                if not (folder / name).is_file():
                    raise FileNotFoundError(f"Source case {case} is missing {name} in {folder}. {guidance}")
            completed.append(case)
        else:
            missing.append(case)

    signature = None
    protocol = plan.source_root / "support-protocol.json"
    if protocol.is_file():
        try:
            frozen = _source_protocol(plan.source_root, plan.source_profile)
            if frozen["settings"] != asdict(profile) or tuple(frozen["scenarios"]) != TRANSITION_SCENARIOS:
                raise ValueError("saved seeds, rollout budget or scenarios differ from the selected profile")
            signature = frozen["signature"]
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid source protocol at {protocol}. {guidance} {error}") from error
    elif completed:
        raise FileNotFoundError(f"Found source cases without {protocol}. {guidance}")
    return {
        "expected_source_cases": len(expected_cases),
        "completed_source_cases": len(completed),
        "missing_source_cases": missing,
        "source_complete": not missing,
        "source_signature": signature,
    }


def _application() -> dict[str, str]:
    if sys.version_info[:2] != (3, 14):
        raise RuntimeError(f"Select the project Python 3.14 notebook kernel. Install it with `{_APP_SETUP}`.")
    try:
        for module, attribute in (
            ("fastCGC", "FastGcStar"),
            ("tigramite.pcmci", "PCMCI"),
            ("tigramite.independence_tests.parcorr", "ParCorr"),
        ):
            getattr(import_module(module), attribute)
        return {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "fastcgc": version("fastcgc"),
            "tigramite": version("tigramite"),
        }
    except (ImportError, AttributeError) as error:
        message = f"Install the application estimator runtimes with `{_APP_SETUP}`. {error}"
        raise RuntimeError(message) from error


def _conventional(plan: CslNotebookRun) -> dict[str, dict[str, str]]:
    _, configs = load_cross_method_profile("csl_sanity", config_root=plan.repo / "conf")
    result = {}
    checked: dict[tuple[Path, str], dict[str, str]] = {}
    probe = (
        "import importlib, json, sys; from importlib.metadata import version; "
        "getattr(importlib.import_module(sys.argv[1]), 'GcStar'); "
        "print(json.dumps({'python': sys.version.split()[0], 'version': version(sys.argv[2])}))"
    )
    for method in ("conventional_cgc", "conventional_cgc_star"):
        config = configs[method]
        # Preserve the venv launcher path instead of resolving its symlink.
        runtime = plan.repo / Path(
            config.extra.get("runtime_python", "tools/conventional-cgc/.venv/bin/python"),
        ).expanduser()
        module = str(config.extra.get("upstream_module", "causalized_gc"))
        distribution = "causalized-gc" if module == "causalized_gc" else "gc-extension"
        key = (runtime, module)
        if key not in checked:
            try:
                with tempfile.TemporaryDirectory(prefix="csl-notebook-probe-") as directory:
                    workspace = Path(directory)
                    environment = {
                        **os.environ,
                        "MPLBACKEND": "Agg",
                        "MPLCONFIGDIR": str(workspace / "matplotlib"),
                        "XDG_CACHE_HOME": str(workspace / "cache"),
                    }
                    process = subprocess.run(
                        [str(runtime), "-c", probe, module, distribution],
                        cwd=plan.repo, env=environment, capture_output=True, text=True, check=True,
                        timeout=60,
                    )
                details = json.loads(process.stdout)
                if details["python"].split(".")[:2] != ["3", "13"]:
                    raise ValueError(f"found Python {details['python']}, expected Python 3.13")
            except (OSError, subprocess.SubprocessError, KeyError, ValueError) as error:
                detail = str(error)
                if isinstance(error, subprocess.CalledProcessError):
                    detail = error.stderr.strip() or detail
                raise RuntimeError(
                    f"{method} runtime check failed at {runtime}. Install it with "
                    f"`{_CONVENTIONAL_SETUP}`. {detail}",
                ) from error
            checked[key] = {"executable": str(runtime), "module": module, **details}
        result[method] = checked[key]
    return result


def preflight_csl_notebook(plan: CslNotebookRun) -> dict[str, Any]:
    """Check estimator environments and whether the upstream panel needs preparation."""
    application = _application()
    inventory = _source_inventory(plan)
    conventional = _conventional(plan)
    encoder: dict[str, Any] = {
        "required": not inventory["source_complete"],
        "available": None,
        "setup": _ENCODER_SETUP,
    }
    if encoder["required"]:
        try:
            encoder["details"] = behavior_runtime_info()
            encoder["available"] = True
        except (OSError, RuntimeError) as error:
            encoder.update(available=False, error=str(error))
    return {
        "profile": plan.profile,
        "run_root": str(plan.run_root),
        "source_profile": plan.source_profile,
        "source_root": str(plan.source_root),
        **inventory,
        "application": application,
        "conventional": conventional,
        "behavior_encoder": encoder,
    }


def _stream_command(command: list[str], repo: Path, log_path: Path) -> None:
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"$ {shlex.join(command)}\n")
        with subprocess.Popen(
            command, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=(os.name == "posix"),
        ) as process:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    log.write(line)
                    sys.stdout.write(line)
                    sys.stdout.flush()
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            except KeyboardInterrupt:
                with suppress(ProcessLookupError):
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                raise


def run_csl_notebook(
    plan: CslNotebookRun, *, workers: int = 3, build_missing_source: bool = True,
) -> dict[str, Any]:
    """Stream source preparation and replay, reusing finished cases from matching runs."""
    if type(workers) is not int or workers < 1:
        raise ValueError("WORKERS must be a positive integer.")
    preflight = preflight_csl_notebook(plan)
    plan.run_root.mkdir(parents=True, exist_ok=True)
    log_path = plan.run_root / "run.log"
    if not preflight["source_complete"]:
        if not build_missing_source:
            found = preflight["completed_source_cases"]
            expected = preflight["expected_source_cases"]
            raise RuntimeError(
                f"Source panel has {found}/{expected} cases. "
                "Provide a complete SOURCE_ROOT or enable BUILD_MISSING_SOURCE.",
            )
        encoder = preflight["behavior_encoder"]
        if not encoder["available"]:
            raise RuntimeError(f"Install the behavior encoder with `{encoder['setup']}`. {encoder['error']}")
        source_command = [
            sys.executable, "-u", "-m", "synthetic.behavior_rollout_support", "--run",
            "--profile", plan.source_profile, "--workers", str(workers),
            "--output-root", str(plan.source_root),
        ]
        try:
            _stream_command(source_command, plan.repo, log_path)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"Source preparation failed. See {log_path}. If the source protocol uses a different "
                "runtime or configuration, point SOURCE_ROOT at a complete copy or a fresh directory.",
            ) from error
        if not _source_inventory(plan)["source_complete"]:
            raise RuntimeError(f"Source preparation exited before all cases were available. See {log_path}.")

    replay_command = [
        sys.executable, "-u", "-m", "synthetic.behavior_rollout_csl", "--run",
        "--profile", plan.profile, "--workers", str(workers),
        "--source-root", str(plan.source_root), "--output-root", str(plan.run_root),
    ]
    try:
        _stream_command(replay_command, plan.repo, log_path)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Cross-estimator replay failed. See {log_path}. Choose a fresh RUN_ID when its saved "
            "protocol uses different code, settings, or runtime.",
        ) from error
    report: dict[str, Any] = json.loads((plan.run_root / REPORT).read_text())
    return report
