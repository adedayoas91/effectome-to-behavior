"""Compare synthetic forecasts and interventions across lag-one support estimators."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from effectome.connectivity import ConnectivityConfig
from effectome.experiments.behavior_readout import FrozenBehaviorMap, fixed_behavior_readouts
from effectome.experiments.behavior_supervised import _run_lock
from effectome.experiments.behavior_transition_controls import (
    TRANSITION_SCENARIOS,
    TransitionControlData,
    make_transition_control,
)
from effectome.experiments.behavior_transition_graphs import fit_transition_mechanism, trailing_histories
from effectome.experiments.distributed_behavior_controls import distributed_interventions
from effectome.experiments.manifold_validation import _digest, _verify_artifacts
from effectome.experiments.mechanism_replication import _inner_threads
from effectome.experiments.mechanism_validation import _write_json
from effectome.experiments.structural_mechanism import AdditiveMechanism, MechanismRolloutConfig
from effectome.workflows.cross_method import load_cross_method_profile
from effectome.workflows.resume import content_fingerprint, implementation_fingerprint
from synthetic.behavior_rollout_online import GENERATOR, HISTORY, STRIDE
from synthetic.behavior_rollout_pipeline import REPO
from synthetic.behavior_rollout_support import ForecastGrid, Profile
from synthetic.csl_rollout_outcomes import compare_arms, evaluate_arm, score_arm
from synthetic.csl_rollout_support import build_masks, collect_supports
from synthetic.effectome_rollout import ACTIVE_FLOOR, POOLED_STOP, READOUT_TRIALS, RIDGE_ALPHA

CONFIG = REPO / "conf/behavior_rollout_pipeline/csl_robustness.yaml"
REPORT = "report.json"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplayLimits:
    source_profile: str
    discovery_windows: int | None
    effect_origins: int | None
    shuffles: int

    def __post_init__(self) -> None:
        counts = (self.discovery_windows, self.effect_origins, self.shuffles)
        if self.shuffles < 1 or any(count is not None and count < 1 for count in counts):
            raise ValueError("discovery windows, effect origins, and shuffles must use positive counts")


def _spread(count: int, maximum: int | None) -> np.ndarray:
    if maximum is None or count <= maximum:
        return np.arange(count)
    return np.linspace(0, count - 1, num=maximum, dtype=int)


def _source_protocol(root: Path, source_profile: str) -> dict[str, Any]:
    path = root / "support-protocol.json"
    saved = json.loads(path.read_text())
    signature = saved.pop("signature")
    if signature != content_fingerprint(saved):
        raise ValueError(f"{path} has an invalid protocol fingerprint")
    expected = {
        "profile": source_profile,
        "generator": asdict(GENERATOR),
        "history": HISTORY,
        "stride": STRIDE,
        "partitions": {"readout_stop": READOUT_TRIALS, "training_stop": POOLED_STOP},
        "effect_floor": ACTIVE_FLOOR,
    }
    if any(content_fingerprint(saved[key]) != content_fingerprint(value) for key, value in expected.items()):
        raise ValueError(f"{path} uses a different simulator or trial partition")
    return {"signature": signature, **saved}


def _units() -> tuple[dict[str, list[int]], dict[str, tuple[str, str, int]]]:
    base = distributed_interventions()
    units = base.copy()
    restores = {}
    for group, members in base.items():
        if not group.startswith("group:"):
            continue
        for member in members:
            remainder = [other for other in members if other != member]
            name = f"neuron:{remainder[0]}" if len(remainder) == 1 else f"{group}:restore:{member}"
            units.setdefault(name, remainder)
            restores[f"{group}:restore:{member}"] = (group, name, member)
    return units, restores


def _curves_file(path: Path, arrays: dict[str, np.ndarray]) -> str:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, allow_pickle=False, **arrays)
    temporary.replace(path)
    return _digest(path)


def _evaluate_case(
    source: Path,
    folder: Path,
    signature: str,
    source_signature: str,
    limits: ReplayLimits,
    methods: dict[str, ConnectivityConfig],
    draws: int,
    native_frequency: float,
    relaxed_frequency: float,
) -> dict[str, Any]:
    with threadpool_limits(limits=1):
        return _case(
            source, folder, signature, source_signature, limits, methods,
            draws, native_frequency, relaxed_frequency,
        )


def _case(
    source: Path,
    folder: Path,
    signature: str,
    source_signature: str,
    limits: ReplayLimits,
    methods: dict[str, ConnectivityConfig],
    draws: int,
    native_frequency: float,
    relaxed_frequency: float,
) -> dict[str, Any]:
    path = source / "support-case.json"
    source_digest = _digest(path)
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / "case.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text())
        if saved["signature"] != signature or saved["source_digest"] != source_digest:
            raise ValueError(f"{folder} was built from different code, settings, or source artifacts")
        _verify_artifacts(source, saved["source_artifacts"])
        _verify_artifacts(folder, saved["artifacts"])
        return saved

    case = json.loads(path.read_text())
    if case["signature"] != source_signature or source.name != f"{case['scenario']}-{case['seed']}":
        raise ValueError(f"{path} belongs to a different case or source protocol")
    _verify_artifacts(source, case["artifacts"])
    readout_file = source / "encoder.json"
    readout = FrozenBehaviorMap.from_dict(json.loads(readout_file.read_text())["readout"])
    scenario, seed = case["scenario"], case["seed"]
    config = MechanismRolloutConfig(GENERATOR.horizon, GENERATOR.target_length, draws, seed)
    data = make_transition_control(GENERATOR, scenario=scenario, seed=seed)
    grid = ForecastGrid.from_data(data, readout)
    take = _spread(len(case["effect_index"]), limits.effect_origins)
    positions = np.asarray(case["effect_index"])[take]
    samples, trials = grid.origin[positions], grid.trial[positions] + POOLED_STOP
    ids = grid.innovation_ids[positions]
    np.testing.assert_array_equal(grid.points, case["origin_samples"])
    np.testing.assert_array_equal(ids, np.asarray(case["effect_innovation_ids"])[take])
    states = grid.neural[grid.trial[positions], samples]
    oracle_models = _oracle_models(data, samples, trials, config.horizon)
    units, restores = _units()
    base_units = distributed_interventions()
    if base_units != case["effect_units"]:
        raise ValueError("the saved intervention units differ from the current simulator")
    primary = slice(0, len(base_units))
    oracle_factual, truth = evaluate_arm(
        oracle_models, states, ids, fixed_behavior_readouts()["behavior_reference"], config, units,
    )
    saved_effects = np.asarray(case["oracle_effects"])[take]
    terminal = truth[:, primary, -config.target_length :].mean(axis=2)
    np.testing.assert_allclose(terminal, -saved_effects, rtol=0, atol=1e-10)
    active = np.asarray(case["oracle_active"], dtype=bool)[take]
    observed = data.behavior[trials[:, None], samples[:, None] + np.arange(1, config.horizon + 1)]
    persistence = np.abs(data.behavior[trials, samples, None] - observed).mean(axis=(0, 2))
    training_mean = data.behavior[:READOUT_TRIALS].mean(axis=(0, 1))
    mean_forecast = np.abs(training_mean - observed).mean(axis=(0, 2))

    train = slice(READOUT_TRIALS, POOLED_STOP)
    histories, windows = trailing_histories(
        data.neural[train], data.origins[train], max(GENERATOR.history_lengths),
    )
    discovery = _spread(len(windows), limits.discovery_windows)
    votes, unavailable = collect_supports(
        histories[discovery], [windows[i] for i in discovery], methods, GENERATOR.fps, folder / "support",
        content_fingerprint((signature, source_digest, discovery, methods)),
    )
    masks, matching = build_masks(
        votes, native_frequency=native_frequency, relaxed_frequency=relaxed_frequency,
        shuffle_count=limits.shuffles, seed=seed,
    )
    arrays = {
        "fitted_states": states, "observed": observed, "oracle_factual": oracle_factual,
        "oracle_effects": truth, "oracle_active": active, "origin_trials": trials,
        "origin_samples": samples, "innovation_ids": ids,
    }
    rows = {}
    estimates = {}
    cut_counts = {}
    indices = {name: index for index, name in enumerate(units)}
    for name, mask in masks.items():
        mechanism = fit_transition_mechanism(histories, mask, RIDGE_ALPHA)
        factual, effects = evaluate_arm([mechanism] * len(states), states, ids, readout, config, units)
        counts = np.asarray([mask[members, :].sum() for members in base_units.values()])
        cut_edges = np.broadcast_to(counts, active.shape)
        scores = score_arm(factual, effects[:, primary], observed, truth[:, primary], active, cut_edges)
        scores["support_edges"] = int(mask.sum())
        scores["outgoing_rows"] = int(mask.any(axis=1).sum())
        scores["restorations"] = {}
        for key, (group, remainder, member) in restores.items():
            groups, residual = indices[group], indices[remainder]
            fitted_restoration = effects[:, residual] - effects[:, groups]
            true_restoration = truth[:, residual] - truth[:, groups]
            scores["restorations"][key] = {
                "member": member,
                "restored_edges": int(mask[member].sum()),
                "curve_mae": float(np.abs(fitted_restoration - true_restoration).mean()),
            }
        rows[name] = scores
        estimates[name] = effects[:, primary]
        cut_counts[name] = cut_edges
        arrays.update({f"{name}_factual": factual, f"{name}_effects": effects, f"{name}_support": mask})
    result = {
        "signature": signature, "source_digest": source_digest, "scenario": scenario, "seed": seed,
        "source_artifacts": case["artifacts"],
        "artifacts": {"curves.npz": _curves_file(folder / "curves.npz", arrays)},
        "discovery_windows": len(discovery),
        "effect_origins": len(positions),
        "units": units, "unit_order": list(units), "primary_units": list(base_units),
        "restoration_contrasts": restores, "seconds": np.arange(1, config.horizon + 1) / GENERATOR.fps,
        "factual_baselines": {
            "persistence_mae_by_step": persistence, "training_mean_mae_by_step": mean_forecast,
        },
        "unavailable": unavailable,
        "matching": matching,
        "arms": rows,
        "arm_agreement": compare_arms(estimates, active, cut_counts),
    }
    _write_json(summary_path, result)
    return result


def _oracle_models(
    data: TransitionControlData, samples: np.ndarray, trials: np.ndarray, horizon: int,
) -> list[AdditiveMechanism]:
    starts = data.regime_starts[trials, 1:]
    regimes = (starts <= samples[:, None]).sum(axis=1)
    if np.any(regimes != (starts <= samples[:, None] + horizon).sum(axis=1)):
        raise ValueError("saved effect origins cross a generating-regime change")
    return [data.mechanisms[regime] for regime in data.regimes[trials, regimes]]


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _metrics_csv(path: Path, cases: list[dict[str, Any]]) -> None:
    rows = [
        {
            "scenario": case["scenario"], "seed": case["seed"], "arm": arm,
            "effect_origins": case["effect_origins"],
            **{key: value for key, value in scores.items() if not isinstance(value, (list, dict))},
        }
        for case in cases
        for arm, scores in case["arms"].items()
    ]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(profile: str, root: Path, source: Path, workers: int) -> dict[str, Any]:
    settings = OmegaConf.load(CONFIG)
    limits = ReplayLimits(**settings.profiles[profile])
    frozen = _source_protocol(source, limits.source_profile)
    upstream = Profile(**frozen["settings"])
    _, gc = load_cross_method_profile("csl_sanity")
    pcmci = ConnectivityConfig(
        name="pcmci", max_lag=1, alpha=float(settings.pcmci_alpha), extra={"tau_min": 1},
    )
    methods = {**gc, "pcmci": pcmci}
    protocol = {
        "profile": profile,
        "source_signature": frozen["signature"],
        "limits": asdict(limits),
        "methods": {name: asdict(method) for name, method in methods.items()},
        "native_frequency": float(settings.native_frequency),
        "relaxed_frequency": float(settings.relaxed_frequency),
        "ridge_alpha": RIDGE_ALPHA,
        "effects": "disconnected_minus_intact",
        "mechanism_selection": "pooled_for_every_arm",
        "implementation": implementation_fingerprint(REPO),
        "source": {
            relative: _digest(REPO / relative) for relative in (
                "conf/behavior_rollout_pipeline/csl_robustness.yaml",
                "synthetic/behavior_rollout_csl.py", "synthetic/csl_rollout_support.py",
                "synthetic/csl_rollout_outcomes.py", "synthetic/behavior_rollout_support.py",
                "scripts/paired_motif_dynamics.py", "tools/conventional-cgc/uv.lock",
            )
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{name: _version(name) for name in ("numpy", "scikit-learn", "scipy", "fastcgc", "tigramite")},
        },
    }
    signature = content_fingerprint(protocol)
    folders = [f"{scenario}-{seed}" for seed in upstream.seeds for scenario in TRANSITION_SCENARIOS]
    root.mkdir(parents=True, exist_ok=True)
    with _run_lock(root):
        protocol_path = root / "protocol.json"
        if protocol_path.is_file() and json.loads(protocol_path.read_text())["signature"] != signature:
            raise ValueError("output root belongs to a different protocol; choose a fresh --output-root")
        _write_json(protocol_path, {**protocol, "signature": signature})
        report: dict[str, Any] = {
            "profile": profile, "signature": signature, "planned_cases": len(folders),
            "completed_cases": 0, "execution_complete": False, "cases": {}, "method_coverage": {},
        }
        _write_json(root / REPORT, report)
        cases = []
        with (
            _inner_threads(),
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool,
        ):
            jobs = {
                pool.submit(
                    _evaluate_case, source / "cases" / name, root / "cases" / name, signature,
                    frozen["signature"], limits, methods, upstream.rollouts,
                    protocol["native_frequency"], protocol["relaxed_frequency"],
                ): name for name in folders
            }
            for job in as_completed(jobs):
                name = jobs[job]
                case = job.result()
                cases.append(case)
                report["completed_cases"] += 1
                report["cases"][name] = {
                    "arms": len(case["arms"]), "effect_origins": case["effect_origins"],
                    "unavailable": case["unavailable"], "metrics": f"cases/{name}/case.json",
                }
                _write_json(root / REPORT, report)
                logger.info("Completed %s (%s/%s cases)", name, len(cases), len(folders))
        cases.sort(key=lambda case: (case["seed"], case["scenario"]))
        _metrics_csv(root / "seed-metrics.csv", cases)
        report["method_coverage"] = {
            name: sum(f"{name}_native" in case["arms"] for case in cases) for name in methods
        }
        report["execution_complete"] = True
        _write_json(root / REPORT, report)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--status", action="store_true")
    parser.add_argument("--profile", choices=("smoke", "retrospective"), default="smoke")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.output_root or REPO / "outputs/effectome-rollout-csl" / args.profile / "csl-01"
    if args.status:
        path = root / REPORT
        if path.is_file():
            print(path.read_text())
        else:
            print(json.dumps({"status": "not_started", "report": str(path)}))
        return
    limits = ReplayLimits(**OmegaConf.load(CONFIG).profiles[args.profile])
    source_base = REPO / "outputs/effectome-rollout-support" / limits.source_profile
    source = args.source_root or source_base / "support-01"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(json.dumps(run(args.profile, root, source, args.workers), indent=2))


if __name__ == "__main__":
    main()
