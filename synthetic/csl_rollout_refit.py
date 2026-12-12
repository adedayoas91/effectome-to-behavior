"""Replay the CSL driver cuts with pooled and one-sided local mechanism fits."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from effectome.experiments.behavior_readout import FrozenBehaviorMap
from effectome.experiments.behavior_rollout_timing_kernels import fit_timing_mechanisms
from effectome.experiments.behavior_transition_controls import make_transition_control
from effectome.experiments.behavior_transition_graphs import fit_transition_mechanism, trailing_histories
from effectome.experiments.manifold_validation import _digest
from effectome.experiments.mechanism_validation import _write_json
from effectome.experiments.structural_mechanism import MechanismRolloutConfig
from synthetic.behavior_rollout_csl import _curves_file, _source_protocol
from synthetic.behavior_rollout_online import GENERATOR, HISTORY
from synthetic.csl_rollout_outcomes import evaluate_arm
from synthetic.csl_rollout_review import review_csl_run
from synthetic.effectome_rollout import POOLED_STOP, READOUT_TRIALS

LOGGER = logging.getLogger(__name__)
UNITS = ("group:driver_pair", "neuron:0", "neuron:1")


@dataclass(frozen=True)
class Replay:
    readouts: Path
    output: Path
    readout_source_signature: str
    arms: tuple[str, ...]
    draws: int
    alpha: float


@dataclass(frozen=True)
class ReplayReadout:
    """Expose the verified fingerprint of the immutable weights during rollout."""

    decoder: FrozenBehaviorMap
    fingerprint: str

    def to_dict(self) -> dict[str, str]:
        return {"fingerprint": self.fingerprint}

    def predict(self, states: np.ndarray) -> np.ndarray:
        return self.decoder.predict(states)


def _trailing_states(
    neural: np.ndarray, trials: np.ndarray, samples: np.ndarray, length: int,
) -> np.ndarray:
    """Return observed neural data up to and including each saved origin."""
    if np.any(trials < POOLED_STOP) or np.any(trials >= len(neural)):
        raise ValueError("all replay origins must belong to held-out trials")
    if np.any(samples < length - 1) or np.any(samples + GENERATOR.horizon >= neural.shape[1]):
        raise ValueError("the trailing fit or forecast would cross a trial boundary")
    return neural[trials[:, None], samples[:, None] - np.arange(length - 1, -1, -1)]


def _readout(replay: Replay, path: Path) -> tuple[ReplayReadout, str]:
    upstream = replay.readouts / "cases" / path.parent.name
    upstream_case = json.loads((upstream / "support-case.json").read_text())
    if upstream_case["signature"] != replay.readout_source_signature:
        raise ValueError(f"{upstream} belongs to a different support protocol")
    artifact = upstream / "encoder.json"
    digest = _digest(artifact)
    if digest != upstream_case["artifacts"]["encoder.json"]:
        raise ValueError(f"{artifact} disagrees with the upstream artifact digest")
    saved = json.loads(artifact.read_text())["readout"]
    return ReplayReadout(FrozenBehaviorMap.from_dict(saved), saved["fingerprint"]), digest


def _case(path: Path, replay: Replay) -> dict[str, Any]:
    with threadpool_limits(limits=1):
        case = json.loads(path.read_text())
        data = make_transition_control(GENERATOR, scenario=case["scenario"], seed=case["seed"])
        decoder, digest = _readout(replay, path)
        cfg = MechanismRolloutConfig(GENERATOR.horizon, GENERATOR.target_length, replay.draws, case["seed"])
        fit = slice(READOUT_TRIALS, POOLED_STOP)
        training, _ = trailing_histories(data.neural[fit], data.origins[fit], max(GENERATOR.history_lengths))
        units = {name: case["units"][name] for name in UNITS}
        columns = [case["unit_order"].index(name) for name in UNITS]
        with np.load(path.with_name("curves.npz"), allow_pickle=False) as archive:
            samples = archive["origin_samples"]
            trials = archive["origin_trials"]
            ids = archive["innovation_ids"]
            histories = _trailing_states(data.neural, trials, samples, HISTORY)
            states = histories[:, -1]
            observed = data.behavior[trials[:, None], samples[:, None] + np.arange(1, cfg.horizon + 1)]
            np.testing.assert_array_equal(ids, trials * data.neural.shape[1] + samples)
            np.testing.assert_allclose(states, archive["fitted_states"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(observed, archive["observed"], rtol=0, atol=1e-12)
            switches = data.regime_starts[trials, 1:]
            episode = (switches <= samples[:, None]).sum(axis=1)
            if np.any(episode != (switches <= samples[:, None] + cfg.horizon).sum(axis=1)):
                raise ValueError("an archived forecast crosses a generating-regime change")
            last_switch = data.regime_starts[trials, episode]
            output = {
                "origin_trials": trials, "origin_samples": samples, "innovation_ids": ids,
                "age_since_switch": np.where(episode > 0, samples - last_switch, -1),
                "observed": observed, "oracle_effects": archive["oracle_effects"][:, columns],
                "oracle_factual": archive["oracle_factual"],
                "oracle_active": archive["oracle_active"][:, columns],
            }
            provenance, reused = {}, {}
            for arm in replay.arms:
                mask = archive[f"{arm}_support"]
                key = mask.tobytes()
                if key not in reused:
                    pooled = fit_transition_mechanism(training, mask, replay.alpha)
                    local = fit_timing_mechanisms(histories, mask, replay.alpha)
                    reused[key] = (
                        evaluate_arm([pooled] * len(states), states, ids, decoder, cfg, units),
                        evaluate_arm(local, states, ids, decoder, cfg, units),
                    )
                (base, base_effects), (refit, refit_effects) = reused[key]
                provenance[arm] = {
                    "pooled_factual_max_abs_drift": float(np.max(np.abs(base - archive[f"{arm}_factual"]))),
                    "pooled_effect_max_abs_drift": float(np.max(
                        np.abs(base_effects - archive[f"{arm}_effects"][:, columns])
                    )),
                    "pooled_effect_mae_drift": float(
                        np.abs(base_effects - output["oracle_effects"]).mean()
                        - np.abs(archive[f"{arm}_effects"][:, columns] - output["oracle_effects"]).mean()
                    ),
                }
                output.update({
                    f"{arm}_pooled": base, f"{arm}_local": refit,
                    f"{arm}_pooled_effects": base_effects, f"{arm}_local_effects": refit_effects,
                    f"{arm}_support": mask,
                })
    folder = replay.output / "cases" / path.parent.name
    folder.mkdir(parents=True)
    artifact = _curves_file(folder / "curves.npz", output)
    return {
        "scenario": case["scenario"], "seed": case["seed"], "origins": len(ids),
        "archive_curve_digest": case["artifacts"]["curves.npz"],
        "encoder_digest": digest, "archived_encoder_digest": case["source_artifacts"]["encoder.json"],
        "artifact": str((folder / "curves.npz").relative_to(replay.output)), "digest": artifact,
        "distinct_masks": len(reused), "archive_comparison": provenance,
    }


def run(archive: Path, readouts: Path, output: Path, workers: int) -> None:
    """Keep archived support, origins, and simulator targets fixed in a new run."""
    review = review_csl_run(archive)
    protocol = review["protocol"]
    source_profile = protocol["limits"]["source_profile"]
    source = _source_protocol(readouts, source_profile)
    coverage = review["coverage"]
    if not (coverage["available_cases"] == coverage["planned_cases"]).all():
        raise ValueError("the replay requires the same complete set of native arms in all cases")
    replay = Replay(
        readouts, output, source["signature"],
        (*[f"{method}_native" for method in protocol["methods"]], "dense"),
        source["settings"]["rollouts"], protocol["ridge_alpha"],
    )
    paths = list(review["cases"]["case_path"])
    output.mkdir(parents=True)
    _write_json(output / "protocol.json", {
        "archive_signature": protocol["signature"], "archive_source_signature": protocol["source_signature"],
        "readout_source_signature": source["signature"], "arms": replay.arms, "units": UNITS,
        "draws": replay.draws, "ridge_alpha": replay.alpha, "history_samples": HISTORY,
        "archive": str(archive), "readout_source": str(readouts),
        "seconds": np.arange(1, GENERATOR.horizon + 1) / GENERATOR.fps,
        "primary": "driver_switch driver-pair MAE across all origins, leads, and coordinates",
    })
    LOGGER.info("Replaying %d cases", len(paths))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        cases = []
        for record in pool.map(_case, paths, [replay] * len(paths)):
            cases.append(record)
            LOGGER.info("%d/%d %s-%s", len(cases), len(paths), record["scenario"], record["seed"])
    _write_json(output / "report.json", {"completed_cases": len(cases), "cases": cases})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Completed CSL notebook 01 run")
    parser.add_argument("--readouts", required=True, type=Path, help="Support run containing frozen encoders")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the paired replay")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.archive, args.readouts, args.output, args.workers)


if __name__ == "__main__":
    main()
