"""Compare paired synthetic disconnections on a shared grid of held-out origins."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from effectome.experiments.continuous_behavior_rollouts import ContinuousBehaviorReadout
from effectome.experiments.structural_mechanism import (
    AdditiveMechanism,
    MechanismRolloutConfig,
    _disconnected,
    _positive,
)
from effectome.workflows.effectome_rollout import _validate_origins
from scripts.paired_motif_dynamics import decoded_paths
from synthetic.effectome_rollout import ACTIVE_FLOOR


def evaluate_arm(
    mechanisms: Sequence[AdditiveMechanism],
    states: np.ndarray,
    ids: np.ndarray,
    readout: ContinuousBehaviorReadout,
    config: MechanismRolloutConfig,
    units: Mapping[str, Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return intact means and cut-minus-intact curves in the order of `units`.

    The seed for each trajectory depends on the shared origin ID. Interventions
    and all arms therefore start from the same state and use the same noise draws.
    """
    initial = np.asarray(states, dtype=float)
    if initial.ndim != 2 or not initial.size or not np.isfinite(initial).all():
        raise ValueError("states must be a nonempty finite origin-by-node matrix")
    if len(mechanisms) != len(initial) or any(
        len(model.intercept) != initial.shape[1] for model in mechanisms
    ):
        raise ValueError("mechanisms must align with the origin and node axes")
    origins = np.asarray(ids)
    _validate_origins(origins, len(initial))
    if not units:
        raise ValueError("at least one cut unit is required")
    cuts = [
        tuple(sorted(_disconnected(members, initial.shape[1]))) for members in units.values()
    ]
    if any(not cut for cut in cuts):
        raise ValueError("every cut unit must contain at least one source")

    factual = np.empty((len(initial), config.horizon, 2))
    effects = np.empty((len(initial), len(cuts), config.horizon, 2))
    for row, (model, state, origin) in enumerate(zip(mechanisms, initial, origins, strict=True)):
        base = decoded_paths(model, state, int(origin), readout, config, output_width=2)
        factual[row] = base.mean(axis=0)
        changes: dict[tuple[int, ...], np.ndarray] = {}
        for column, cut in enumerate(cuts):
            if cut not in changes:
                if np.any(model.cross_weights[list(cut)]):
                    disconnected = decoded_paths(
                        model, state, int(origin), readout, config, output_width=2, disconnected=cut,
                    )
                    changes[cut] = (disconnected - base).mean(axis=0)
                else:
                    changes[cut] = np.zeros_like(factual[row])
            effects[row, column] = changes[cut]
    return factual, effects


def _effect_inputs(
    effects: np.ndarray, active: np.ndarray, cut_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(effects, dtype=float)
    if values.ndim != 4 or values.shape[-1] != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("effects must be finite nonempty origin-by-unit-by-step-by-coordinate arrays")
    oracle_active = np.asarray(active)
    if oracle_active.shape != values.shape[:2] or oracle_active.dtype != np.bool_:
        raise ValueError("active must be a boolean mask on the origin and unit axes")
    cuts = np.asarray(cut_edges)
    if cuts.shape != values.shape[:2] or not np.issubdtype(cuts.dtype, np.integer) or np.any(cuts < 0):
        raise ValueError("cut_edges must count nonnegative integers on the origin and unit axes")
    if np.any(values[cuts == 0] != 0):
        raise ValueError("a zero-edge cut must have exactly zero predicted effect")
    return values, oracle_active, cuts


def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if values.size else None


def score_arm(
    factual: np.ndarray,
    effects: np.ndarray,
    observed: np.ndarray,
    truth: np.ndarray,
    active: np.ndarray,
    cut_edges: np.ndarray,
    *,
    sign_floor: float = ACTIVE_FLOOR,
) -> dict[str, Any]:
    """Score one arm within a simulator case.

    An active oracle component counts for sign if its absolute value reaches
    the floor. A prediction below the floor is a miss. Peak timing uses the
    first step with maximum coordinate RMS, conditional on both curves reaching
    the same floor. Origin-level summaries are descriptive within each case.
    """
    values, active, cuts = _effect_inputs(effects, active, cut_edges)
    floor = _positive(sign_floor, "sign_floor")
    predictions = np.asarray(factual, dtype=float)
    targets = np.asarray(observed, dtype=float)
    oracle = np.asarray(truth, dtype=float)
    expected_shape = (values.shape[0], values.shape[2], 2)
    if any(
        matrix.shape != expected_shape or not np.isfinite(matrix).all() for matrix in (predictions, targets)
    ):
        raise ValueError("factual and observed must be finite origin-by-step-by-coordinate arrays")
    if oracle.shape != values.shape or not np.isfinite(oracle).all():
        raise ValueError("truth must be finite and align with the effects")

    forecast_error = np.abs(predictions - targets)
    effect_error = np.abs(values - oracle)
    active_error = effect_error[active]
    sign_targets = active[..., None, None] & (np.abs(oracle) >= floor)
    sign_predictions = np.abs(values) >= floor
    sign_matches = sign_predictions & (np.sign(values) == np.sign(oracle))
    truth_rms = np.sqrt(np.square(oracle).mean(axis=-1))
    predicted_rms = np.sqrt(np.square(values).mean(axis=-1))
    peak_targets = active & (truth_rms.max(axis=-1) >= floor)
    peak_eligible = peak_targets & (predicted_rms.max(axis=-1) >= floor)
    peak_error = np.abs(truth_rms.argmax(axis=-1) - predicted_rms.argmax(axis=-1))
    return {
        "forecast_mae": float(forecast_error.mean()),
        "forecast_mae_by_step": forecast_error.mean(axis=(0, 2)).tolist(),
        "all_effect_mae": float(effect_error.mean()),
        "all_effect_mae_by_step": effect_error.mean(axis=(0, 1, 3)).tolist(),
        "active_effect_mae": _mean(active_error),
        "active_effect_mae_by_step": active_error.mean(axis=(0, 2)).tolist() if active.any() else None,
        "active_pairs": int(np.count_nonzero(active)),
        "zero_cut_pairs": int(np.count_nonzero(cuts == 0)),
        "active_zero_cut_pairs": int(np.count_nonzero(active & (cuts == 0))),
        "active_sign_agreement": _mean(sign_matches[sign_targets]),
        "active_sign_targets": int(np.count_nonzero(sign_targets)),
        "active_sign_misses_below_floor": int(np.count_nonzero(sign_targets & ~sign_predictions)),
        "active_peak_step_mae": _mean(peak_error[peak_eligible]),
        "active_peak_targets": int(np.count_nonzero(peak_targets)),
        "active_peak_eligible": int(np.count_nonzero(peak_eligible)),
        "sign_floor": floor,
    }


def compare_arms(
    effects: Mapping[str, np.ndarray],
    active: np.ndarray,
    cut_edges: Mapping[str, np.ndarray],
    *,
    sign_floor: float = ACTIVE_FLOOR,
) -> list[dict[str, Any]]:
    """Compare curves and unit rankings across arms on matched active cuts.

    Agreement on near-zero components and on joint structural zeros cannot
    count as a directional success. Report the joint and one-arm denominators
    so conditional agreement remains interpretable.
    """
    if effects.keys() != cut_edges.keys():
        raise ValueError("effects and cut_edges must describe the same arms")
    floor = _positive(sign_floor, "sign_floor")
    validated = {name: _effect_inputs(values, active, cut_edges[name]) for name, values in effects.items()}
    if len({values.shape for values, _, _ in validated.values()}) > 1:
        raise ValueError("all arms must use the same origin, unit, step, and coordinate axes")

    comparison = []
    for left, right in combinations(sorted(validated), 2):
        a, active, a_cuts = validated[left]
        b, _, b_cuts = validated[right]
        eligible = active & (a_cuts > 0) & (b_cuts > 0)
        a_signal = np.abs(a) >= floor
        b_signal = np.abs(b) >= floor
        signal = eligible[..., None, None]
        joint_signal = signal & a_signal & b_signal
        one_signal = signal & (a_signal ^ b_signal)
        same_sign = np.sign(a) == np.sign(b)
        difference = np.abs(a - b)
        a_rms = np.sqrt(np.square(a).mean(axis=-1))
        b_rms = np.sqrt(np.square(b).mean(axis=-1))
        unit_rows = []
        a_magnitude, b_magnitude = [], []
        for unit, cut_pairs in enumerate(eligible.T):
            if cut_pairs.any():
                a_average = float(a_rms[cut_pairs, unit].mean())
                b_average = float(b_rms[cut_pairs, unit].mean())
                if joint_signal[:, unit].any() or one_signal[:, unit].any():
                    a_magnitude.append(a_average)
                    b_magnitude.append(b_average)
                unit_rows.append({
                    "unit_index": unit,
                    "joint_cut_pairs": int(cut_pairs.sum()),
                    "mae": float(difference[cut_pairs, unit].mean()),
                    "left_mean_rms": a_average,
                    "right_mean_rms": b_average,
                })
        rank_agreement = None
        if len(set(a_magnitude)) >= 2 and len(set(b_magnitude)) >= 2:
            rank_agreement = float(spearmanr(a_magnitude, b_magnitude).statistic)
        comparison.append({
            "left": left,
            "right": right,
            "active_pairs": int(active.sum()),
            "active_effect_difference_mae": _mean(difference[active]),
            "joint_cut_pairs": int(eligible.sum()),
            "joint_cut_effect_difference_mae": _mean(difference[eligible]),
            "joint_cut_joint_signal_components": int(joint_signal.sum()),
            "joint_cut_one_arm_signal_components": int(one_signal.sum()),
            "joint_cut_sign_agreement": _mean(same_sign[joint_signal]),
            "joint_cut_unit_rank_agreement": rank_agreement,
            "joint_cut_unit_count": len(unit_rows),
            "joint_cut_ranked_unit_count": len(a_magnitude),
            "joint_cut_units": unit_rows,
        })
    return comparison
