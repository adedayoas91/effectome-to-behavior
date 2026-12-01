"""Verify sign conventions, structural zero cuts, and descriptive agreement."""

import numpy as np
import pytest

from effectome.experiments.structural_mechanism import AdditiveMechanism, MechanismRolloutConfig
from effectome.workflows.effectome_rollout import forecast_mechanisms
from synthetic.csl_rollout_outcomes import compare_arms, evaluate_arm, score_arm


class _CoordinateReadout:
    def predict(self, states: np.ndarray) -> np.ndarray:
        return states[..., :2] - states[..., 2, None]

    def to_dict(self) -> dict[str, str]:
        return {"type": "test_coordinates"}


def test_stepwise_cut_averages_reverse_the_prior_terminal_effect_sign():
    weights = np.array([[0.0, 0.7, -0.4], [0.2, 0.0, 0.0], [0.0, 0.0, 0.0]])
    model = AdditiveMechanism(
        np.array([0.1, 0.0, 0.2]), np.full(3, 0.4), weights, np.full(3, 0.3), weights != 0,
    )
    states = np.array([[0.5, -0.1, 0.6], [0.6, 0.4, 0.2]])
    ids = np.array([23, 58])
    config = MechanismRolloutConfig(horizon=5, target_length=2, n_rollouts=12, seed=10)
    units = {"neuron:0": [0], "no_outgoing": [2], "pair": [0, 1], "reordered_pair": [1, 0]}
    mechanisms = [model, model]
    readout = _CoordinateReadout()

    factual, effects = evaluate_arm(mechanisms, states, ids, readout, config, units)
    reference = forecast_mechanisms(mechanisms, states, ids, readout, units, config)
    assert factual.shape == (2, 5, 2)
    assert effects.shape == (2, 4, 5, 2)
    np.testing.assert_allclose(factual[:, -2:].mean(axis=1), reference.factual, atol=1e-14)
    for column, unit in enumerate(units):
        np.testing.assert_allclose(effects[:, column, -2:].mean(axis=1), -reference.effects[unit], atol=1e-14)
    np.testing.assert_array_equal(effects[:, 1], 0)
    np.testing.assert_array_equal(effects[:, 2], effects[:, 3])
    np.testing.assert_array_equal(model.cross_weights, weights)
    with pytest.raises(ValueError, match="distinct nonnegative"):
        evaluate_arm(mechanisms, states, np.array([23, 23]), readout, config, units)


def test_score_keeps_missed_signs_and_separate_peak_eligibility():
    truth = np.array([[
        [[0.10, 0], [0.50, 0], [0.10, 0]],
        [[0, -0.8], [0, -0.1], [0, 0]],
        [[0, 0], [0, 0], [0, 0]],
    ]])
    effects = np.array([[
        [[0.10, 0], [0.01, 0], [0.40, 0]],
        [[0, 0], [0, 0], [0, 0]],
        [[0.20, 0], [0, 0], [0, 0]],
    ]])
    observed = np.zeros((1, 3, 2))
    factual = np.array([[[0.2, -0.2], [0.4, 0.0], [0.0, 0.0]]])
    active = np.array([[True, True, False]])
    cuts = np.array([[1, 0, 2]])
    stats = score_arm(factual, effects, observed, truth, active, cuts)
    assert stats["forecast_mae_by_step"] == pytest.approx([0.2, 0.2, 0.0])
    assert stats["all_effect_mae"] == np.abs(effects - truth).mean()
    assert stats["active_effect_mae"] == np.abs(effects - truth)[active].mean()
    assert stats["active_sign_targets"] == 5
    assert stats["active_sign_misses_below_floor"] == 3
    assert stats["active_sign_agreement"] == pytest.approx(0.4)
    assert stats["active_zero_cut_pairs"] == 1
    assert stats["active_peak_targets"] == 2
    assert stats["active_peak_eligible"] == 1
    assert stats["active_peak_step_mae"] == 1

    no_active = score_arm(factual, effects, observed, truth, np.zeros_like(active), cuts)
    assert no_active["active_effect_mae"] is None
    assert no_active["active_effect_mae_by_step"] is None
    assert no_active["active_sign_agreement"] is None
    assert no_active["active_peak_step_mae"] is None
    with pytest.raises(ValueError, match="zero-edge cut"):
        score_arm(factual, effects, observed, truth, active, np.zeros_like(cuts))


def test_cross_arm_comparison_excludes_structural_and_below_floor_agreement():
    a = np.array([[
        [[0.3, 0], [0.4, 0.02]],
        [[0.10, 0.02], [0.10, 0]],
        [[0, 0], [0, 0]],
        [[0, 0], [0, 0]],
    ]])
    b = np.array([[
        [[0.4, 0], [-0.3, 0.01]],
        [[0.04, 0.02], [0.01, 0.04]],
        [[0, -0.50], [0, 0]],
        [[0, 0], [0, 0]],
    ]])
    active = np.array([[True, True, True, True]])
    cuts = {"a": np.array([[1, 1, 0, 0]]), "b": np.array([[1, 1, 1, 0]])}
    (result,) = compare_arms({"a": a, "b": b}, active, cuts)
    assert result["active_pairs"] == 4
    assert result["joint_cut_pairs"] == 2
    assert result["joint_cut_joint_signal_components"] == 2
    assert result["joint_cut_one_arm_signal_components"] == 2
    assert result["joint_cut_sign_agreement"] == 0.5
    assert result["joint_cut_unit_count"] == 2
    assert result["joint_cut_unit_rank_agreement"] == pytest.approx(1.0)
    assert [row["unit_index"] for row in result["joint_cut_units"]] == [0, 1]

    (below_floor,) = compare_arms({"a": 0.01 * a, "b": 0.01 * b}, active, cuts)
    assert below_floor["joint_cut_sign_agreement"] is None
    assert below_floor["joint_cut_unit_rank_agreement"] is None
