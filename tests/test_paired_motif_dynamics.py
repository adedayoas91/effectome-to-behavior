"""Check time-resolved paths against saved terminal-window forecasts."""

import numpy as np
import pytest
from scipy.special import softmax

from effectome.experiments.behavior_rollout_timing_kernels import timing_forecasts
from effectome.experiments.structural_mechanism import AdditiveMechanism, MechanismRolloutConfig
from scripts.paired_motif_dynamics import decoded_paths, motif_summary


class _MotifReadout:
    def predict(self, states: np.ndarray) -> np.ndarray:
        return softmax(states, axis=-1)

    def to_dict(self) -> dict[str, str]:
        return {"type": "test_softmax"}

class _CoordinateReadout:
    def predict(self, states: np.ndarray) -> np.ndarray:
        return states[..., :2] - states[..., 2, None]

    def to_dict(self) -> dict[str, str]:
        return {"type": "test_coordinates"}


@pytest.mark.parametrize(("readout", "width"), [(_MotifReadout(), 3), (_CoordinateReadout(), 2)])
@pytest.mark.parametrize("disconnected", [(), (0, 2)])
def test_stepwise_draws_reproduce_saved_terminal_forecasts(
    readout: _MotifReadout | _CoordinateReadout, width: int, disconnected: tuple[int, ...],
) -> None:
    weights = np.array([[0.0, 0.6, -0.5], [0.1, 0.0, 0.0], [0.0, 0.3, 0.0]])
    model = AdditiveMechanism(
        np.array([0.1, 0.2, -0.1]),
        np.array([0.4, 0.2, 0.3]),
        weights,
        np.array([0.2, 0.3, 0.2]),
        weights != 0,
    )
    origin = 137
    state = np.array([0.6, 0.3, 0.1])
    config = MechanismRolloutConfig(horizon=5, target_length=3, n_rollouts=21, seed=95)
    paths = decoded_paths(
        model, state, origin, readout, config, output_width=width, disconnected=disconnected,
    )
    terminal = timing_forecasts(
        (model,),
        state[None, :],
        np.array([origin]),
        readout,
        config,
        output_width=width,
        disconnected=disconnected,
    )
    assert paths.shape == (21, 5, width)
    if isinstance(readout, _MotifReadout):
        np.testing.assert_allclose(paths.sum(axis=-1), 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        paths[:, -config.target_length :].mean(axis=1).mean(axis=0), terminal[0], rtol=0, atol=1e-15
    )
    np.testing.assert_array_equal(model.cross_weights, weights)


def test_motif_summary_distinguishes_first_entry_end_probability_and_occupancy() -> None:
    target_probability = np.array([[0.3, 0.7, 0.8], [0.6, 0.4, 0.7], [0.1, 0.2, 0.3]])
    paths = np.stack((1 - target_probability, target_probability), axis=-1)
    summary = motif_summary(paths, target=1, start=0, seconds_per_step=0.25)
    assert summary == pytest.approx({
        "probability": 0.6,
        "entry_probability": 2 / 3,
        "median_entry_seconds": 0.375,
        "occupancy_seconds": 1 / 3,
    })

    already_in_target = motif_summary(paths, target=1, start=1, seconds_per_step=0.25)
    assert already_in_target == {**summary, "entry_probability": None, "median_entry_seconds": None}

    no_entry = motif_summary(paths[-1:], target=1, start=0, seconds_per_step=0.25)
    assert no_entry == {
        "probability": 0.3,
        "entry_probability": 0.0,
        "median_entry_seconds": None,
        "occupancy_seconds": 0.0,
    }


def test_motif_summary_rejects_non_probabilities_and_invalid_indices() -> None:
    with pytest.raises(ValueError, match="finite probability vectors"):
        motif_summary(np.ones((1, 1, 2)), target=1, start=0, seconds_per_step=0.25)
    with pytest.raises(ValueError, match="integer indices"):
        motif_summary(np.full((1, 1, 2), 0.5), target=2, start=0, seconds_per_step=0.25)
