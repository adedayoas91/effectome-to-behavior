"""Check that refits observe only the selected held-out trial's trailing window."""

import numpy as np
import pytest

from synthetic.behavior_rollout_online import GENERATOR, HISTORY
from synthetic.csl_rollout_refit import _trailing_states
from synthetic.effectome_rollout import POOLED_STOP


def test_trailing_refits_use_no_future_or_adjacent_trial_data():
    width = HISTORY + GENERATOR.horizon + 2
    data = np.arange((POOLED_STOP + 2) * width).reshape(-1, width, 1)
    trials = np.array([POOLED_STOP + 1, POOLED_STOP, POOLED_STOP + 1])
    origins = np.array([HISTORY, HISTORY - 1, HISTORY - 1])
    expected = np.stack([
        data[trial, origin + 1 - HISTORY:origin + 1]
        for trial, origin in zip(trials, origins, strict=True)
    ])
    np.testing.assert_array_equal(_trailing_states(data, trials, origins, HISTORY), expected)
    data[:, HISTORY + 1:] = -1
    np.testing.assert_array_equal(_trailing_states(data, trials, origins, HISTORY), expected)


@pytest.mark.parametrize(
    ("trial", "origin", "message"),
    [
        (POOLED_STOP - 1, HISTORY - 1, "held-out"),
        (POOLED_STOP, HISTORY - 2, "boundary"),
        (POOLED_STOP, HISTORY + 2, "boundary"),
    ],
)
def test_trailing_refits_reject_invalid_origins(trial, origin, message):
    data = np.zeros((POOLED_STOP + 1, HISTORY + GENERATOR.horizon + 2, 1))
    with pytest.raises(ValueError, match=message):
        _trailing_states(data, np.array([trial]), np.array([origin]), HISTORY)
