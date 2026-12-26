"""Stepwise behavior forecasts and motif summaries for paired outgoing disconnections."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from numbers import Integral
from typing import TypedDict

import numpy as np

from effectome.experiments.continuous_behavior_rollouts import ContinuousBehaviorReadout, _artifact, _predict
from effectome.experiments.structural_mechanism import (
    AdditiveMechanism,
    MechanismRolloutConfig,
    _disconnected,
    _positive,
)
from effectome.workflows.celegans_rollout import _probabilities
from effectome.workflows.effectome_rollout import _validate_origins


class MotifSummary(TypedDict):
    probability: float
    entry_probability: float | None
    median_entry_seconds: float | None
    occupancy_seconds: float


def decoded_paths(
    model: AdditiveMechanism,
    initial: np.ndarray,
    origin: int,
    readout: ContinuousBehaviorReadout,
    config: MechanismRolloutConfig,
    *,
    output_width: int,
    disconnected: Sequence[int] = (),
) -> np.ndarray:
    """Return draw-by-future-step-by-output forecasts using the saved origin seed."""
    if not isinstance(config, MechanismRolloutConfig):
        raise ValueError("config must be a MechanismRolloutConfig")
    if type(output_width) is not int or output_width < 1:
        raise ValueError("output_width must be a positive integer")
    n_nodes = len(model.intercept)
    state = np.asarray(initial, dtype=float)
    if state.shape != model.state_shape or not np.isfinite(state).all():
        raise ValueError(f"initial observation or history must be finite with shape {model.state_shape}")
    _validate_origins(np.asarray([origin]), 1)

    removed = _disconnected(disconnected, n_nodes)
    if removed:
        weights = model.cross_weights.copy()
        weights[..., list(removed), :] = 0.0
        model = replace(model, cross_weights=weights)

    artifact = _artifact(readout)
    innovations = np.random.default_rng(np.random.SeedSequence([config.seed, int(origin)])).normal(
        size=(config.horizon, config.n_rollouts, n_nodes)
    )
    simulated = np.repeat(state[None], config.n_rollouts, axis=0)
    decoded = []
    for innovation in innovations:
        following = model.step(simulated, innovation)
        simulated = following if model.n_lags == 1 else np.concatenate(
            (simulated[..., 1:, :], following[..., None, :]), axis=-2,
        )
        following.setflags(write=False)
        decoded.append(_predict(readout, following, "behavior", output_width=output_width))
    if _artifact(readout) != artifact:
        raise ValueError("readout artifact changed during inference")
    return np.stack(decoded, axis=1)


def motif_summary(
    paths: np.ndarray,
    *,
    target: int,
    start: int,
    seconds_per_step: float,
) -> MotifSummary:
    """Summarize final probability and first entry and occupancy on modal paths.

    Decode each simulated frame to its highest-probability motif for entry and
    occupancy. The first future frame is one step after the observed start.
    """
    probabilities = np.asarray(paths, dtype=float)
    if probabilities.ndim != 3 or not probabilities.size:
        raise ValueError("paths must contain a nonempty draw-by-step-by-motif array")
    probabilities = _probabilities(probabilities, probabilities.shape)
    n_motifs = probabilities.shape[-1]
    if any(
        isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < n_motifs
        for index in (target, start)
    ):
        raise ValueError("target and start must be integer indices on the motif axis")
    dt = _positive(seconds_per_step, "seconds_per_step")

    in_target = probabilities.argmax(axis=-1) == target
    entry_probability = median_entry_seconds = None
    if target != start:
        entered = in_target.any(axis=1)
        entry_probability = float(entered.mean())
        if entered.any():
            first_steps = 1 + in_target[entered].argmax(axis=1)
            median_entry_seconds = float(np.median(first_steps) * dt)
    return {
        "probability": float(probabilities[:, -1, target].mean()),
        "entry_probability": entry_probability,
        "median_entry_seconds": median_entry_seconds,
        "occupancy_seconds": float(in_target.sum(axis=1).mean() * dt),
    }
