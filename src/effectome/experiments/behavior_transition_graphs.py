"""One-sided support discovery and signed mechanism fitting for forecast origins."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from effectome.connectivity import ConnectivityConfig, ConnectivityFactory
from effectome.connectivity.pcmci import run_pcmciplus
from effectome.data_module.schema import Window, WindowedSegments

from .mechanism_validation import _write_json
from .structural_mechanism import AdditiveMechanism, _fit_equations, _pairs


def trailing_histories(
    neural: np.ndarray, origins: np.ndarray, length: int
) -> tuple[np.ndarray, list[Window]]:
    """Extract one window per origin, in trial-major order, including the origin."""
    if neural.ndim != 3 or origins.ndim != 2 or origins.shape[0] != len(neural):
        raise ValueError("origins must identify one matrix row per neural trial")
    if not origins.size or not np.issubdtype(origins.dtype, np.integer) or length < 3:
        raise ValueError("trailing windows need integer origins and at least three samples")
    if np.any(origins < length - 1) or np.any(origins >= neural.shape[1]):
        raise ValueError("a discovery history crosses a trial boundary")
    stop = origins.ravel() + 1
    trials = np.repeat(np.arange(len(neural)), origins.shape[1])
    columns = stop[:, None] - np.arange(length, 0, -1)
    histories = neural[trials[:, None], columns]
    raw_end = trials * neural.shape[1] + stop
    return histories, [Window(int(end - length), int(end)) for end in raw_end]


def _validate_window_support(matrices: np.ndarray, histories: np.ndarray, n_lags: int) -> np.ndarray:
    n_nodes = histories.shape[-1]
    lag_axis = (n_lags,) if n_lags > 1 else ()
    shape = (len(histories), *lag_axis, n_nodes, n_nodes)
    if matrices.shape != shape or not np.isin(matrices, [0, 1]).all():
        raise ValueError("native support does not match the window, lag, and neuron axes")
    if np.any(np.diagonal(matrices, axis1=-2, axis2=-1)):
        raise ValueError("native cross-neuron support must exclude self edges")
    return matrices.astype(bool, copy=False)


def discover_transition_supports(
    histories: np.ndarray,
    windows: list[Window],
    method: ConnectivityConfig,
    fps: float,
    evidence: Path,
    signature: str,
) -> np.ndarray:
    """Keep positive-lag support per window and retain the evidence."""
    resolved = method.resolve(fps)
    if evidence.is_file():
        saved = json.loads(evidence.read_text())
        if saved["signature"] != signature:
            raise ValueError("native support evidence belongs to another study")
        return _validate_window_support(np.asarray(saved["support"]), histories, resolved.max_lag)
    segments = WindowedSegments(
        segments=histories,
        windows=windows,
        behavior_per_window={},
        n_neurons=histories.shape[-1],
        fps=fps,
        metadata={"scope": "one_trailing_history_per_forecast_origin"},
    )
    series = ConnectivityFactory(resolved).run(segments)
    matrices = series.lagged_matrices if resolved.max_lag > 1 else series.matrices
    masks = _validate_window_support(np.asarray(matrices), histories, resolved.max_lag)
    _write_json(
        evidence,
        {
            "signature": signature,
            "support": masks,
            "raw_histories": [[window.start, window.stop] for window in windows],
            "native_diagnostics": series.diagnostics,
        },
    )
    return masks


def discover_pcmci_transition_supports(
    histories: np.ndarray,
    windows: list[Window],
    method: ConnectivityConfig,
    evidence: Path,
    signature: str,
) -> np.ndarray:
    """Keep Tigramite's positive-lag graph together with its test results."""
    if method.max_lag < 1 or method.extra.get("tau_min", 1) != 1:
        raise ValueError("the rollout comparison requires PCMCI+ positive lags starting at one")
    if method.absolute or method.threshold != 0:
        raise ValueError("PCMCI+ uses its native graph and p cutoff without magnitude filtering")
    if not 0 < method.alpha <= 1:
        raise ValueError("PCMCI+ alpha must be in (0, 1]")

    if evidence.is_file():
        saved = json.loads(evidence.read_text())
        if saved.get("signature") != signature:
            raise ValueError("PCMCI+ support evidence belongs to another study")
        return _validate_window_support(np.asarray(saved["support"]), histories, method.max_lag)

    n_nodes = histories.shape[-1]
    expected_result_shape = (n_nodes, n_nodes, method.max_lag + 1)
    diagonal = np.arange(n_nodes)
    window_evidence = []
    masks = []
    for history in histories:
        result = run_pcmciplus(history, method)
        graph = np.asarray(result["graph"])
        p_values = np.asarray(result["p_matrix"])
        statistics = np.asarray(result["val_matrix"])
        if any(value.shape != expected_result_shape for value in (graph, p_values, statistics)):
            raise ValueError("expected source-by-target-by-lag Tigramite evidence including tau0")
        selected = (graph[:, :, 1:] == "-->") & (p_values[:, :, 1:] <= method.alpha)
        mask = np.moveaxis(selected, -1, 0)
        mask[:, diagonal, diagonal] = False
        masks.append(mask[0] if method.max_lag == 1 else mask)
        window_evidence.append({"graph": graph, "p_matrix": p_values, "val_matrix": statistics})

    votes = np.stack(masks)
    _write_json(
        evidence,
        {
            "signature": signature,
            "support": votes,
            "raw_histories": [[window.start, window.stop] for window in windows],
            "native_diagnostics": {
                "backend": "PCMCI+ (ParCorr)",
                "tigramite_version": version("tigramite"),
                "axis_order": "source, target, lag",
                "support_rule": "positive-lag native directed edge and p <= alpha; self-edges excluded",
                "reported_lags": list(range(1, method.max_lag + 1)),
                "min_reference_sample": method.extra.get("min_reference_sample", 0),
                "windows": window_evidence,
            },
        },
    )
    return votes


def fit_transition_mechanism(histories: np.ndarray, support: np.ndarray, alpha: float) -> AdditiveMechanism:
    """Fit the shared signed additive readout with a prespecified penalty."""
    past, future = _pairs(histories)
    intercept, self_weights, cross = _fit_equations(past, future, support, alpha)
    residual = future - (intercept + past * self_weights + np.tanh(past) @ cross)
    return AdditiveMechanism(
        intercept,
        self_weights,
        cross,
        np.maximum(np.sqrt(np.mean(residual**2, axis=0)), 1e-6),
        support,
        {"fit_pairs": len(past), "ridge_alpha": alpha, "noise_source": "fitting_history_residual_rms"},
    )
