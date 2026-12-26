"""Registry wrappers for Tigramite causal discovery estimators."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import repeat
from typing import Any

import numpy as np

from ._window_workers import map_windows
from .base import ConnectivityConfig, ConnectivityEstimator
from .registry import register_connectivity


def _significant_lag_statistics(
    val_matrix: np.ndarray,
    p_matrix: np.ndarray,
    *,
    alpha: float,
    tau_min: int,
) -> np.ndarray:
    val = np.asarray(val_matrix, dtype=np.float64)
    pmat = np.asarray(p_matrix, dtype=np.float64)
    if not 1 <= tau_min < val.shape[2]:
        raise ValueError("directed PCMCI adapters require positive lags within tau_max")
    kept = (pmat[:, :, 1:] <= alpha) & (np.arange(1, val.shape[2]) >= tau_min)
    lagged = np.moveaxis(np.where(kept, val[:, :, 1:], 0.0), -1, 0)
    diagonal = np.arange(val.shape[0])
    lagged[:, diagonal, diagonal] = 0.0
    return lagged


def _strongest_lag(lagged: np.ndarray) -> np.ndarray:
    strongest = np.argmax(np.abs(lagged), axis=-3, keepdims=True)
    return np.take_along_axis(lagged, strongest, axis=-3).squeeze(axis=-3)


def _collapse_tigramite_results(
    val_matrix: np.ndarray,
    p_matrix: np.ndarray,
    *,
    alpha: float,
    tau_min: int,
) -> np.ndarray:
    return _strongest_lag(_significant_lag_statistics(val_matrix, p_matrix, alpha=alpha, tau_min=tau_min))


def _jpcmci_node_classification(
    n_variables: int, node_classification: dict[int, str] | None
) -> dict[int, str]:
    """Treat unspecified variables as system nodes; contexts require explicit labels."""
    if node_classification is None:
        return {i: "system" for i in range(n_variables)}
    valid_types = {"system", "time_context", "space_context", "time_dummy", "space_dummy"}
    if set(node_classification) != set(range(n_variables)):
        raise ValueError("node_classification must classify every variable by integer index")
    if not set(node_classification.values()) <= valid_types:
        raise ValueError(f"unknown JPCMCI+ node classification; expected one of {sorted(valid_types)}")
    return dict(node_classification)


def run_pcmciplus(segment: np.ndarray, config: ConnectivityConfig) -> dict[str, np.ndarray]:
    """Return the PCMCI+ graph, p-values, and statistics for one history."""
    try:
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PCMCI+ requires Tigramite in the active venv. Install it in `.venv` first."
        ) from exc

    x = np.asarray(segment, dtype=np.float64)
    minimum_sample = config.extra.get("min_reference_sample", 0)
    if type(minimum_sample) is not int or not 0 <= minimum_sample < len(x):
        raise ValueError("PCMCI+ min_reference_sample must be an integer within the history")
    reference_points = np.arange(minimum_sample, len(x)) if minimum_sample else None
    estimator = PCMCI(
        dataframe=pp.DataFrame(
            x, var_names=[str(i) for i in range(x.shape[1])], reference_points=reference_points,
        ),
        cond_ind_test=ParCorr(),
        verbosity=0,
    )
    results: dict[str, Any] = estimator.run_pcmciplus(
        tau_min=int(config.extra.get("tau_min", 1)),
        tau_max=max(1, config.max_lag),
        pc_alpha=config.extra.get("pc_alpha", config.alpha),
        **config.extra.get("run_kwargs", {}),
    )
    return {key: np.asarray(results[key]) for key in ("graph", "p_matrix", "val_matrix")}


def pcmciplus_windows(
    histories: Iterable[np.ndarray], config: ConnectivityConfig,
) -> Iterator[dict[str, np.ndarray]]:
    return map_windows(run_pcmciplus, histories, repeat(config))


@register_connectivity("pcmci")
class PCMCIConnectivity(ConnectivityEstimator):
    """Directed connectivity from PCMCI+."""

    directed = True
    weight_semantics = "signed_mci_dependence_statistic"

    def _estimate_lag_statistics(self, results: dict[str, np.ndarray]) -> np.ndarray:
        return _significant_lag_statistics(
            results["val_matrix"],
            results["p_matrix"],
            alpha=self.cfg.alpha,
            tau_min=int(self.cfg.extra.get("tau_min", 1)),
        )

    def estimate(self, segment: np.ndarray) -> np.ndarray:
        return _strongest_lag(self._estimate_lag_statistics(run_pcmciplus(segment, self.cfg)))

    def estimate_sequence(self, segments) -> np.ndarray:
        self._window_lagged = np.stack([
            self._estimate_lag_statistics(results)
            for results in pcmciplus_windows(segments.segments, self.cfg)
        ])
        return _strongest_lag(self._window_lagged)

    def _lagged_output(self) -> np.ndarray | None:
        return getattr(self, "_window_lagged", None)


@register_connectivity("jpcmci")
class JPCMCIConnectivity(ConnectivityEstimator):
    """JPCMCI+ wrapper for pooled recordings in notebook-style workflows."""

    directed = True
    weight_semantics = "signed_mci_dependence_statistic"

    def estimate(self, segment: np.ndarray) -> np.ndarray:
        try:
            from tigramite import data_processing as pp
            from tigramite.independence_tests.parcorr_mult import ParCorrMult
            from tigramite.jpcmciplus import JPCMCIplus
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "JPCMCI+ requires Tigramite with `tigramite.jpcmciplus` in the active venv."
            ) from exc

        tau_min = int(self.cfg.extra.get("tau_min", 1))
        recordings = self.cfg.extra.get("recordings")
        if recordings is None:
            recordings = {0: np.asarray(segment, dtype=np.float64)}
        elif not isinstance(recordings, dict):
            recordings = {idx: np.asarray(value, dtype=np.float64) for idx, value in enumerate(recordings)}
        first = next(iter(recordings.values()))
        estimator = JPCMCIplus(
            dataframe=pp.DataFrame(
                data=recordings,
                analysis_mode="multiple",
                vector_vars=self.cfg.extra.get("vector_vars"),
                var_names=self.cfg.extra.get("var_names", [str(i) for i in range(first.shape[1])]),
            ),
            cond_ind_test=ParCorrMult(significance="analytic"),
            node_classification=_jpcmci_node_classification(
                len(self.cfg.extra["vector_vars"]) if self.cfg.extra.get("vector_vars") else first.shape[1],
                self.cfg.extra.get("node_classification"),
            ),
            verbosity=0,
        )
        results = estimator.run_jpcmciplus(
            tau_min=tau_min,
            tau_max=max(1, self.cfg.max_lag),
            pc_alpha=self.cfg.extra.get("pc_alpha", self.cfg.alpha),
            **self.cfg.extra.get("run_kwargs", {}),
        )
        return _collapse_tigramite_results(
            results["val_matrix"],
            results["p_matrix"],
            alpha=self.cfg.alpha,
            tau_min=tau_min,
        )
