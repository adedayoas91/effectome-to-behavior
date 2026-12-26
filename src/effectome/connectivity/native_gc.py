"""Thin adapters for the four imported causalized-GC support estimators.

These adapters export upstream binary, positive-lag decisions. They neither fit
VAR coefficients nor provide a neural forecasting model. The conventional CPU
package runs in its own supported Python environment.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import tempfile
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from ._native_gc_runtime import conventional_gc_runtime, current_conventional_runtime
from ._window_workers import map_windows, window_worker_count
from .base import ConnectivityEstimator
from .predictive import PredictiveCapabilities
from .registry import register_connectivity

_EVIDENCE_ATTRIBUTES = (
    "marginal_statistic_", "marginal_effect_", "marginal_pvalue_",
    "conditional_statistic_", "conditional_effect_", "conditional_pvalue_",
    "conditional_evaluated_", "corr_", "pVal_corr_", "inv_corr_", "pVal_inv_corr_",
    "lag_score_", "lag_adjacency_", "decision_mask_",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _package_provenance(module: Any, distribution: str) -> dict[str, Any]:
    result: dict[str, Any] = {"module": module.__name__, "module_file": module.__file__}
    try:
        installed = metadata.distribution(distribution)
        result["distribution"] = distribution
        result["version"] = installed.version
        direct_url = installed.read_text("direct_url.json")
        if direct_url:
            result["direct_url"] = json.loads(direct_url)
    except metadata.PackageNotFoundError:
        result["version"] = "unavailable"
    return result


def _import_fastcgc() -> Any:
    try:
        return importlib.import_module("fastCGC")
    except ImportError as error:
        raise ImportError("install the project's pinned fastcgc dependency for native fast GC") from error


def _fit_fast_window(
    segment: np.ndarray, seed: int, *, options: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    module = _import_fastcgc()
    estimator = module.FastGcStar(
        n_perm=options["n_perm"], n_pasts=options["n_pasts"], n_lags=options["n_lags"], temporal=True,
        method=options["method"], parallel=False, random_state=seed,
        dependence_profile="linear", evaluation_policy="full",
    )
    estimator.fit(
        segment.T, verbose=options["verbose"],
        alpha=options["alpha"], beta=options["beta"],
    )
    native_matrix = estimator.get_connectivity_matrix(
        simulation=True, alpha=options["alpha"], beta=options["beta"],
    )
    # The public native lag mask avoids conflating edge scores with support.
    lagged = np.asarray(estimator.lag_adjacency_, dtype=bool)
    if lagged.shape != (options["n_pasts"] + 1, segment.shape[1], segment.shape[1]):
        raise RuntimeError("FastGcStar did not expose the expected lag-resolved native decisions")
    support = lagged[1:options["n_lags"] + 1].astype(np.float64)
    nodes = np.arange(segment.shape[1])
    support[:, nodes, nodes] = 0.0
    return support, {
        "native_matrix": np.asarray(native_matrix),
        "native_evidence": {
            name: getattr(estimator, name) for name in _EVIDENCE_ATTRIBUTES if hasattr(estimator, name)
        },
        "backend_metadata": getattr(estimator, "backend_metadata_", {}),
        "requested_seed": seed,
        "seed_policy": "upstream_FastGcStar_random_state",
        "minimum_attainable_shift_pvalue": 1.0 / (len(segment) - options["n_pasts"]),
    }


def _check_conventional_residuals(segments: np.ndarray, n_pasts: int, method: str) -> None:
    """Detect a saturated lag-one residual test before sending a multi-past CPU job."""
    _, length, nodes = segments.shape
    usable = length - n_pasts
    if n_pasts == 1 or nodes < 2:
        return
    # Source zero at lag one, target one at lag zero. Conventional c-GC also
    # removes the source's contemporaneous state from its conditioning set.
    removed = [1, nodes] if method == "cgc_star" else [0, 1, nodes]
    n_controls = (n_pasts + 1) * nodes - len(removed)
    if usable - n_controls - 1 >= 2:
        return
    for index, segment in enumerate(segments):
        shifted = np.concatenate([segment[n_pasts - lag:length - lag] for lag in range(n_pasts + 1)], axis=1)
        controls = np.delete(shifted, removed, axis=1)
        rank = int(np.linalg.matrix_rank(controls - controls.mean(axis=0)))
        residual_dimension = usable - rank - 1
        if residual_dimension < 2:
            raise ValueError(
                f"conventional GC conditioning is saturated in window {index}: "
                f"{usable} usable rows, centered rank {rank}, and {residual_dimension} residual "
                f"dimensions for a lag-one pair at n_pasts={n_pasts}"
            )


def _conventional_environment(root: Path) -> dict[str, str]:
    # Notebook inline backends belong to the parent environment.
    return {
        **os.environ,
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(root / "matplotlib"),
        "XDG_CACHE_HOME": str(root / "cache"),
    }


def _run_parallel_conventional(
    runtime: Path, worker: Path, requests: list[tuple[Path, Path, Path]],
) -> None:
    numerical_limits = dict.fromkeys((
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
    ), "1")
    children: list[tuple[subprocess.Popen[bytes], Path]] = []
    try:
        for request in requests:
            root = request[0].parent
            log_path = root / "worker.log"
            environment = {**_conventional_environment(root), **numerical_limits}
            with log_path.open("wb") as log:
                child = subprocess.Popen(
                    [str(runtime), str(worker), *map(str, request)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=environment,
                )
                children.append((child, log_path))
        for child, log_path in children:
            if child.wait():
                detail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(
                    "official conventional GC runtime failed; no estimator fallback was used:\n" + detail
                )
    finally:
        for child, _ in children:
            if child.poll() is None:
                child.kill()
        for child, _ in children:
            child.wait()


class _NativeGCConnectivity(ConnectivityEstimator):
    directed = True
    weighted = False
    weight_semantics = "binary_upstream_causal_support"
    conventional = False
    upstream_method = "cgc"

    @property
    def capabilities(self) -> PredictiveCapabilities:
        return PredictiveCapabilities(independent_window=True, neural_forecast=False)

    def _options(self) -> dict[str, Any]:
        if self.cfg.max_lag_seconds is not None and "lag_contract" not in self.cfg.extra:
            raise ValueError("resolve duration-based native GC lags with the recording fps first")
        if self.cfg.absolute:
            raise ValueError("native GC support requires absolute=False; its decisions are unsigned")
        if not 0.0 <= self.cfg.threshold <= 1.0:
            raise ValueError("a binary support threshold must lie in [0, 1]")
        n_lags = self.cfg.max_lag
        n_pasts = self.cfg.extra.get("n_pasts", n_lags)
        if type(n_lags) is not int or type(n_pasts) is not int or not 1 <= n_lags <= n_pasts:
            raise ValueError("native GC requires integer lag orders with 1 <= max_lag <= n_pasts")
        options: dict[str, Any] = {
            "alpha": float(self.cfg.alpha),
            "beta": float(self.cfg.extra.get("beta", 0.005)),
            "n_perm": int(self.cfg.extra.get("n_perm", 1000 if self.conventional else 0)),
            "seed": int(self.cfg.extra.get("seed", 0)),
            "verbose": int(self.cfg.extra.get("verbose", 0)),
            "method": self.upstream_method,
            "n_lags": n_lags,
            "n_pasts": n_pasts,
        }
        if not 0.0 <= options["alpha"] <= 1.0 or not 0.0 <= options["beta"] <= 1.0:
            raise ValueError("native GC alpha and beta must lie in [0, 1]")
        if options["n_perm"] < 0:
            raise ValueError("native GC n_perm must be nonnegative")
        if self.conventional and options["n_perm"] == 0:
            raise ValueError("conventional GC requires n_perm>=1 for its upstream permutation test")
        return options

    def _estimate_windows(self, values: np.ndarray) -> np.ndarray:
        options = self._options()
        segments = np.asarray(values, dtype=np.float64)
        if segments.ndim != 3 or segments.shape[0] < 1 or segments.shape[1] < 3:
            raise ValueError("native GC requires nonempty windows shaped (window, time>=3, neuron)")
        if not np.isfinite(segments).all():
            raise ValueError("native GC requires finite input; no local imputation is performed")
        usable_samples = segments.shape[1] - options["n_pasts"]
        if usable_samples < 2:
            raise ValueError("native GC requires at least two usable samples after n_pasts")
        if not self.conventional:
            # Upstream full circular-shift tests have minimum p=1/(T-n_pasts).
            # Reject impossible discovery thresholds instead of reporting a silent empty graph.
            minimum_pvalue = 1.0 / usable_samples
            if min(options["alpha"], options["beta"]) < minimum_pvalue:
                raise ValueError(
                    f"native fast GC thresholds are below the attainable complete-shift p-value "
                    f"floor {minimum_pvalue:.6g} for {segments.shape[1]} samples; "
                    "increase context length or use declared attainable thresholds"
                )
        if self.conventional:
            _check_conventional_residuals(segments, options["n_pasts"], options["method"])
            lagged = self._conventional_windows(segments, options)
        else:
            lagged = self._fast_windows(segments, options)
        if lagged.shape != (len(segments), options["n_lags"], segments.shape[2], segments.shape[2]):
            raise RuntimeError("upstream GC support does not align with window, lag, and neuron axes")
        if not np.isin(lagged, [0, 1]).all():
            raise RuntimeError("upstream GC adapter returned nonbinary support")
        self._window_lagged = lagged
        return lagged.any(axis=1).astype(np.float64)

    def estimate(self, segment: np.ndarray) -> np.ndarray:
        return self._estimate_windows(np.asarray(segment)[None, :, :])[0]

    def estimate_sequence(self, segments) -> np.ndarray:
        return self._estimate_windows(segments.segments)

    def _fast_windows(self, segments: np.ndarray, options: dict[str, Any]) -> np.ndarray:
        self._upstream_provenance = _package_provenance(_import_fastcgc(), "fastcgc")
        self._window_diagnostics = []
        matrices = []
        seeds = range(options["seed"], options["seed"] + len(segments))
        fit = partial(_fit_fast_window, options=options)
        for support, diagnostics in map_windows(fit, segments, seeds):
            matrices.append(support)
            self._window_diagnostics.append(_jsonable(diagnostics))
        return np.stack(matrices)

    def _conventional_windows(self, segments: np.ndarray, options: dict[str, Any]) -> np.ndarray:
        project_root = Path(__file__).resolve().parents[3]
        runtime = Path(self.cfg.extra.get(
            "runtime_python", project_root / "tools/conventional-cgc/.venv/bin/python"
        )).expanduser()
        if not runtime.is_file():
            raise FileNotFoundError(
                f"conventional GC runtime is missing: {runtime}. "
                "Install tools/conventional-cgc with its pinned upstream package; "
                "no fast-method fallback is used."
            )
        options["upstream_module"] = str(self.cfg.extra.get("upstream_module", "causalized_gc"))
        worker = Path(__file__).with_name("_native_gc_worker.py")
        with tempfile.TemporaryDirectory(prefix="effectome-native-cgc-") as directory:
            n_workers = min(len(segments), window_worker_count())
            requests = []
            offset = 0
            for index, chunk in enumerate(np.array_split(segments, n_workers)):
                root = Path(directory) / str(index)
                root.mkdir()
                input_path = root / "input.npz"
                chunk_options = {**options, "seed": options["seed"] + offset}
                np.savez(input_path, segments=chunk, options=np.asarray(json.dumps(chunk_options)))
                requests.append((input_path, root / "output.npz", root / "metadata.json"))
                offset += len(chunk)

            if n_workers == 1:
                request = requests[0]
                environment = _conventional_environment(request[0].parent)
                session = current_conventional_runtime()
                if session is None:
                    result = subprocess.run(
                        [str(runtime), str(worker), *map(str, request)],
                        capture_output=True, text=True, check=False, env=environment,
                    )
                    if result.returncode:
                        raise RuntimeError(
                            "official conventional GC runtime failed; no estimator fallback was used:\n"
                            + (result.stderr or result.stdout)[-4000:]
                        )
                else:
                    session.run(runtime, worker, *request, environment)
            else:
                _run_parallel_conventional(runtime, worker, requests)

            lagged = []
            self._window_diagnostics = []
            for _, output_path, metadata_path in requests:
                payload = json.loads(metadata_path.read_text())
                self._upstream_provenance = payload["upstream_provenance"]
                windows = payload["windows"]
                with np.load(output_path, allow_pickle=False) as output:
                    lagged.append(np.asarray(output["lagged_matrices"], dtype=np.float64))
                    for window in windows:
                        window["native_evidence"] = {
                            name: output[key].tolist()
                            for name, key in window.pop("evidence_keys").items()
                        }
                self._window_diagnostics.extend(windows)
        return np.concatenate(lagged, axis=0)

    def _lagged_output(self) -> np.ndarray | None:
        return getattr(self, "_window_lagged", None)

    def _diagnostics(self, segments, mats):
        diagnostics = super()._diagnostics(segments, mats)
        max_lag = self.cfg.max_lag
        diagnostics.update({
            "signed": False,
            "backend": "conventional_cgc" if self.conventional else "fastcgc",
            "support_variant": self.upstream_method,
            "support_kind": "native_upstream_decision",
            "primary_tau_policy": "lagged_only_tau_1" if max_lag == 1 else "lagged_only_tau_ge_1",
            "native_lag_selection": f"positive lags 1 through {max_lag}; self-edges excluded",
            "n_pasts": self.cfg.extra.get("n_pasts", max_lag),
            "n_lags": max_lag,
            "neural_forecast": False,
            "directed_drive_available": False,
            "upstream_provenance": self._upstream_provenance,
            "lag_resolved": self._window_diagnostics,
            "evidence_axis_convention": "rows=lag_block*neurons+source; columns=target",
        })
        return diagnostics

    def run(self, segments):
        series = super().run(segments)
        series.signed = False
        return series


__all__ = ["conventional_gc_runtime"]


@register_connectivity("fast_cgc")
class FastCGCConnectivity(_NativeGCConnectivity):
    """Imported FastGcStar marginal/conditional c-GC decisions."""


@register_connectivity("fast_cgc_star")
class FastCGCStarConnectivity(_NativeGCConnectivity):
    """Imported FastGcStar full-conditioning c-GC* decisions."""

    upstream_method = "fcgc"


@register_connectivity("conventional_cgc")
class ConventionalCGCConnectivity(_NativeGCConnectivity):
    """Official conventional CPU c-GC, imported in its supported environment."""

    conventional = True


@register_connectivity("conventional_cgc_star")
class ConventionalCGCStarConnectivity(_NativeGCConnectivity):
    """Official conventional CPU c-GC*, imported in its supported environment."""

    conventional = True
    upstream_method = "cgc_star"
