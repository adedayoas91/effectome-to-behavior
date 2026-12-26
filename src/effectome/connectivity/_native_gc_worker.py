"""Standalone transport for the official conventional GC package (no effectome imports).

Run with the Python environment pinned under tools/conventional-cgc. All windows
share one process to amortize the upstream Numba compiler startup. The worker
exports the native graph and its positive-lag decisions from fitted evidence.
"""

from __future__ import annotations

import importlib
import json
import sys
import traceback
from contextlib import redirect_stdout
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

_LAG_EVIDENCE = ("corr_", "pVal_corr_", "inv_corr_", "pVal_inv_corr_")


def _lag_support(
    evidence: dict[str, np.ndarray],
    support: np.ndarray,
    n_pasts: int,
    n_lags: int,
    alpha: float,
    beta: float,
) -> np.ndarray:
    if n_lags == 1:
        return support[None]
    n_neurons = support.shape[0]
    expected_shape = ((n_pasts + 1) * n_neurons, n_neurons)
    if any(name not in evidence or evidence[name].shape != expected_shape for name in _LAG_EVIDENCE):
        raise RuntimeError("conventional GC did not expose the expected lag-block evidence")
    corr, p_corr, inv_corr, p_inv_corr = (evidence[name] for name in _LAG_EVIDENCE)
    selected = slice(n_neurons, (n_lags + 1) * n_neurons)
    tested = np.logical_and(
        corr[selected] * (p_corr[selected] <= alpha),
        inv_corr[selected] * (p_inv_corr[selected] <= beta),
    )
    # The upstream merged export weights selected links by contemporaneous
    # correlation. Preserve its nonzero convention and exclude self-edges.
    lagged = tested.reshape(n_lags, n_neurons, n_neurons) & support
    if not np.array_equal(lagged.any(axis=0), support):
        raise RuntimeError("conventional GC lag evidence disagrees with the merged native graph")
    return lagged


def run_job(input_path: Path, output_path: Path, metadata_path: Path) -> None:
    with np.load(input_path, allow_pickle=False) as payload:
        segments = np.asarray(payload["segments"], dtype=np.float64)
        options = json.loads(str(payload["options"]))
    n_lags = options.get("n_lags", 1)
    n_pasts = options.get("n_pasts", n_lags)
    if type(n_lags) is not int or type(n_pasts) is not int or not 1 <= n_lags <= n_pasts:
        raise ValueError("conventional GC requires integer 1 <= n_lags <= n_pasts")
    module_name = options["upstream_module"]
    if module_name not in {"causalized_gc", "d_CSL"}:
        raise ValueError("conventional upstream_module must be causalized_gc or d_CSL")
    module = importlib.import_module(module_name)
    provenance = {
        "module": module_name, "module_file": module.__file__,
        "runtime_python": sys.executable, "runtime_version": sys.version,
    }
    distribution = "causalized-gc" if module_name == "causalized_gc" else "gc-extension"
    installed = metadata.distribution(distribution)
    provenance.update({"distribution": distribution, "version": installed.version})
    direct_url = installed.read_text("direct_url.json")
    if direct_url:
        provenance["direct_url"] = json.loads(direct_url)
    output: dict[str, Any] = {}
    matrices, lagged_matrices, windows = [], [], []
    for index, segment in enumerate(segments):
        seed = options["seed"] + index
        np.random.seed(seed)
        kwargs = {
            "n_perm": options["n_perm"], "n_pasts": n_pasts, "n_lags": n_lags,
            "temporal": True, "method": options["method"],
        }
        if module_name == "causalized_gc":
            kwargs.update({"backend": "cpu", "random_state": seed})
        elif kwargs["method"] == "cgc_star":
            kwargs["method"] = "fcgc"
        estimator = module.GcStar(**kwargs)
        estimator.fit(segment.T, verbose=options["verbose"])
        native = np.asarray(estimator.get_connectivity_matrix(
            simulation=True, alpha=options["alpha"], beta=options["beta"],
        ), dtype=np.float64)
        if native.shape != (segment.shape[1], segment.shape[1]) or not np.isfinite(native).all():
            raise RuntimeError("conventional native graph has invalid shape or nonfinite weights")
        support = native != 0
        np.fill_diagonal(support, False)
        matrices.append(support)
        native_key = f"window_{index}__native_matrix"
        output[native_key] = native
        evidence_keys = {"native_matrix": native_key}
        evidence = {}
        for name in (*_LAG_EVIDENCE, "conn_mat"):
            value = getattr(estimator, name, None)
            if value is not None:
                key = f"window_{index}__{name}"
                evidence[name] = output[key] = np.asarray(value)
                evidence_keys[name] = key
        lagged_matrices.append(
            _lag_support(evidence, support, n_pasts, n_lags, options["alpha"], options["beta"])
        )
        windows.append({
            "evidence_keys": evidence_keys,
            "requested_seed": seed,
            "seed_policy": "requested_only; upstream_CPU_threaded_NumPy/Numba_rng_not_controlled",
            "support_extraction": f"native_graph_nonzeros; simulation=True excludes tau0; n_lags={n_lags}",
            "n_lags": n_lags,
            "n_pasts": n_pasts,
        })
    output["matrices"] = np.stack(matrices).astype(np.float64)
    output["lagged_matrices"] = np.stack(lagged_matrices).astype(np.float64)
    np.savez(output_path, **output)
    metadata_path.write_text(json.dumps({"upstream_provenance": provenance, "windows": windows}))


def main() -> None:
    if sys.argv[1:] != ["--serve"]:
        run_job(*map(Path, sys.argv[1:]))
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("shutdown"):
                return
            with redirect_stdout(sys.stderr):
                run_job(*(Path(request[key]) for key in ("input", "output", "metadata")))
            response: dict[str, Any] = {"ok": True}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            response = {"ok": False, "error_type": type(error).__name__, "error": str(error)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
