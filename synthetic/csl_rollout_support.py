"""Training-window support and matched density controls for cross-method rollouts."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from effectome.connectivity import ConnectivityConfig
from effectome.connectivity.native_gc import conventional_gc_runtime
from effectome.data_module.schema import Window
from effectome.experiments.behavior_transition_graphs import discover_transition_supports
from effectome.experiments.mechanism_validation import _write_json
from effectome.workflows.resume import content_fingerprint

logger = logging.getLogger(__name__)
METHOD_NAMES = (
    "conventional_cgc",
    "conventional_cgc_star",
    "fast_cgc",
    "fast_cgc_star",
    "pcmci",
)


def _pcmci_votes(
    histories: np.ndarray,
    windows: list[Window],
    method: ConnectivityConfig,
    evidence: Path,
    signature: str,
) -> np.ndarray:
    """Keep Tigramite's lag-one graph together with its underlying test results."""
    if method.max_lag != 1 or method.extra.get("tau_min", 1) != 1:
        raise ValueError("the rollout comparison requires PCMCI+ at lag one only")
    if method.absolute or method.threshold != 0:
        raise ValueError("PCMCI+ uses its native graph and p cutoff without magnitude filtering")
    if not 0 < method.alpha <= 1:
        raise ValueError("PCMCI+ alpha must be in (0, 1]")

    if evidence.is_file():
        saved = json.loads(evidence.read_text())
        if saved.get("signature") != signature:
            raise ValueError("PCMCI+ support evidence belongs to another study")
        return np.asarray(saved["support"])

    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    n_nodes = histories.shape[-1]
    expected_result_shape = (n_nodes, n_nodes, 2)
    window_evidence = []
    masks = []
    for history in histories:
        estimator = PCMCI(dataframe=pp.DataFrame(history), cond_ind_test=ParCorr(), verbosity=0)
        result = estimator.run_pcmciplus(
            tau_min=1,
            tau_max=1,
            pc_alpha=method.extra.get("pc_alpha", method.alpha),
            **method.extra.get("run_kwargs", {}),
        )
        graph = np.asarray(result["graph"])
        p_values = np.asarray(result["p_matrix"])
        statistics = np.asarray(result["val_matrix"])
        if any(value.shape != expected_result_shape for value in (graph, p_values, statistics)):
            raise ValueError("expected source-by-target-by-lag Tigramite evidence with tau0 and tau1")
        mask = (graph[:, :, 1] == "-->") & (p_values[:, :, 1] <= method.alpha)
        np.fill_diagonal(mask, False)
        masks.append(mask)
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
                "support_rule": "lag-one native directed edge and p <= alpha; self-edges excluded",
                "windows": window_evidence,
            },
        },
    )
    return votes


def _validate_votes(name: str, votes: np.ndarray, shape: tuple[int, ...]) -> None:
    if votes.dtype != np.bool_ or votes.shape != shape:
        raise ValueError(f"{name} must supply boolean support shaped (window, source, target)")
    if np.diagonal(votes, axis1=1, axis2=2).any():
        raise ValueError(f"{name} support must exclude self edges")


def collect_supports(
    histories: np.ndarray,
    windows: list[Window],
    methods: Mapping[str, ConnectivityConfig],
    fps: float,
    evidence_root: Path,
    signature: str,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Run each requested backend on the same training windows and retain its native evidence."""
    if (
        histories.ndim != 3 or not histories.size or histories.shape[1] < 3
        or not np.isfinite(histories).all()
        or len(windows) != len(histories)
        or any(window.stop - window.start != histories.shape[1] for window in windows)
    ):
        raise ValueError("expected finite, aligned training histories shaped (window, time>=3, neuron)")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if set(methods) - set(METHOD_NAMES):
        raise ValueError(f"unrecognized CSL method(s): {sorted(set(methods) - set(METHOD_NAMES))}")

    shape = (len(histories), histories.shape[-1], histories.shape[-1])
    votes: dict[str, np.ndarray] = {}
    unavailable: dict[str, str] = {}
    with conventional_gc_runtime():
        for name in METHOD_NAMES:
            if name not in methods:
                unavailable[name] = "method absent from the requested configuration"
                continue
            method = methods[name]
            evidence = evidence_root / f"{name}.json"
            method_signature = content_fingerprint((signature, histories, windows, method, fps))
            try:
                if method.name != name:
                    raise ValueError(f"configuration for {name} selects {method.name}")
                if name == "pcmci":
                    support = _pcmci_votes(
                        histories, windows, method.resolve(fps), evidence, method_signature,
                    )
                else:
                    support = discover_transition_supports(
                        histories, windows, method, fps, evidence, method_signature,
                    )
                _validate_votes(name, support, shape)
            except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                unavailable[name] = f"{type(error).__name__}: {error}"
                logger.warning("%s support unavailable: %s", name, error)
            else:
                votes[name] = support
    return votes, unavailable


def _degree_shuffle(mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Rotate targets between edges without changing any source or target degree."""
    shuffled = mask.copy()
    edges = np.argwhere(shuffled)
    if len(edges) < 2 or len(edges) == len(mask) * (len(mask) - 1):
        return shuffled, 0
    # Vary chain length to avoid a fixed parity on small sets of admissible masks.
    desired_swaps = int(rng.integers(5 * len(edges), 10 * len(edges) + 1))
    accepted = 0
    for attempt in range(20 * desired_swaps):
        # A three-edge rotation can move between opposite directed triangles,
        # where preserving both degree margins makes two-edge swaps impossible.
        n_edges = 3 if len(edges) >= 3 and attempt % 5 == 0 else 2
        indices = rng.choice(len(edges), n_edges, replace=False)
        sources, targets = edges[indices].T
        rotated = np.roll(targets, 1)
        if np.any(sources == rotated) or shuffled[sources, rotated].any():
            continue
        shuffled[sources, targets] = False
        shuffled[sources, rotated] = True
        edges[indices, 1] = rotated
        accepted += 1
        if accepted >= desired_swaps:
            break
    return shuffled, accepted


def build_masks(
    votes: Mapping[str, np.ndarray],
    *,
    native_frequency: float,
    relaxed_frequency: float,
    shuffle_count: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build native, density-matched, relaxed, dense and degree-preserving masks."""
    if not 0 < relaxed_frequency <= native_frequency <= 1:
        raise ValueError("require 0 < relaxed_frequency <= native_frequency <= 1")
    if type(shuffle_count) is not int or shuffle_count < 1:
        raise ValueError("shuffle_count must be a positive integer")
    if not votes:
        raise ValueError("at least one available method is required to determine the neuron axis")
    expected = next(iter(votes.values())).shape
    if len(expected) != 3 or not all(expected) or expected[1] != expected[2]:
        raise ValueError("votes must be shaped (window, source, target) with a nonempty square neuron axis")
    for name, support in votes.items():
        _validate_votes(name, support, expected)
    frequencies = {name: support.mean(axis=0) for name, support in votes.items()}

    masks = {f"{name}_native": frequency >= native_frequency for name, frequency in frequencies.items()}
    masks["dense"] = ~np.eye(expected[-1], dtype=bool)
    candidate_counts = {name: int(np.count_nonzero(frequency)) for name, frequency in frequencies.items()}
    metadata: dict[str, Any] = {
        "method_candidate_edges": candidate_counts,
        "matched_edge_count": None,
        "matched_unavailable": None,
        "matched_tie_break": "descending training vote count, then source index, then target index",
        "shuffle_diagnostics": {},
    }
    if "fast_cgc" not in frequencies:
        metadata["matched_unavailable"] = "fast_cgc is unavailable as the density and degree reference"
        return masks, metadata

    baseline = masks["fast_cgc_native"]
    matched_edges = min(int(baseline.sum()), *candidate_counts.values())
    metadata["matched_edge_count"] = matched_edges
    if matched_edges:
        for name, frequency in frequencies.items():
            sources, targets = np.nonzero(frequency)
            chosen = np.lexsort((targets, sources, -frequency[sources, targets]))[:matched_edges]
            mask = np.zeros_like(baseline)
            mask[sources[chosen], targets[chosen]] = True
            masks[f"{name}_matched"] = mask
    else:
        metadata["matched_unavailable"] = "the reference or an available method has zero eligible edges"

    masks["fast_cgc_relaxed"] = frequencies["fast_cgc"] >= relaxed_frequency
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    seen = {baseline.tobytes(): "fast_cgc_native"}
    for index in range(1, shuffle_count + 1):
        name = f"shuffle_{index}"
        mask, accepted = _degree_shuffle(baseline, rng)
        masks[name] = mask
        duplicate = seen.setdefault(mask.tobytes(), name)
        overlap = int(np.count_nonzero(mask & baseline))
        metadata["shuffle_diagnostics"][name] = {
            "accepted_swaps": accepted,
            "overlap_edges": overlap,
            "changed": overlap != int(baseline.sum()),
            "duplicate_of": None if duplicate == name else duplicate,
        }
    return masks, metadata

