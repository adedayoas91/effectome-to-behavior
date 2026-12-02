"""Verify completed cross-estimator runs and inspect their saved comparisons."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from effectome.experiments.manifold_validation import _verify_artifacts
from effectome.workflows.resume import content_fingerprint


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Complete notebook 01 for this profile and RUN_ID.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _read_case(path: Path, signature: str | None = None) -> dict[str, Any]:
    case = _read_json(path)
    if signature is not None and case.get("signature") != signature:
        raise ValueError(f"{path} belongs to another cross-estimator protocol")
    artifacts = case.get("artifacts", {})
    if "curves.npz" not in artifacts:
        raise ValueError(f"{path} is missing the curve artifact digest")
    _verify_artifacts(path.parent, artifacts)
    return case


def _support(curves: np.lib.npyio.NpzFile, arm: str, scores: dict[str, Any]) -> np.ndarray:
    mask = curves[f"{arm}_support"]
    if (
        mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[0] != mask.shape[1]
        or not mask.size or np.diag(mask).any()
    ):
        raise ValueError(f"{arm} support must be a nonempty square boolean mask without self-edges")
    if int(mask.sum()) != scores["support_edges"]:
        raise ValueError(f"{arm} support disagrees with its saved edge count")
    return mask


def _scalar_fields(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if not isinstance(value, (list, dict))}


def review_csl_run(run_root: Path) -> dict[str, Any]:
    """Verify identities and curve digests, then return case-level review tables."""
    report = _read_json(run_root / "report.json")
    planned = report["planned_cases"]
    cases = report["cases"]
    if not report.get("execution_complete") or not (0 < planned == report["completed_cases"] == len(cases)):
        raise ValueError("The cross-estimator run is incomplete. Finish notebook 01 before reviewing it.")
    protocol = _read_json(run_root / "protocol.json")
    signature = protocol["signature"]
    selected_settings = {key: value for key, value in protocol.items() if key != "signature"}
    if (
        signature != content_fingerprint(selected_settings)
        or report["signature"] != signature
        or report["profile"] != protocol["profile"]
    ):
        raise ValueError("The run report and protocol disagree or the protocol digest is invalid")

    metrics, agreement, case_rows, unavailable = [], [], [], []
    method_counts = dict.fromkeys(protocol["methods"], 0)
    for case_id, record in sorted(cases.items()):
        relative = Path("cases") / case_id / "case.json"
        if not case_id or Path(case_id).name != case_id or record["metrics"] != relative.as_posix():
            raise ValueError(f"Invalid case path in run report: {case_id}")
        path = run_root / relative
        case = _read_case(path, signature)
        if (
            case_id != f"{case['scenario']}-{case['seed']}"
            or case["effect_origins"] != record["effect_origins"]
            or len(case["arms"]) != record["arms"]
            or case["unavailable"] != record["unavailable"]
        ):
            raise ValueError(f"{path} disagrees with its report entry")

        identity = {"case_id": case_id, "scenario": case["scenario"], "seed": case["seed"]}
        arms = case["arms"]
        with np.load(path.with_name("curves.npz"), allow_pickle=False) as curves:
            masks = {arm: _support(curves, arm, scores) for arm, scores in arms.items()}
        if len({mask.shape for mask in masks.values()}) != 1:
            raise ValueError(f"{path} support masks must use the same neuron axes")

        for method in method_counts:
            method_counts[method] += int(f"{method}_native" in arms)
        for arm, scores in arms.items():
            metrics.append({
                **identity, "arm": arm, "effect_origins": case["effect_origins"], **_scalar_fields(scores),
            })
        expected_pairs = set(combinations(sorted(arms), 2))
        observed_pairs = {(pair["left"], pair["right"]) for pair in case["arm_agreement"]}
        if observed_pairs != expected_pairs or len(case["arm_agreement"]) != len(expected_pairs):
            raise ValueError(f"{path} is missing arm agreement rows or contains duplicates")
        for pair in case["arm_agreement"]:
            left, right = masks[pair["left"]], masks[pair["right"]]
            shared = int(np.count_nonzero(left & right))
            union = int(np.count_nonzero(left | right))
            agreement.append({
                **identity, **_scalar_fields(pair),
                "graph_jaccard": shared / union if union else np.nan,
                "shared_edges": shared, "union_edges": union,
            })
        for method, reason in case["unavailable"].items():
            unavailable.append({**identity, "method": method, "reason": reason})
        case_rows.append({
            **identity, "case_path": path, "arms": tuple(arms),
            "units": tuple(dict.fromkeys([*case["unit_order"], *case["restoration_contrasts"]])),
        })

    if method_counts != report["method_coverage"]:
        raise ValueError("Saved case arms disagree with the run's method coverage")
    coverage = [
        {"method": method, "available_cases": count, "planned_cases": planned}
        for method, count in method_counts.items()
    ]
    return {
        "report": report, "protocol": protocol, "metrics": pd.DataFrame(metrics),
        "agreement": pd.DataFrame(agreement), "coverage": pd.DataFrame(coverage),
        "cases": pd.DataFrame(case_rows),
        "unavailable": pd.DataFrame(unavailable, columns=["case_id", "scenario", "seed", "method", "reason"]),
    }


def plot_csl_case(
    case_path: Path, *, left: str, right: str, unit: str, origin_index: int | None = None,
) -> Figure:
    """Plot two directed supports and their paired response at one saved origin.

    The default origin is the first simulator-active origin for the unit or
    its parent group. Use an explicit row index to inspect any saved origin.
    """
    case = _read_case(case_path)
    for arm in (left, right):
        if arm not in case["arms"]:
            raise ValueError(f"Arm {arm!r} is unavailable. Choose from {', '.join(case['arms'])}.")
    order = case["unit_order"]
    restoration = case["restoration_contrasts"].get(unit)
    group, kept = restoration[:2] if restoration is not None else (unit, unit)
    if kept not in order:
        raise ValueError(f"Unknown intervention unit {unit!r}")

    with np.load(case_path.with_name("curves.npz"), allow_pickle=False) as curves:
        active = curves["oracle_active"]
        if origin_index is None:
            if group in case["primary_units"]:
                eligible = np.flatnonzero(active[:, case["primary_units"].index(group)])
                origin_index = int(eligible[0]) if eligible.size else 0
            else:
                origin_index = 0
        if not 0 <= origin_index < len(active):
            raise ValueError(f"origin_index must be between 0 and {len(active) - 1}")
        trial = curves["origin_trials"][origin_index]
        sample = curves["origin_samples"][origin_index]
        masks = [_support(curves, arm, case["arms"][arm]) for arm in (left, right)]
        signal = []
        for name in (f"{left}_effects", f"{right}_effects", "oracle_effects"):
            effect = curves[name][origin_index]
            response = effect[order.index(kept)]
            if restoration is not None:
                response = response - effect[order.index(group)]
            signal.append(response)

    seconds = np.asarray(case["seconds"], dtype=float)
    if any(values.shape != (len(seconds), 2) or not np.isfinite(values).all() for values in signal):
        raise ValueError("Saved effect curves must be finite and aligned with the two behavioral coordinates")

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), layout="constrained")
    scenario = case["scenario"].replace("_", " ")
    fig.suptitle(f"{scenario} · seed {case['seed']} · trial {trial}, sample {sample}\n{unit}")
    for ax, arm, mask in zip(axes[0], (left, right), masks, strict=True):
        ax.imshow(mask, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set(title=f"{arm} · {int(mask.sum())} links", xlabel="Target neuron", ylabel="Source neuron")
        if len(mask) <= 16:
            ax.set(xticks=range(len(mask)), yticks=range(len(mask)))

    ylabel = "Cut minus intact" if restoration is None else "Restored minus group off"
    for index, ax in enumerate(axes[1]):
        ax.axhline(0, color="0.7", linewidth=1)
        ax.plot(seconds, signal[2][:, index], color="black", linewidth=2, label="Simulator")
        ax.plot(seconds, signal[0][:, index], color="#0072B2", linestyle="--", label=left)
        ax.plot(seconds, signal[1][:, index], color="#D55E00", linestyle=":", label=right)
        ax.set(title=f"Behavior coordinate {index + 1}", xlabel="Forecast lead (s)", ylabel=ylabel)
    axes[1, 0].legend(fontsize="small")
    return fig
