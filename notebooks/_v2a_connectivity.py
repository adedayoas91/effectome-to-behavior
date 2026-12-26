"""Compare saved V2a graphs and outcome scores on a shared event table."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

METHOD_LABELS = {
    "cgc": "fastC-GC support + ridge VAR",
    "cgc_star": "fastC-GC* support + ridge VAR",
    "conventional_cgc": "Conventional c-GC",
    "conventional_cgc_star": "Conventional c-GC*",
    "fast_cgc": "fastC-GC",
    "fast_cgc_star": "fastC-GC*",
    "pcmci": "PCMCI+ (ParCorr)",
}


def compare_v2a_connectivity(
    report: Mapping[str, Any],
    evaluation_event: int,
    focus_roi: str | None = None,
    graph_lag: int | None = None,
) -> tuple[Figure, list[dict[str, Any]]]:
    """Plot fitted graph support and summarize every method at one held-out origin."""
    if graph_lag is not None and (type(graph_lag) is not int or graph_lag < 1):
        raise ValueError("GRAPH_LAG must be None or a positive integer in frames.")
    events = report["events"]
    heldout = events["evaluation_rows"]
    if not 0 <= evaluation_event < len(heldout):
        raise ValueError(f"Choose an evaluation event from 0 to {len(heldout) - 1}.")
    event = int(heldout[evaluation_event])
    origin = int(events["origins"][event])
    roi_ids = report["neuron_ids"]
    if focus_roi is not None and focus_roi not in roi_ids:
        raise ValueError(f"ROI {focus_roi!r} is absent from the saved recording.")
    focus = None if focus_roi is None else roi_ids.index(focus_roi)
    methods = report["methods"]
    columns = min(3, len(methods))
    rows = (len(methods) + columns - 1) // columns
    fig, grid = plt.subplots(rows, columns, squeeze=False, figsize=(4 * columns, 3.8 * rows))
    fig.set_layout_engine("constrained")
    sample = events["origin_samples"][event]
    seconds = float(events["origin_time_seconds"][event])
    lag_label = "all retained lags" if graph_lag is None else f"lag {graph_lag}"
    fig.suptitle(f"Held-out sample {sample} at {seconds:.2f} s · {lag_label}", weight="bold")
    axes = list(grid.flat)
    summary = []
    color_map = ListedColormap(["#f3f5f7", "#1a4f81"])
    for (name, result), ax in zip(methods.items(), axes[:len(methods)], strict=True):
        label = METHOD_LABELS.get(name, name)
        ax.set_title(label, fontsize=11, loc="left")
        if result["status"] != "available":
            ax.text(0.5, 0.5, "Fit unavailable", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            summary.append({"Method": label, "Status": result["reason"]})
            continue
        indices = np.flatnonzero(np.asarray(result["graph_anchor_indices"]) == origin)
        if len(indices) != 1 or "graph_matrices" not in result:
            raise ValueError(f"Saved {label} graph is missing or ambiguous at sample {sample}.")
        graph = np.asarray(result["graph_matrices"][int(indices[0])])
        if graph_lag is not None:
            lagged = result.get("lagged_graph_matrices")
            if lagged is None or graph_lag > np.shape(lagged)[1]:
                reason = f"Lag {graph_lag} unavailable"
                ax.text(0.5, 0.5, reason, ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                summary.append({"Method": label, "Status": reason})
                continue
            graph = np.asarray(lagged[int(indices[0])][graph_lag - 1])
        if graph.shape != (len(roi_ids), len(roi_ids)) or not np.isfinite(graph).all():
            raise ValueError(f"Saved {label} graph does not match the ordered neuron axes.")
        support = graph != 0
        np.fill_diagonal(support, False)
        directed = result["directed"]
        count = np.count_nonzero(support if directed else np.triu(support, 1))
        ax.imshow(support, cmap=color_map, vmin=0, vmax=1, interpolation="nearest")
        ax.set(xlabel="Target ROI index", ylabel="Source ROI index")
        if not directed:
            ax.set(xlabel="ROI index", ylabel="ROI index")
        row = {
            "Method": label,
            "Status": "Available",
            "Edge count at origin": int(count),
            "Held-out log-loss gain": result["prediction"]["log_loss_gain"],
            "Native weights": result["weight_semantics"],
        }
        if focus is not None:
            ax.add_patch(Rectangle((-0.5, focus - 0.5), len(roi_ids), 1, fill=False, edgecolor="#e27a29"))
            row["Focused ROI links"] = ", ".join(roi_ids[i] for i in np.flatnonzero(support[focus]))
        summary.append(row)
    for ax in axes[len(methods) :]:
        ax.set_axis_off()
    return fig, summary
