"""Explore fitted outgoing disconnections in a completed C. elegans rollout."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from numbers import Integral
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import numpy as np
from threadpoolctl import threadpool_limits

from effectome.data_module.schema import NeuralRecording
from effectome.experiments.behavior_rollout_timing_kernels import fit_timing_mechanisms, timing_forecasts
from effectome.experiments.celegans_motif_readout import MotifReadout
from effectome.experiments.celegans_rollout_data import WormPlan
from effectome.experiments.structural_mechanism import AdditiveMechanism, MechanismRolloutConfig
from effectome.workflows.celegans_rollout import (
    METHOD_LABELS,
    PREFLIGHT,
    _collect_worm,
    _histories,
    _probabilities,
    _protocol,
    _read,
    _read_forecast,
    _rollout_config,
    completed_methods,
)
from effectome.workflows.resume import content_fingerprint
from scripts.paired_motif_dynamics import decoded_paths, motif_summary

REPO = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).with_name("celegans_explorer")
RUNS = Path("outputs/celegans-rollout")
logger = logging.getLogger(__name__)


def _load_replay_preflight(repo: Path, run_root: Path) -> dict[str, Any]:
    frozen = _read(run_root / PREFLIGHT, "00_data_and_timing.ipynb")
    if not isinstance(frozen, dict) or not isinstance(frozen.get("protocol"), dict):
        raise ValueError(f"Run {run_root.name} has an invalid preflight.")
    content = {key: value for key, value in frozen.items() if key != "signature"}
    if frozen.get("signature") != content_fingerprint(content):
        raise ValueError(f"Run {run_root.name} has an invalid preflight fingerprint.")

    current = _protocol(repo)
    saved = frozen["protocol"]
    # Replay uses the saved settings and fitted support without repeating training.
    checks = {
        "implementation": "implementation",
        "dataset_config_sha256": "dataset configuration",
        "packages": "package versions",
    }
    changed = [
        label for key, label in checks.items()
        if content_fingerprint(saved.get(key)) != content_fingerprint(current[key])
    ]
    if changed:
        raise ValueError(
            f"Run {run_root.name} differs in {', '.join(changed)}. "
            "Use its original project environment or refit with a new RUN_ID starting from notebook 00."
        )
    return frozen


def _ordered_ids(values: Sequence[int]) -> tuple[int, ...]:
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 0 for value in values):
        raise ValueError("ROI IDs must be nonnegative integers.")
    result = tuple(sorted(map(int, values)))
    if len(set(result)) != len(result):
        raise ValueError("Choose each ROI at most once.")
    return result


@dataclass(frozen=True)
class WormReplay:
    recording: NeuralRecording
    plan: WormPlan
    neural: np.ndarray
    readout: MotifReadout
    pooled: AdditiveMechanism
    config: MechanismRolloutConfig
    selected: np.ndarray
    saved_probabilities: np.ndarray
    brier: dict[str, float] | None = None

    @classmethod
    def from_case(
        cls,
        recording: NeuralRecording,
        plan: WormPlan,
        config: MechanismRolloutConfig,
        case: dict[str, Any],
    ) -> WormReplay:
        if not np.array_equal(case["origins"], plan.origins):
            raise ValueError("Saved forecasts do not match the held-out origins in preflight.")
        if case["motif_names"] != recording.metadata["state_names"]:
            raise ValueError("Saved forecasts do not match the recording's motif vocabulary.")
        selected = np.asarray(case["selected_local"])
        if selected.shape != plan.origins.shape or selected.dtype != np.bool_:
            raise ValueError("Saved mechanism choices do not match the held-out forecast grid.")
        readout = MotifReadout.from_dict(case["readout"])
        if readout.n_classes != len(case["motif_names"]):
            raise ValueError("The motif readout width does not match the forecast vocabulary.")
        scale = np.asarray(case["neural_scale"], dtype=float)
        mean = np.asarray(case["neural_mean"], dtype=float)
        if (
            scale.shape != mean.shape
            or mean.shape != (recording.n_neurons,)
            or not np.isfinite(mean).all()
            or not np.all(np.isfinite(scale) & (scale > 0))
        ):
            raise ValueError("The forecast artifact has invalid training scales.")
        neural = (recording.traces.T.astype(float) - mean) / scale
        saved = _probabilities(case["forecasts"]["selected"], (len(plan.origins), readout.n_classes))
        brier = None
        if "actual_occupancy" in case and "training_prevalence" in case["forecasts"]:
            observed = _probabilities(case["actual_occupancy"], saved.shape)
            prevalence = _probabilities(case["forecasts"]["training_prevalence"], saved.shape)
            brier = {
                "selected": float(np.square(saved - observed).sum(axis=1).mean()),
                "training_prevalence": float(np.square(prevalence - observed).sum(axis=1).mean()),
            }
        return cls(
            recording, plan, neural, readout, AdditiveMechanism(**case["pooled_fit"]),
            config, selected, saved, brier,
        )

    @property
    def motifs(self) -> list[str]:
        return self.recording.metadata["state_names"]

    def model_at(self, position: int, ridge_alpha: float) -> AdditiveMechanism:
        return self.models_at(np.array([position]), ridge_alpha)[0]

    def models_at(self, positions: np.ndarray, ridge_alpha: float) -> tuple[AdditiveMechanism, ...]:
        local = self.selected[positions]
        if not local.any():
            return (self.pooled,) * len(positions)
        history = _histories(self.neural, self.plan.origins[positions[local]], self.plan.history)
        fitted = iter(fit_timing_mechanisms(history, self.pooled.support, ridge_alpha))
        return tuple(next(fitted) if selected else self.pooled for selected in local)

    def forecast(
        self, model: AdditiveMechanism, origin: int, disconnected: tuple[int, ...] = ()
    ) -> np.ndarray:
        history = self.neural[origin + 1 - model.n_lags : origin + 1]
        return timing_forecasts(
            (model,),
            model.initial_state(history)[None],
            np.array([origin]),
            self.readout,
            self.config,
            output_width=self.readout.n_classes,
            disconnected=disconnected,
        )[0]

    def paths(
        self, model: AdditiveMechanism, position: int, disconnected: tuple[int, ...] = ()
    ) -> np.ndarray:
        origin = int(self.plan.origins[position])
        history = self.neural[origin + 1 - model.n_lags : origin + 1]
        decoded = decoded_paths(
            model, model.initial_state(history), origin, self.readout, self.config,
            output_width=self.readout.n_classes, disconnected=disconnected,
        )
        return _probabilities(decoded, (self.config.n_rollouts, self.config.horizon, self.readout.n_classes))

    def metadata(self, index: int) -> dict[str, Any]:
        names = self.recording.metadata
        roi_ids = self.recording.neuron_ids.tolist()
        counts = self.pooled.support.reshape(-1, len(roi_ids), len(roi_ids)).sum(axis=(0, 2)).tolist()
        neurons = [
            {"id": roi, "name": name, "raw_name": raw, "outgoing_edges": count}
            for roi, name, raw, count in zip(
                roi_ids,
                names["canonical_neuron_names"],
                names["raw_neuron_names"],
                counts,
                strict=True,
            )
        ]
        samples = self.plan.origins
        coords = self.readout.encode(self.neural[samples]).tolist()
        recording_motif = self.recording.behavior["motif"]
        origins = [
            {
                "sample": int(sample),
                "seconds": float(self.recording.time[sample]),
                "model": "local" if local else "pooled",
                "code": code,
                "observed_motif": int(recording_motif[sample]),
            }
            for sample, local, code in zip(samples, self.selected, coords, strict=True)
        ]
        return {
            "id": index,
            "label": self.recording.identity.recording_id,
            "motifs": self.motifs,
            "neurons": neurons,
            "origins": origins,
        }


@dataclass(frozen=True)
class LeadValidation:
    probabilities: np.ndarray
    model_brier: np.ndarray
    prevalence_brier: np.ndarray
    verified_steps: int


class Explorer:
    """Read one run and replay its selected mechanism at held-out forecast origins."""

    def __init__(self, repo: Path, run_root: Path) -> None:
        self.repo = repo
        self.run_root = run_root
        self.preflight = _load_replay_preflight(repo, run_root)
        self.settings = self.preflight["protocol"]["settings"]
        self.inventory: dict[int, dict[str, Any]] = {}
        self.methods: dict[int, tuple[str | None, ...]] = {}
        self.unavailable_methods: dict[int, list[dict[str, str]]] = {}
        for item in self.preflight["worms"]:
            index = item["worm_index"]
            folder = run_root / f"worm-{index}"
            available = completed_methods(folder, self.preflight)
            if available:
                self.inventory[index] = item
                self.methods[index] = available
                report_path = folder / "methods.json"
                if report_path.is_file():
                    report = _read(report_path, "01_fit_and_forecast.ipynb")
                    if report["signature"] != self.preflight["signature"]:
                        raise ValueError(f"Worm {index} estimator report belongs to a different preflight.")
                    self.unavailable_methods[index] = [
                        {"id": row["method"], "label": METHOD_LABELS[row["method"]], "reason": row["reason"]}
                        for row in report["methods"]
                        if row["status"] == "unavailable" and row["method"] not in available
                    ]
        if not self.inventory:
            raise FileNotFoundError(
                f"No completed forecasts in {run_root}. Run 01_fit_and_forecast.ipynb first."
            )
        self._recording = lru_cache(maxsize=5)(self._load_recording)
        self._worm = lru_cache(maxsize=10)(self._load_worm)
        self._factual = lru_cache(maxsize=32)(self._replay_selected)
        self._lead_validation = lru_cache(maxsize=5)(self._validate_leads)

    def describe(self) -> dict[str, Any]:
        worms = []
        for index, inventory in self.inventory.items():
            entry: dict[str, Any] = {"id": index, "label": inventory["recording_id"]}
            if self.methods[index] != (None,):
                entry["methods"] = [
                    {"id": method, "label": METHOD_LABELS[method]}
                    for method in self.methods[index] if method is not None
                ]
                entry["unavailable_methods"] = self.unavailable_methods.get(index, [])
            worms.append(entry)
        return {"run_id": self.run_root.name, "worms": worms}

    def _select_method(self, index: int, method: str | None) -> str | None:
        available = self.methods.get(index)
        if not available:
            raise ValueError("Choose a worm with completed forecasts in this run.")
        if method is None:
            return "fast_cgc" if "fast_cgc" in available else available[0]
        if method not in available:
            raise ValueError(f"Estimator {method} is unavailable for worm {index}.")
        return method

    def _load_recording(self, index: int) -> tuple[NeuralRecording, WormPlan]:
        return _collect_worm(self.repo, self.inventory[index], self.preflight)

    def _load_worm(self, index: int, method: str | None) -> WormReplay:
        folder = self.run_root / f"worm-{index}"
        case = _read_forecast(folder, self.preflight, self.inventory[index], method)
        recording, plan = self._recording(index)
        return WormReplay.from_case(recording, plan, _rollout_config(plan, self.settings, index), case)

    def worm(self, index: int, method: str | None = None) -> dict[str, Any]:
        return self._worm(index, self._select_method(index, method)).metadata(index)

    def _replay_selected(
        self, index: int, position: int, method: str | None,
    ) -> tuple[AdditiveMechanism, np.ndarray]:
        worm = self._worm(index, method)
        model = worm.model_at(position, self.settings["rollout"]["ridge_alpha"])
        factual = worm.forecast(model, int(worm.plan.origins[position]))
        if not np.allclose(factual, worm.saved_probabilities[position], rtol=0, atol=1e-10):
            raise RuntimeError("The selected mechanism could not reproduce its saved factual forecast.")
        return model, factual

    def _selection(
        self, index: int, origin: int, off: Sequence[int], method: str | None,
    ) -> tuple[WormReplay, int, tuple[int, ...], tuple[int, ...]]:
        if isinstance(origin, bool) or not isinstance(origin, Integral):
            raise ValueError("Choose an integer forecast origin from the held-out grid.")
        origin = int(origin)
        worm = self._worm(index, method)
        origins = worm.plan.origins
        position = int(np.searchsorted(origins, origin))
        if position == len(origins) or origins[position] != origin:
            raise ValueError("Choose a forecast origin from the held-out grid.")
        selected_ids = _ordered_ids(off)
        lookup = {int(roi): position for position, roi in enumerate(worm.recording.neuron_ids)}
        missing = set(selected_ids) - lookup.keys()
        if missing:
            raise ValueError(f"Recording-local ROI IDs not found: {sorted(missing)}")
        removed = tuple(lookup[roi] for roi in selected_ids)
        return worm, position, selected_ids, removed

    def intervene(
        self, index: int, origin: int, off: Sequence[int], *, method: str | None = None,
    ) -> dict[str, Any]:
        method = self._select_method(index, method)
        worm, position, selected_ids, removed = self._selection(index, origin, off, method)
        origin = int(worm.plan.origins[position])
        model, factual = self._factual(index, position, method)
        disconnected = worm.forecast(model, origin, removed) if removed else factual
        edges_by_lag = [
            [[int(source), int(target), float(weights[source, target])]
             for source, target in np.argwhere(support)]
            for support, weights in zip(
                model.support.reshape(model.n_lags, *model.support.shape[-2:]),
                model.cross_weights.reshape(model.n_lags, *model.cross_weights.shape[-2:]),
                strict=True,
            )
        ]
        return {
            "worm": index,
            "origin": origin,
            "seconds": float(worm.recording.time[origin]),
            "model": "local" if worm.selected[position] else "pooled",
            "draws": worm.config.n_rollouts,
            "horizon_seconds": worm.config.horizon / worm.recording.fps,
            "target_seconds": worm.config.target_length / worm.recording.fps,
            "motifs": worm.motifs,
            "off": list(selected_ids),
            "method": method,
            "method_label": METHOD_LABELS[method or "fast_cgc"],
            "brier": worm.brier,
            "factual": factual.tolist(),
            "disconnected": disconnected.tolist(),
            "delta_pp": (100 * (disconnected - factual)).tolist(),
            "removed_edges": int(model.support[..., list(removed), :].sum()),
            "effectome": edges_by_lag[0],
            **({"effectome_by_lag": edges_by_lag} if model.n_lags > 1 else {}),
        }

    def _models(
        self, worm: WormReplay, positions: np.ndarray,
    ) -> Iterator[tuple[int, AdditiveMechanism]]:
        rollout = self.settings["rollout"]
        batch_size = rollout["batch_size"]
        for offset in range(0, len(positions), batch_size):
            batch = positions[offset : offset + batch_size]
            models = worm.models_at(batch, rollout["ridge_alpha"])
            yield from zip(map(int, batch), models, strict=True)

    def _validate_leads(self, index: int, method: str | None) -> LeadValidation:
        worm = self._worm(index, method)
        positions = np.arange(len(worm.plan.origins))
        probabilities = np.stack([
            worm.paths(model, position).mean(axis=0) for position, model in self._models(worm, positions)
        ])
        terminal = probabilities[:, -worm.config.target_length :].mean(axis=1)
        if not np.allclose(terminal, worm.saved_probabilities, rtol=0, atol=1e-10):
            raise RuntimeError("The time-resolved replay could not reproduce its saved factual forecasts.")
        observed = worm.recording.behavior["motif"]
        classes = worm.readout.n_classes
        steps = np.arange(1, worm.config.horizon + 1)
        targets = np.eye(classes)[observed[worm.plan.origins[:, None] + steps]]
        training_labels = observed[: worm.plan.readout_stop]
        prevalence = np.bincount(training_labels, minlength=classes) / len(training_labels)
        model_brier = np.square(probabilities - targets).sum(axis=-1).mean(axis=0)
        prevalence_brier = np.square(prevalence - targets).sum(axis=-1).mean(axis=0)
        failures = np.flatnonzero(model_brier >= prevalence_brier)
        verified_steps = int(failures[0]) if failures.size else worm.config.horizon
        return LeadValidation(probabilities, model_brier, prevalence_brier, verified_steps)

    def _matched_changes(
        self,
        worm: WormReplay,
        validation: LeadValidation,
        positions: np.ndarray,
        removed: tuple[int, ...],
        step: int,
        motif: int,
    ) -> dict[str, int | float]:
        intact = validation.probabilities[positions, step - 1, motif]
        changes = np.asarray([
            worm.paths(model, position, removed)[:, step - 1, motif].mean()
            for position, model in self._models(worm, positions)
        ]) - intact
        changes = 100 * np.where(np.abs(changes) < 1e-12, 0.0, changes)
        q25, median, q75 = np.quantile(changes, [0.25, 0.50, 0.75])
        return {
            "origins": len(positions),
            "median_delta_pp": float(median),
            "q25_delta_pp": float(q25),
            "q75_delta_pp": float(q75),
            "mean_delta_pp": float(changes.mean()),
            "target_probability_increased": int(np.count_nonzero(changes > 0)),
            "target_probability_decreased": int(np.count_nonzero(changes < 0)),
        }

    def dynamics(
        self, index: int, origin: int, off: Sequence[int], motif: int, *,
        exploratory: bool = False, method: str | None = None,
    ) -> dict[str, Any]:
        method = self._select_method(index, method)
        worm, position, selected_ids, removed = self._selection(index, origin, off, method)
        if not selected_ids:
            raise ValueError("Switch off at least one neuron to compare its effect.")
        if isinstance(motif, bool) or not isinstance(motif, Integral) or not 0 <= motif < len(worm.motifs):
            raise ValueError("Choose a target motif from the selected recording.")
        labels = worm.recording.behavior["motif"]
        origin = int(worm.plan.origins[position])
        starting = int(labels[origin])
        seconds_per_step = 1 / worm.recording.fps
        validation = self._lead_validation(index, method)
        steps = worm.config.horizon if exploratory else validation.verified_steps
        result: dict[str, Any] = {
            "worm": index,
            "origin": origin,
            "target_motif": worm.motifs[motif],
            "starting_motif": worm.motifs[starting],
            "exploratory": steps > validation.verified_steps,
            "validation": {
                "origins": len(worm.plan.origins),
                "verified_steps": validation.verified_steps,
                "leads": [
                    {"seconds": (step + 1) * seconds_per_step,
                     "model_brier": float(model), "prevalence_brier": float(prevalence)}
                    for step, (model, prevalence) in enumerate(
                        zip(validation.model_brier, validation.prevalence_brier, strict=True)
                    )
                ],
            },
            "timeline": [],
            "comparisons": [],
            "interaction_pp": None,
            "matched": None,
        }
        if not steps:
            return result

        model, _ = self._factual(index, position, method)
        intact = worm.paths(model, position)[:, :steps]
        disconnected = worm.paths(model, position, removed)[:, :steps]
        all_on_summary = motif_summary(
            intact, target=motif, start=starting, seconds_per_step=seconds_per_step,
        )
        group_summary = motif_summary(
            disconnected, target=motif, start=starting, seconds_per_step=seconds_per_step,
        )
        all_on_prob = all_on_summary["probability"]
        group_prob = group_summary["probability"]
        summaries = {(): all_on_summary, removed: group_summary}

        def comparison(kind: str, roi: int | None, cut: tuple[int, ...]) -> dict[str, Any]:
            if cut not in summaries:
                paths = worm.paths(model, position, cut)[:, :steps]
                summaries[cut] = motif_summary(
                    paths, target=motif, start=starting, seconds_per_step=seconds_per_step,
                )
            summary = summaries[cut]
            probability = summary["probability"]
            return {
                "kind": kind, "roi": roi, **summary,
                "delta_pp": 100 * (probability - all_on_prob),
                "recovery_pp": 100 * (probability - group_prob) if kind == "restore" else None,
            }

        comparisons = [comparison("baseline", None, ()), comparison("group", None, removed)]
        if len(removed) > 1:
            members = list(zip(selected_ids, removed, strict=True))
            singles = [comparison("single", roi, (row,)) for roi, row in members]
            comparisons.extend(singles)
            comparisons.extend(
                comparison("restore", roi, tuple(other for other in removed if other != row))
                for roi, row in members
            )
            if len(removed) == 2:
                single_changes = sum(row["delta_pp"] for row in singles)
                result["interaction_pp"] = comparisons[1]["delta_pp"] - single_changes

        other_starts = labels[worm.plan.origins] == starting
        result["timeline"] = [
            {"seconds": (step + 1) * seconds_per_step, "all_on": float(all_on),
             "group_off": float(group_off), "delta_pp": 100 * float(group_off - all_on)}
            for step, (all_on, group_off) in enumerate(
                zip(intact[:, :, motif].mean(axis=0), disconnected[:, :, motif].mean(axis=0), strict=True)
            )
        ]
        result["comparisons"] = comparisons
        result["matched"] = self._matched_changes(
            worm, validation, np.flatnonzero(other_starts), removed, steps, motif,
        )
        return result


def _integer_query(query: dict[str, list[str]], name: str) -> int:
    values = query.get(name, [])
    if len(values) != 1 or not values[0].isascii() or not values[0].isdigit() or len(values[0]) > 12:
        raise ValueError(f"Choose a valid {name} integer.")
    return int(values[0])


def _method_query(query: dict[str, list[str]]) -> str | None:
    values = query.get("method")
    if values is None:
        return None
    if len(values) != 1 or values[0] not in METHOD_LABELS:
        raise ValueError("Choose one estimator from the available methods.")
    return values[0]


def _off_query(query: dict[str, list[str]]) -> tuple[int, ...]:
    values = query.get("off", [""])
    if len(values) != 1:
        raise ValueError("Send one list of disconnected ROI IDs.")
    if not values[0]:
        return ()
    fields = values[0].split(",")
    if not all(field.isascii() and field.isdigit() and len(field) <= 12 for field in fields):
        raise ValueError("Use comma-separated integer ROI IDs.")
    return _ordered_ids(tuple(map(int, fields)))


def handler_for(explorer: Explorer) -> type[BaseHTTPRequestHandler]:
    """Serve the explorer and its read-only local JSON routes."""
    assets = {
        "/": ("text/html; charset=utf-8", (ASSETS / "index.html").read_bytes()),
        "/app.js": ("text/javascript; charset=utf-8", (ASSETS / "app.js").read_bytes()),
        "/app.css": ("text/css; charset=utf-8", (ASSETS / "app.css").read_bytes()),
    }

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, media: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                "img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
            self._send(status, "application/json; charset=utf-8", json.dumps(body, allow_nan=False).encode())

        def do_GET(self) -> None:
            port = cast(HTTPServer, self.server).server_port
            if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                self._json(HTTPStatus.FORBIDDEN, {"error": "Open the explorer using the local address."})
                return
            try:
                request = urlsplit(self.path)
                if request.path in assets:
                    self._send(HTTPStatus.OK, *assets[request.path])
                elif request.path == "/api/run":
                    self._json(HTTPStatus.OK, explorer.describe())
                elif request.path == "/api/worm":
                    query = parse_qs(request.query, keep_blank_values=True, max_num_fields=2)
                    self._json(HTTPStatus.OK, explorer.worm(
                        _integer_query(query, "worm"), _method_query(query),
                    ))
                elif request.path == "/api/intervene":
                    query = parse_qs(request.query, keep_blank_values=True, max_num_fields=4)
                    payload = explorer.intervene(
                        _integer_query(query, "worm"), _integer_query(query, "origin"), _off_query(query),
                        method=_method_query(query),
                    )
                    self._json(HTTPStatus.OK, payload)
                elif request.path == "/api/dynamics":
                    query = parse_qs(request.query, keep_blank_values=True, max_num_fields=6)
                    exploratory = _integer_query(query, "exploratory")
                    if exploratory not in (0, 1):
                        raise ValueError("Set exploratory to 0 or 1.")
                    self._json(HTTPStatus.OK, explorer.dynamics(
                        _integer_query(query, "worm"), _integer_query(query, "origin"), _off_query(query),
                        _integer_query(query, "motif"), exploratory=bool(exploratory),
                        method=_method_query(query),
                    ))
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
            except ValueError as error:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except (OSError, RuntimeError, KeyError) as error:
                logger.warning("Explorer request failed: %s", error)
                if not isinstance(error, (BrokenPipeError, ConnectionResetError)):
                    self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug(format, *args)

    return Handler


def _run_id(value: str) -> str:
    if not value.strip() or value in {".", ".."} or "/" in value or "\\" in value:
        raise argparse.ArgumentTypeError("Use the notebook RUN_ID alone, or --run-root for a directory.")
    return value


def _open_explorer(repo: Path, run_root: Path | None = None) -> Explorer:
    if run_root is not None:
        return Explorer(repo, run_root.resolve())

    root = repo / RUNS
    forecasts = sorted(
        (
            path
            for pattern in ("*/worm-*/forecasts.json", "*/worm-*/*/forecasts.json")
            for path in root.glob(pattern)
            if path.is_file()
        ),
        key=lambda path: (path.stat().st_mtime_ns, path.relative_to(root).parts[0]),
        reverse=True,
    )
    runs = dict.fromkeys(root / path.relative_to(root).parts[0] for path in forecasts)
    failures = []
    for run in runs:
        try:
            return Explorer(repo, run)
        except (OSError, ValueError) as error:
            failures.append(f"{run.name}: {error}")
    if failures:
        raise ValueError("Could not open a saved run.\n" + "\n".join(failures))
    raise FileNotFoundError(f"No fitted runs under {root}. Run notebooks 00 and 01 first.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group()
    run.add_argument(
        "--run-id",
        type=_run_id,
        help="notebook RUN_ID under outputs/celegans-rollout (default: latest replayable run)",
    )
    run.add_argument(
        "--run-root",
        type=Path,
        help="directory containing preflight.json and worm forecasts",
    )
    parser.add_argument("--port", type=int, default=8765, help="local HTTP port (0 chooses a free port)")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run_root = REPO / RUNS / args.run_id if args.run_id is not None else args.run_root
        explorer = _open_explorer(REPO, run_root)
        with (
            threadpool_limits(limits=1),
            HTTPServer(("127.0.0.1", args.port), handler_for(explorer)) as server,
        ):
            print(f"Open http://127.0.0.1:{server.server_port}/  ({explorer.run_root})", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
