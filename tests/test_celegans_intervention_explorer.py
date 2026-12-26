"""Regression tests for paired interventions on a saved worm forecast."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pytest

from effectome.data_module.schema import NeuralRecording, RecordingIdentity
from effectome.experiments.behavior_readout import FrozenDenseLayer
from effectome.experiments.behavior_rollout_timing_kernels import fit_timing_mechanisms, timing_forecasts
from effectome.experiments.behavior_transition_graphs import fit_transition_mechanism
from effectome.experiments.celegans_motif_readout import MotifReadout
from effectome.experiments.celegans_rollout_data import plan_worm
from effectome.experiments.mechanism_validation import _write_json
from effectome.experiments.structural_mechanism import AdditiveMechanism, MechanismRolloutConfig
from effectome.workflows.resume import content_fingerprint
from scripts import celegans_intervention_explorer as explorer_module

_WORM = 4
_ROIS = (2, 19, 41)


@dataclass(frozen=True)
class ForecastFixture:
    explorer: explorer_module.Explorer
    case: Path
    origin: np.ndarray
    neural: np.ndarray
    models: tuple[AdditiveMechanism, ...]
    readout: MotifReadout
    config: MechanismRolloutConfig
    factual: np.ndarray


def _paired_reference(
    initial: np.ndarray,
    model: AdditiveMechanism,
    readout: MotifReadout,
    config: MechanismRolloutConfig,
    origin: int,
    removed: tuple[int, ...] = (),
) -> np.ndarray:
    """Run the single-mechanism step reference using the saved per-origin seed."""
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, origin]))
    simulated = np.repeat(initial[None], config.n_rollouts, axis=0)
    target = []
    for step in range(config.horizon):
        simulated = model.step(simulated, rng.normal(size=simulated.shape), removed)
        if step >= config.horizon - config.target_length:
            target.append(readout.predict(simulated))
    return np.mean(target, axis=(0, 1))


@pytest.fixture
def saved_forecast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ForecastFixture:
    frames = 40
    motifs = ["forward", "pause", "reverse"]
    neural = np.random.default_rng(7).normal(size=(frames, len(_ROIS)))
    mean, scale = np.array([0.8, -0.1, 0.5]), np.array([2.0, 0.7, 0.4])
    recording = NeuralRecording(
        traces=(neural * scale + mean).T,
        time=np.arange(frames) / 2,
        coords=None,
        neuron_ids=np.array(_ROIS),
        behavior={"motif": np.arange(frames) % len(motifs)},
        fps=2.0,
        metadata={
            "state_names": motifs,
            "canonical_neuron_names": ["A", "B", "C"],
            "raw_neuron_names": ["ROI A", "ROI B", "ROI C"],
        },
        identity=RecordingIdentity(recording_id="worm-4-fixture"),
    )
    plan = plan_worm(
        recording,
        readout_fraction=0.35,
        training_end_fraction=0.65,
        history_seconds=2.0,
        discovery_seconds=3.0,
        discovery_stride_seconds=1.5,
        horizon_seconds=1.5,
        target_seconds=1.0,
        stride_seconds=1.5,
    )
    pooled_cross = np.array([[0.0, 0.75, 0.0], [0.0, 0.0, 0.22], [0.2, -0.7, 0.0]])
    pooled = AdditiveMechanism(
        np.array([0.2, -0.1, 0.3]),
        np.array([0.25, 0.3, 0.45]),
        pooled_cross,
        np.array([0.2, 0.4, 0.3]),
        pooled_cross != 0,
    )
    readout = MotifReadout(
        input_mean=np.zeros(len(_ROIS)),
        input_scale=np.ones(len(_ROIS)),
        layers=(
            FrozenDenseLayer(np.eye(len(_ROIS)), np.zeros(len(_ROIS)), "tanh"),
            FrozenDenseLayer(np.array([[0.6, 0.3, -0.8], [0.4, -0.7, 0.4]]), np.zeros(2), "tanh"),
            FrozenDenseLayer(np.array([[1.4, -0.2], [-0.5, 0.8], [0.3, -1.0]]), np.zeros(len(motifs))),
        ),
        n_classes=len(motifs),
        classes=(0, 1, 2),
        metadata={},
    )
    seed, draws, penalty = 100, 15, 0.8
    config = MechanismRolloutConfig(plan.horizon, plan.target_length, draws, seed + _WORM)
    selected = np.arange(len(plan.origins)) % 2 == 1
    models = tuple(
        fit_transition_mechanism(
            neural[origin - plan.history + 1 : origin + 1][None], pooled.support, penalty
        )
        if use_local
        else pooled
        for origin, use_local in zip(plan.origins, selected, strict=True)
    )
    factual = np.stack(
        [
            _paired_reference(neural[origin], model, readout, config, int(origin))
            for origin, model in zip(plan.origins, models, strict=True)
        ]
    )

    root = tmp_path / explorer_module.RUNS / "fixture-run"
    case_path = root / f"worm-{_WORM}" / "forecasts.json"
    inventory = {"worm_index": _WORM, "recording_id": recording.identity.recording_id}
    protocol = {
        "implementation": "test-code",
        "dataset_config_sha256": "test-data",
        "packages": {"numpy": np.__version__},
        "settings": {"rollout": {"seed": seed, "draws": draws, "ridge_alpha": penalty, "batch_size": 2}},
    }
    preflight = {
        "protocol": protocol,
        "worms": [inventory, {"worm_index": 5, "recording_id": "unfinished"}],
    }
    _write_json(root / explorer_module.PREFLIGHT, {**preflight, "signature": content_fingerprint(preflight)})
    case = {
        "signature": content_fingerprint((content_fingerprint(preflight), inventory)),
        "artifacts": {},
        "origins": plan.origins,
        "motif_names": motifs,
        "selected_local": selected,
        "readout": readout.to_dict(),
        "pooled_fit": asdict(pooled),
        "neural_scale": scale,
        "neural_mean": mean,
        "forecasts": {"selected": factual},
    }
    _write_json(case_path, case)
    monkeypatch.setattr(explorer_module, "_protocol", lambda *_: {**protocol, "settings": {"rollout": {}}})
    monkeypatch.setattr(explorer_module, "_collect_worm", lambda *_: (recording, plan))
    explorer = explorer_module.Explorer(tmp_path, root)
    return ForecastFixture(explorer, case_path, plan.origins, neural, models, readout, config, factual)


def test_explorer_inventory_exposes_only_finished_worm_and_recording_local_ids(saved_forecast):
    explorer = saved_forecast.explorer
    assert explorer.describe() == {
        "run_id": "fixture-run",
        "worms": [{"id": _WORM, "label": "worm-4-fixture"}],
    }
    data = explorer.worm(_WORM)
    assert data["motifs"] == ["forward", "pause", "reverse"]
    assert [neuron["id"] for neuron in data["neurons"]] == list(_ROIS)
    assert [neuron["outgoing_edges"] for neuron in data["neurons"]] == [1, 1, 2]
    assert [point["sample"] for point in data["origins"]] == saved_forecast.origin.tolist()
    assert [point["model"] for point in data["origins"]] == ["pooled", "local", "pooled"]


@pytest.mark.parametrize(("position", "model_name"), [(0, "pooled"), (1, "local")])
def test_explorer_group_cut_replays_one_joint_forecast(saved_forecast, position, model_name):
    trial = saved_forecast
    origin = int(trial.origin[position])
    baseline = trial.explorer.intervene(_WORM, origin, [])
    assert baseline["model"] == model_name
    assert baseline["removed_edges"] == 0
    np.testing.assert_allclose(baseline["factual"], trial.factual[position], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(baseline["disconnected"], baseline["factual"])
    np.testing.assert_array_equal(baseline["delta_pp"], np.zeros(3))
    model = trial.models[position]
    expected_edges = [
        [int(source), int(target), model.cross_weights[source, target]]
        for source, target in np.argwhere(model.support)
    ]
    np.testing.assert_allclose(baseline["effectome"], expected_edges, rtol=0, atol=1e-12)

    group = trial.explorer.intervene(_WORM, origin, [41, 2])
    expected = _paired_reference(
        trial.neural[origin], trial.models[position], trial.readout, trial.config, origin, (0, 2)
    )
    assert group["off"] == [2, 41]
    assert group["removed_edges"] == 3
    assert group["effectome"] == baseline["effectome"]
    np.testing.assert_array_equal(group["factual"], baseline["factual"])
    np.testing.assert_allclose(group["disconnected"], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(group["delta_pp"], 100 * (expected - trial.factual[position]), atol=1e-10)
    np.testing.assert_allclose(sum(group["delta_pp"]), 0, rtol=0, atol=1e-10)
    assert np.max(np.abs(group["delta_pp"])) > 0.01
    assert trial.explorer.intervene(_WORM, origin, [2, 41]) == group
    assert trial.explorer.intervene(_WORM, origin, []) == baseline


def test_explorer_replays_mixed_pooled_local_two_lag_forecasts_and_plot(saved_forecast):
    trial = saved_forecast
    replay = trial.explorer._worm(_WORM, None)
    case = json.loads(trial.case.read_text())
    mask = np.zeros((2, len(_ROIS), len(_ROIS)), dtype=bool)
    mask[0, 0, 1] = mask[1, 0, 2] = mask[1, 2, 1] = True
    training = replay.plan.training_stop
    penalty = trial.explorer.settings["rollout"]["ridge_alpha"]
    pooled, = fit_timing_mechanisms(trial.neural[:training][None], mask, penalty)
    assert pooled.n_lags == 2
    assert pooled.metadata["fit_pairs"] == training - 2
    assert np.array_equal(pooled.cross_weights != 0, mask)
    histories = np.stack([
        trial.neural[origin + 1 - replay.plan.history : origin + 1] for origin in trial.origin
    ])
    local = fit_timing_mechanisms(histories, mask, penalty)
    models = tuple(model if use_local else pooled for model, use_local in zip(
        local, case["selected_local"], strict=True,
    ))
    factual = timing_forecasts(
        models, histories[:, -2:], trial.origin, trial.readout, trial.config, output_width=3,
    )
    case["pooled_fit"] = asdict(pooled)
    case["forecasts"]["selected"] = factual
    _write_json(trial.case, case)

    explorer = explorer_module.Explorer(trial.explorer.repo, trial.explorer.run_root)
    for position, model in enumerate(models):
        origin = int(trial.origin[position])
        intact = explorer.intervene(_WORM, origin, [])
        intervention = explorer.intervene(_WORM, origin, [_ROIS[0]])
        assert intervention["removed_edges"] == 2
        assert len(intact["effectome_by_lag"]) == 2
        for lag, edges in enumerate(intact["effectome_by_lag"]):
            sources, targets = np.nonzero(mask[lag])
            np.testing.assert_array_equal(np.asarray(edges)[:, :2], np.column_stack((sources, targets)))
            np.testing.assert_allclose(
                np.asarray(edges)[:, 2], model.cross_weights[lag, sources, targets], atol=1e-12, rtol=0,
            )
        np.testing.assert_allclose(intact["factual"], factual[position], atol=1e-12, rtol=0)

        # Independently advance both lag slots using precisely the same innovations.
        rng = np.random.default_rng(np.random.SeedSequence([trial.config.seed, origin]))
        cross = model.cross_weights.copy()
        cross[:, 0, :] = 0.0
        previous, current = np.broadcast_to(histories[position, -2:, None], (2, trial.config.n_rollouts, 3))
        paths = []
        for _ in range(trial.config.horizon):
            following = (
                model.intercept + current * model.self_weights[0] + previous * model.self_weights[1]
                + np.tanh(current) @ cross[0] + np.tanh(previous) @ cross[1]
                + rng.normal(size=current.shape) * model.noise_scale
            )
            previous, current = current, following
            paths.append(trial.readout.predict(current))
        wanted = np.stack(paths[-trial.config.target_length:]).mean(axis=(0, 1))
        np.testing.assert_allclose(intervention["disconnected"], wanted, atol=1e-12, rtol=0)

    dynamics = explorer.dynamics(_WORM, int(trial.origin[0]), [_ROIS[0]], 1, exploratory=True)
    assert len(dynamics["timeline"]) == trial.config.horizon


def test_explorer_compares_estimator_artifacts_at_the_same_origin_and_roi(saved_forecast):
    trial = saved_forecast
    root = trial.explorer.run_root
    preflight_path = root / explorer_module.PREFLIGHT
    preflight = json.loads(preflight_path.read_text())
    del preflight["signature"]
    methods = ("pcmci", "fast_cgc", "conventional_cgc")
    preflight["protocol"]["methods"] = {name: {"name": name} for name in methods}
    signature = content_fingerprint(preflight)
    _write_json(preflight_path, {**preflight, "signature": signature})

    original = json.loads(trial.case.read_text())
    cross = trial.models[0].cross_weights.copy()
    cross[0] = 0
    alternative = AdditiveMechanism(
        trial.models[0].intercept, trial.models[0].self_weights, cross,
        trial.models[0].noise_scale, cross != 0,
    )
    factual_pcmci = np.stack([
        _paired_reference(trial.neural[origin], alternative, trial.readout, trial.config, int(origin))
        for origin in trial.origin
    ])
    inventory = preflight["worms"][0]
    method_cases = {
        "fast_cgc": original,
        "pcmci": {
            **original,
            "pooled_fit": asdict(alternative),
            "selected_local": np.zeros(len(trial.origin), dtype=bool),
            "forecasts": {"selected": factual_pcmci},
        },
    }
    for method, case in method_cases.items():
        _write_json(trial.case.parent / method / "forecasts.json", {
            **case,
            "signature": content_fingerprint((signature, inventory, method)),
            "method": method,
        })
    _write_json(trial.case.parent / "methods.json", {
        "signature": signature,
        "methods": [
            {"method": "fast_cgc", "status": "available"},
            {"method": "pcmci", "status": "available"},
            {"method": "conventional_cgc", "status": "unavailable", "reason": "Missing fixture backend"},
        ],
    })

    explorer = explorer_module.Explorer(trial.explorer.repo, root)
    worm = explorer.describe()["worms"][0]
    assert [entry["id"] for entry in worm["methods"]] == ["pcmci", "fast_cgc"]
    assert worm["unavailable_methods"] == [{
        "id": "conventional_cgc", "label": "Conventional c-GC", "reason": "Missing fixture backend",
    }]
    assert [entry["id"] for entry in explorer.worm(_WORM, "pcmci")["neurons"]] == list(_ROIS)
    assert explorer.worm(_WORM, "pcmci")["neurons"][0]["outgoing_edges"] == 0
    assert explorer.worm(_WORM, "fast_cgc")["neurons"][0]["outgoing_edges"] == 1

    origin = int(trial.origin[0])
    fast = explorer.intervene(_WORM, origin, [2])
    pcmci = explorer.intervene(_WORM, origin, [2], method="pcmci")
    assert fast == explorer.intervene(_WORM, origin, [2], method="fast_cgc")
    assert fast["method"] == "fast_cgc"
    assert pcmci["method"] == "pcmci"
    assert pcmci["origin"] == fast["origin"] == origin
    assert pcmci["off"] == fast["off"] == [2]
    assert pcmci["removed_edges"] == 0
    assert fast["removed_edges"] == 1
    assert pcmci["effectome"] == [edge for edge in fast["effectome"] if edge[0] != 0]
    np.testing.assert_array_equal(pcmci["delta_pp"], np.zeros(3))
    np.testing.assert_allclose(pcmci["factual"], factual_pcmci[0], rtol=0, atol=1e-12)
    assert np.max(np.abs(fast["delta_pp"])) > 0.01

    for method in ("conventional_cgc", "../forecasts.json"):
        with pytest.raises(ValueError, match="unavailable"):
            explorer.intervene(_WORM, origin, [2], method=method)


def test_explorer_rejects_unknown_and_ineligible_inputs(saved_forecast):
    explorer = saved_forecast.explorer
    origin = int(saved_forecast.origin[0])
    with pytest.raises(ValueError, match="completed forecasts"):
        explorer.worm(5)
    with pytest.raises(ValueError, match="held-out grid"):
        explorer.intervene(_WORM, origin + 1, [2])
    with pytest.raises(ValueError, match="not found"):
        explorer.intervene(_WORM, origin, [0])
    with pytest.raises(ValueError, match="at most once"):
        explorer.intervene(_WORM, origin, [2, 2])
    with pytest.raises(ValueError, match="at least one neuron"):
        explorer.dynamics(_WORM, origin, [], 0)
    with pytest.raises(ValueError, match="target motif"):
        explorer.dynamics(_WORM, origin, [2], 3)


def test_dynamics_qualifies_leads_and_compares_group_members_at_matched_origins(saved_forecast):
    explorer = saved_forecast.explorer
    origin = int(saved_forecast.origin[1])
    target = (origin % 3 + 1) % 3
    gated = explorer.dynamics(_WORM, origin, [41, 2], target)
    validation = gated["validation"]
    expected_steps = next(
        (i for i, lead in enumerate(validation["leads"]) if lead["model_brier"] >= lead["prevalence_brier"]),
        len(validation["leads"]),
    )
    assert validation["verified_steps"] == expected_steps
    assert len(gated["timeline"]) == expected_steps
    assert gated["exploratory"] is False

    full = explorer.dynamics(_WORM, origin, [2, 41], target, exploratory=True)
    assert full["exploratory"] is (expected_steps < saved_forecast.config.horizon)
    assert len(full["timeline"]) == saved_forecast.config.horizon
    terminal_points = full["timeline"][-saved_forecast.config.target_length :]
    saved = explorer.intervene(_WORM, origin, [2, 41])
    np.testing.assert_allclose(
        np.mean([point["all_on"] for point in terminal_points]), saved["factual"][target],
    )
    np.testing.assert_allclose(
        np.mean([point["group_off"] for point in terminal_points]), saved["disconnected"][target],
    )
    baseline, group, cut_a, cut_b, restore_a, restore_b = full["comparisons"]
    assert [row["kind"] for row in full["comparisons"]] == [
        "baseline", "group", "single", "single", "restore", "restore",
    ]
    assert restore_a["probability"] == cut_b["probability"]
    assert restore_b["probability"] == cut_a["probability"]
    assert restore_a["recovery_pp"] == pytest.approx(cut_b["delta_pp"] - group["delta_pp"])
    assert full["interaction_pp"] == pytest.approx(group["delta_pp"] - cut_a["delta_pp"] - cut_b["delta_pp"])
    assert baseline["entry_probability"] is not None
    assert full["matched"]["origins"] == int(np.count_nonzero(saved_forecast.origin % 3 == origin % 3))


def test_dynamics_hides_unqualified_results_and_handles_a_same_motif_single_cut(saved_forecast, monkeypatch):
    explorer = saved_forecast.explorer
    validation = explorer._lead_validation(_WORM, None)
    monkeypatch.setattr(
        explorer, "_lead_validation",
        lambda _index, _method: explorer_module.LeadValidation(
            validation.probabilities, validation.model_brier, validation.prevalence_brier, 0,
        ),
    )
    origin = int(saved_forecast.origin[0])
    blocked = explorer.dynamics(_WORM, origin, [2], origin % 3)
    assert blocked["timeline"] == blocked["comparisons"] == []
    assert blocked["matched"] is None
    full = explorer.dynamics(_WORM, origin, [2], origin % 3, exploratory=True)
    assert [row["kind"] for row in full["comparisons"]] == ["baseline", "group"]
    assert all(row["entry_probability"] is None for row in full["comparisons"])
    assert full["interaction_pp"] is None


def test_explorer_requires_parity_with_saved_factual_probabilities(saved_forecast):
    case_path = saved_forecast.case
    case = json.loads(case_path.read_text())
    case["forecasts"]["selected"][0] = [1.0, 0.0, 0.0]
    case_path.write_text(json.dumps(case))
    with pytest.raises(RuntimeError, match="saved factual forecast"):
        saved_forecast.explorer.intervene(_WORM, int(saved_forecast.origin[0]), [2])


def test_default_explorer_skips_newer_run_with_different_implementation(saved_forecast):
    original = saved_forecast.explorer
    latest = original.run_root.with_name("incompatible")
    preflight = json.loads((original.run_root / explorer_module.PREFLIGHT).read_text())
    preflight.pop("signature")
    preflight["protocol"]["implementation"] = "older-code"
    signature = content_fingerprint(preflight)
    _write_json(latest / explorer_module.PREFLIGHT, {**preflight, "signature": signature})
    latest_case = latest / saved_forecast.case.relative_to(original.run_root)
    _write_json(latest_case, {})
    os.utime(saved_forecast.case, (100, 100))
    assert explorer_module._open_explorer(original.repo).run_root == original.run_root
    with pytest.raises(ValueError, match="incompatible differs in implementation"):
        explorer_module._open_explorer(original.repo, latest)


def test_explorer_checks_saved_preflight_fingerprint(saved_forecast):
    original = saved_forecast.explorer
    path = original.run_root / explorer_module.PREFLIGHT
    tampered = json.loads(path.read_text())
    tampered["protocol"]["settings"]["rollout"]["seed"] += 1
    _write_json(path, tampered)
    with pytest.raises(ValueError, match="invalid preflight fingerprint"):
        explorer_module._open_explorer(original.repo, original.run_root)


def test_explorer_query_parsing():
    assert explorer_module._integer_query({"worm": ["4"]}, "worm") == 4
    assert explorer_module._off_query({}) == ()
    assert explorer_module._off_query({"off": [""]}) == ()
    assert explorer_module._off_query({"off": ["41,2"]}) == (2, 41)
    assert explorer_module._method_query({}) is None
    assert explorer_module._method_query({"method": ["pcmci"]}) == "pcmci"
    for method in ([""], ["legacy"], ["../forecasts.json"], ["pcmci", "fast_cgc"]):
        with pytest.raises(ValueError, match="available methods"):
            explorer_module._method_query({"method": method})
    for field in ([""], ["-1"], ["٣"], ["1", "2"], ["3.0"]):
        with pytest.raises(ValueError, match="valid worm integer"):
            explorer_module._integer_query({"worm": field}, "worm")
    for field in (["1,2,"], ["1,-2"], ["1,2", "3"]):
        with pytest.raises(ValueError, match="ROI IDs"):
            explorer_module._off_query({"off": field})
