"""Progress reports cached and failed estimator fits as they finish."""

from types import SimpleNamespace

import numpy as np

from effectome.workflows import celegans_rollout


def test_forecast_worm_reports_cached_and_unavailable_fits(tmp_path, monkeypatch, caplog):
    inventory = {"worm_index": 0}
    methods = {"fast_cgc": {"name": "fast_cgc"}, "pcmci": {"name": "pcmci"}}
    frozen = {
        "signature": "test-preflight",
        "protocol": {
            "methods": methods,
            "settings": {"readout": {}, "rollout": {"support_frequency": 0.5}},
        },
    }
    cached = {"worm_index": 0, "method": "fast_cgc", "status": "available"}
    cache_path = celegans_rollout.forecast_path(tmp_path / "worm-0", "fast_cgc")
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("cached")
    monkeypatch.setattr(celegans_rollout, "_read_forecast", lambda *_args: {
        "fit_summary": cached, "readout": {},
    })
    recording = SimpleNamespace(
        traces=np.arange(20, dtype=float).reshape(2, 10),
        behavior={"motif": np.zeros(10, dtype=int)},
        metadata={"state_names": ["a", "b"]},
        fps=10.0,
    )
    plan = SimpleNamespace(
        readout_stop=2, training_stop=5,
        discovery_starts=np.array([5]), discovery_history=3,
    )
    monkeypatch.setattr(celegans_rollout, "_collect_worm", lambda *_args: (recording, plan))
    monkeypatch.setattr(celegans_rollout.MotifReadout, "from_dict", lambda *_args: object())

    def unavailable(*_args):
        raise RuntimeError("test fit failed")

    monkeypatch.setattr(celegans_rollout, "discover_pcmci_transition_supports", unavailable)
    progress = []
    with caplog.at_level("INFO", logger=celegans_rollout.__name__):
        rows = celegans_rollout._forecast_worm(
            tmp_path, tmp_path, inventory, frozen, on_fit=progress.append,
        )

    assert rows == progress
    assert [row["status"] for row in progress] == ["available", "unavailable"]
    assert progress[1]["reason"] == "RuntimeError: test fit failed"
    assert "reusing completed fast_cgc fit" in caplog.text
    assert "fitting pcmci on 1 training windows" in caplog.text
