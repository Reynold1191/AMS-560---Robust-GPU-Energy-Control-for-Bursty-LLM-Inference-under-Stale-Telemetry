"""Config-to-controller wiring and reproducible metadata for risk calibration."""

import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from config import ExperimentConfig, VERIFIED_CLOCKS_MHZ
from controllers import ControllerState, get_controller
from controllers.robust_delay_budget import RobustDelayBudgetController
from run_experiment import _save_run_metadata, build_parser, config_from_args, main

ROBUST_NAMES = ("robust", "robust_v1", "robust_no_age", "robust_no_budget", "oracle")
CLOCKS = list(VERIFIED_CLOCKS_MHZ)


@pytest.mark.parametrize("name", ROBUST_NAMES)
def test_default_thresholds_preserve_the_recorded_experiment_settings(name):
    cfg = ExperimentConfig()
    ctrl = get_controller(name, CLOCKS, cfg)
    assert (cfg.robust_high_risk_thresh, cfg.robust_low_risk_thresh) == (0.65, 0.30)
    assert (ctrl.high_risk_thresh, ctrl.low_risk_thresh) == (0.65, 0.30)


@pytest.mark.parametrize("name", ROBUST_NAMES)
def test_cli_overrides_reach_each_robust_variant(name):
    args = build_parser().parse_args([
        "--controller", name, "--robust-high-risk-thresh", "0.35",
        "--robust-low-risk-thresh", "0.20", "--slo-target", "5.0",
    ])
    cfg = config_from_args(args)
    ctrl = get_controller(name, CLOCKS, cfg)
    assert (ctrl.high_risk_thresh, ctrl.low_risk_thresh) == (0.35, 0.20)
    assert cfg.to_dict()["robust_high_risk_thresh"] == 0.35


def test_high_threshold_override_changes_a_real_policy_decision():
    state = ControllerState(slo_target_s=5.0, p95_latency_s=4.0,
                            queue_len=10, arrival_cv=1.0)
    default = get_controller("robust", CLOCKS, ExperimentConfig(slo_target_s=5.0))
    candidate = get_controller("robust", CLOCKS, ExperimentConfig(
        slo_target_s=5.0, robust_high_risk_thresh=0.35))
    assert default.decide(state, 2, min_dwell=0) == 2
    assert candidate.decide(state, 2, min_dwell=0) == 3
    assert candidate.last_reason.startswith("HIGH_RISK")


def test_low_threshold_override_controls_whether_a_reduction_is_allowed():
    state = ControllerState(slo_target_s=5.0, p95_latency_s=1.0,
                            queue_len=5, arrival_cv=1.0)
    default = get_controller("robust", CLOCKS, ExperimentConfig(slo_target_s=5.0))
    cautious = get_controller("robust", CLOCKS, ExperimentConfig(
        slo_target_s=5.0, robust_low_risk_thresh=0.20))
    assert default.decide(state, 2, min_dwell=0) == 1
    assert cautious.decide(state, 2, min_dwell=0) == 2


@pytest.mark.parametrize("high, low", [
    (0.30, 0.30), (0.20, 0.30), (1.01, 0.30), (0.65, -0.01),
    (float("nan"), 0.30), (0.65, float("nan")), (float("inf"), 0.30),
])
def test_invalid_thresholds_are_rejected_in_config_and_direct_construction(high, low):
    with pytest.raises(ValueError, match="0 <= low < high <= 1"):
        ExperimentConfig(robust_high_risk_thresh=high, robust_low_risk_thresh=low)
    with pytest.raises(ValueError, match="0 <= low < high <= 1"):
        RobustDelayBudgetController(CLOCKS, high_risk_thresh=high, low_risk_thresh=low)


def test_invalid_cli_settings_exit_before_model_loading(monkeypatch, capsys):
    worker = ModuleType("llm_worker")
    worker.load_model = Mock(side_effect=AssertionError("must not load a model"))
    monkeypatch.setitem(sys.modules, "llm_worker", worker)
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--robust-high-risk-thresh", "0.20"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "0 <= low < high <= 1" in capsys.readouterr().err
    worker.load_model.assert_not_called()


@pytest.mark.parametrize("name", ROBUST_NAMES + ("naive_slo", "static_high"))
def test_metadata_records_configured_and_effective_thresholds(tmp_path, name):
    cfg = ExperimentConfig(controller=name, results_dir=str(tmp_path), run_id=f"calib_{name}",
                           robust_high_risk_thresh=0.35, robust_low_risk_thresh=0.20)
    ctrl = get_controller(name, CLOCKS, cfg)
    path = _save_run_metadata(cfg, ctrl)
    with open(path, encoding="utf-8") as f:
        metadata = json.load(f)
    assert path.endswith(f"{cfg.run_id}_config.json")
    assert metadata["schema_version"] == 1
    assert metadata["config"]["run_id"] == cfg.run_id
    assert metadata["config"]["robust_high_risk_thresh"] == 0.35
    assert metadata["config"]["robust_low_risk_thresh"] == 0.20
    actual = metadata["effective_controller"]
    if name in ROBUST_NAMES:
        assert (actual["high_risk_thresh"], actual["low_risk_thresh"]) == (0.35, 0.20)
        assert actual["w_age"] == 0.35
    else:
        assert "high_risk_thresh" not in actual
        assert "low_risk_thresh" not in actual


def test_legacy_config_objects_without_threshold_fields_keep_defaults():
    values = ExperimentConfig().to_dict()
    del values["robust_high_risk_thresh"]
    del values["robust_low_risk_thresh"]
    ctrl = get_controller("robust", CLOCKS, SimpleNamespace(**values))
    assert (ctrl.high_risk_thresh, ctrl.low_risk_thresh) == (0.65, 0.30)
