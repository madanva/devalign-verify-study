from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "experiments" / "policy_safe_elicitation_v2.json"


def test_policy_safe_protocol_preserves_frozen_inputs() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    for source in config["frozen_inputs"].values():
        path = ROOT / source["path"]
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]


def test_policy_safe_protocol_registers_safety_and_failure_slices() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    compiler = config["safe_compiler"]
    assert compiler["primary_policy_probability_threshold"] == 0.9
    assert compiler["primary_maximum_regret"] == 0.05
    assert compiler["forbidden_action"] == "weaken_shared_residual_risk_ceiling"
    assert set(config["response_generators"]) == {
        "well_specified_bradley_terry",
        "bradley_terry_with_lapse",
        "deterministic_with_flip",
    }
    assert "per_response_generator" in config["minimum_reporting_slices"]
    assert "Report a null or negative comparison without retuning this manifest." in config[
        "failure_reporting"
    ]
