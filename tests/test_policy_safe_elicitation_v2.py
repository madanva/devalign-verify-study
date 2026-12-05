from __future__ import annotations

import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "experiments" / "policy_safe_elicitation_v2.json"
OUTPUT = ROOT / "data" / "heldout" / "policy_safe_elicitation_v2.json"
CATALOG = ROOT / "data" / "development" / "validation_plan_catalog_v2.json"


def test_policy_safe_elicitation_v2_artifact() -> None:
    assert OUTPUT.exists(), "Run scripts/reproduce_policy_safe_elicitation_v2.py before testing"
    after = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert after["source"]["config_sha256"] == hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    assert after["source"]["catalog_sha256"] == hashlib.sha256(CATALOG.read_bytes()).hexdigest()
    assert after["catalog_coverage"]["distinct_tasks"] == ["psf__requests-5414"]
    methods = {row["acquisition_method"] for row in after["slices"]}
    assert methods == {
        "random_without_replacement",
        "expected_information_gain",
        "expected_policy_regret_reduction",
        "policy_disagreement_with_answerability",
    }
    assert after["primary_paired_comparisons"]
    assert after["safe_compiler_risk_coverage"]["acquisition_method"] == (
        "policy_disagreement_with_answerability"
    )
    assert after["safe_compiler_risk_coverage"]["thresholds"]


def test_policy_safe_elicitation_v2_is_deterministic() -> None:
    if os.environ.get("DEVALIGN_RERUN_POLICY_SAFE_V2") != "1":
        # Full 500-replication factorial belongs on SK2 CPUs. Local pytest checks
        # the frozen artifact. Set DEVALIGN_RERUN_POLICY_SAFE_V2=1 to re-run.
        test_policy_safe_elicitation_v2_artifact()
        return
    assert OUTPUT.exists(), "Run scripts/reproduce_policy_safe_elicitation_v2.py before testing"
    before = OUTPUT.read_bytes()
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "reproduce_policy_safe_elicitation_v2.py"),
            "--workers",
            str(max(1, (os.cpu_count() or 2) - 2)),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Wrote" in completed.stdout
    after = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert after["source"]["config_sha256"] == hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    assert after["source"]["catalog_sha256"] == hashlib.sha256(CATALOG.read_bytes()).hexdigest()
    assert OUTPUT.read_bytes() == before
