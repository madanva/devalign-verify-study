from __future__ import annotations

import json
from pathlib import Path
import re


ROOT = Path(__file__).parents[1]
PUBLIC_DATA_PATH = ROOT / "data" / "heldout" / "human_preference_study_v3_public.json"
ANALYSIS_PATH = ROOT / "data" / "heldout" / "human_preference_study_v3_analysis.json"
MANIFEST_PATH = ROOT / "configs" / "experiments" / "human_preference_study_v3_manifest.json"


def test_public_human_study_release_is_deidentified_and_reproducible() -> None:
    public_data = json.loads(PUBLIC_DATA_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    records = public_data["participants"]
    public_ids = [record["participant_id"] for record in records]

    assert public_ids == [f"P{index:02d}" for index in range(1, 10)]
    assert public_ids == manifest["human_participant_ids"]
    assert not re.search(r'"[A-Z0-9]{4}-[A-Z0-9]{4}"', json.dumps(public_data))

    forbidden = {
        "assignment_index",
        "collection_mode",
        "consent_acknowledged",
        "consent_version",
        "recorded_at_utc",
        "synthetic_dry_run",
    }
    assert all(forbidden.isdisjoint(record) for record in records)


def test_human_study_analysis_matches_release_manifest() -> None:
    analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assert analysis["n_participants"] == 9
    assert analysis["ready_for_pilot_table"] is True
    assert [row["participant_id"] for row in analysis["participants"]] == manifest[
        "human_participant_ids"
    ]
    assert len(analysis["prespecified_sensitivity_analysis"]) == 9
    assert analysis["context_response"]["exact_paired_context_test"] == {
        "method": "two_sided_exact_mcnemar",
        "more_thorough_for_customer": 5,
        "more_thorough_for_internal": 0,
        "two_sided_exact_p": 0.0625,
    }
