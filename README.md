# DevAlign Verify

DevAlign Verify studies how coding agents should choose among allowed validation plans when people value validation cost and failure consequences differently. This release contains deidentified human-study data, analysis code, a simulated-user experiment, and reproducible figures.

This repository is the focused submission release of the broader DevAlign Verify project.

## Main findings

- Four adaptively selected choices predicted held-out validation preferences for eight of nine participants in an exploratory human study.
- Personalized models improved held-out prediction over both a shared prior and a leave-one-participant-out population model.
- In simulation, active selection helped most when feedback was scarce.

These findings concern stated validation preferences. They do not establish that a selected plan will detect every incorrect repair.

## Reproduce the results

Run the following commands from the repository root with Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-figures.txt
python scripts/reproduce_release.py
```

The final command regenerates the public human-study analysis and all four release figures.

| Result | Generated file |
| --- | --- |
| Study design | `outputs/figures/method_overview.png` |
| Participant results | `outputs/figures/human_results.png` |
| Preference estimates | `outputs/figures/sensitivity.png` |
| Active selection | `outputs/figures/elicitation_budget.png` |

## Validate the release

```bash
pytest -q \
  tests/test_human_preference_study_v3_release.py \
  tests/test_policy_safe_protocol.py \
  tests/test_policy_safe_elicitation_v2.py

ruff check \
  scripts/analyze_human_preference_study_v3.py \
  scripts/plot_release_figures.py \
  scripts/reproduce_release.py \
  scripts/reproduce_policy_safe_elicitation_v2.py \
  src/devalign_verify
```

## Optional simulation rerun

The release includes the result of the fixed-seed 500-replication simulated-user experiment. Recomputing that experiment requires substantially more CPU time.

```bash
DEVALIGN_GIT_COMMIT=692f2a63f14efa875a3e6bb782426a33cf21bdaa \
  python scripts/reproduce_policy_safe_elicitation_v2.py --workers 8
```

The commit override preserves the provenance field in the frozen simulation artifact. It does not affect the experiment or its random seeds.

## Repository structure

- `configs/` contains the fixed experiment configurations.
- `data/heldout/` contains deidentified study data and frozen experiment outputs.
- `outputs/figures/` contains the generated figures.
- `scripts/` contains analysis, simulation, figure, and reproduction entry points.
- `src/devalign_verify/` contains the preference model and policy code.
- `tests/` contains focused checks for the released study pipeline.

## Reproducibility and data handling

The analyses use fixed random seeds. Figure generation reads only the released analysis files. The release contains only deidentified study records. Participant labels are study identifiers and do not encode recruitment order.
