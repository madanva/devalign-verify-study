"""Analyze the deidentified human preference study with fixed seeds."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "experiments" / "human_preference_study_v3.json"
MANIFEST_PATH = ROOT / "configs" / "experiments" / "human_preference_study_v3_manifest.json"
DESTINATION = ROOT / "data" / "heldout" / "human_preference_study_v3_analysis.json"
PUBLIC_DATA_PATH = ROOT / "data" / "heldout" / "human_preference_study_v3_public.json"


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _prior_probability(record: dict[str, object], model: dict[str, object]) -> float:
    grid = [float(value) for value in model["cost_sensitivity_grid"]]
    temperature = float(model["inverse_temperature"])
    impact = float(record["impact_score"])
    cost = float(record["extra_cost_units"])
    return statistics.fmean(
        _sigmoid(temperature * (impact - sensitivity * cost)) for sensitivity in grid
    )


def _predict_thorough_probability(
    *,
    impact: float,
    cost: float,
    grid: list[float],
    temperature: float,
    weights: list[float],
) -> float:
    return sum(
        weight * _sigmoid(temperature * (impact - sensitivity * cost))
        for sensitivity, weight in zip(grid, weights, strict=True)
    )


def _update_weights(
    *,
    weights: list[float],
    choice: str,
    impact: float,
    cost: float,
    grid: list[float],
    temperature: float,
) -> list[float]:
    if choice == "unsure":
        return weights
    likelihoods = [_sigmoid(temperature * (impact - sensitivity * cost)) for sensitivity in grid]
    if choice == "quick":
        likelihoods = [1.0 - likelihood for likelihood in likelihoods]
    updated = [weight * likelihood for weight, likelihood in zip(weights, likelihoods, strict=True)]
    normalizer = sum(updated)
    if normalizer <= 0:
        raise ValueError("Preference update has zero posterior mass")
    return [weight / normalizer for weight in updated]


def _replay_posterior(
    record: dict[str, object],
    *,
    grid: list[float],
    temperature: float,
    impact_encoding: list[float],
    initial_weights: list[float] | None = None,
) -> list[float]:
    weights = initial_weights or [1.0 / len(grid)] * len(grid)
    for item in record["elicitation_queries"]:
        impact = impact_encoding[int(item["impact_score"]) - 1]
        weights = _update_weights(
            weights=weights,
            choice=str(item["choice"]),
            impact=impact,
            cost=float(item["extra_cost_units"]),
            grid=grid,
            temperature=temperature,
        )
    return weights


def _heldout_log_loss(
    record: dict[str, object],
    *,
    grid: list[float],
    temperature: float,
    impact_encoding: list[float],
    weights: list[float],
) -> float | None:
    losses = []
    for item in record["heldout_queries"]:
        if item["choice"] == "unsure":
            continue
        probability = _predict_thorough_probability(
            impact=impact_encoding[int(item["impact_score"]) - 1],
            cost=float(item["extra_cost_units"]),
            grid=grid,
            temperature=temperature,
            weights=weights,
        )
        label = int(item["choice"] == "thorough")
        losses.append(_log_loss(probability, label))
    return statistics.fmean(losses) if losses else None


def _log_loss(probability: float, label: int) -> float:
    clipped = min(max(probability, 1e-9), 1.0 - 1e-9)
    return -(label * math.log(clipped) + (1 - label) * math.log(1 - clipped))


def _entropy(weights: list[float]) -> float:
    return -sum(weight * math.log(weight) for weight in weights if weight > 0)


def _bootstrap_mean_ci(values: list[float], seed: int = 3293) -> list[float] | None:
    if not values:
        return None
    rng = random.Random(seed)
    draws = sorted(statistics.fmean(rng.choice(values) for _ in values) for _ in range(10_000))
    return [draws[249], draws[9749]]


def _sign_test(values: list[float]) -> dict[str, object]:
    positive = sum(value > 0 for value in values)
    negative = sum(value < 0 for value in values)
    ties = len(values) - positive - negative
    n = positive + negative
    if n == 0:
        p_value = 1.0
    else:
        k = min(positive, negative)
        p_value = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {
        "positive": positive,
        "negative": negative,
        "ties": ties,
        "two_sided_exact_p": p_value,
    }


def _load(participant_ids: list[str]) -> list[dict[str, object]]:
    dataset = json.loads(PUBLIC_DATA_PATH.read_text(encoding="utf-8"))
    records_by_id = {record["participant_id"]: record for record in dataset["participants"]}
    missing = [
        participant_id for participant_id in participant_ids if participant_id not in records_by_id
    ]
    if missing:
        raise SystemExit(f"Missing public manifest participants: {missing}")
    return [records_by_id[participant_id] for participant_id in participant_ids]


def _participant_metrics(record: dict[str, object]) -> dict[str, object]:
    model = record["model"]
    heldout = [item for item in record["heldout_queries"] if item["choice"] != "unsure"]
    personalized_losses = []
    prior_losses = []
    personalized_brier = []
    prior_brier = []
    personalized_correct = []
    prior_correct = []
    selective_correct = []
    covered = 0
    for item in heldout:
        label = int(item["choice"] == "thorough")
        personalized = float(item["predicted_thorough_probability"])
        prior = _prior_probability(item, model)
        personalized_losses.append(_log_loss(personalized, label))
        prior_losses.append(_log_loss(prior, label))
        personalized_brier.append((personalized - label) ** 2)
        prior_brier.append((prior - label) ** 2)
        personalized_correct.append(int((personalized >= 0.5) == bool(label)))
        prior_correct.append(int((prior >= 0.5) == bool(label)))
        if item["compiled_action"] != "ask":
            covered += 1
            selective_correct.append(int(item["compiled_action"] == item["choice"]))
    all_choices = record["elicitation_queries"] + record["heldout_queries"]
    initial = [
        float(value) for value in record["elicitation_queries"][0]["posterior_weights_before"]
    ]
    final = [float(value) for value in record["final_posterior_weights"]]
    grid = [float(value) for value in model["cost_sensitivity_grid"]]
    return {
        "participant_id": record["participant_id"],
        "scored_heldout_choices": len(heldout),
        "heldout_coverage": len(heldout) / 2,
        "personalized_log_loss": statistics.fmean(personalized_losses)
        if personalized_losses
        else None,
        "shared_prior_log_loss": statistics.fmean(prior_losses) if prior_losses else None,
        "log_loss_improvement": statistics.fmean(prior_losses)
        - statistics.fmean(personalized_losses)
        if personalized_losses
        else None,
        "personalized_brier": statistics.fmean(personalized_brier) if personalized_brier else None,
        "shared_prior_brier": statistics.fmean(prior_brier) if prior_brier else None,
        "personalized_accuracy": statistics.fmean(personalized_correct)
        if personalized_correct
        else None,
        "shared_prior_accuracy": statistics.fmean(prior_correct) if prior_correct else None,
        "compiler_coverage": covered / 2,
        "compiler_selective_accuracy": statistics.fmean(selective_correct)
        if selective_correct
        else None,
        "posterior_entropy_reduction": _entropy(initial) - _entropy(final),
        "posterior_mean_cost_sensitivity": sum(
            sensitivity * weight for sensitivity, weight in zip(grid, final, strict=True)
        ),
        "unsure_response_rate": sum(item["choice"] == "unsure" for item in all_choices) / 6,
        "ratings": record["ratings"],
        "software_change_experience": record["background"]["software_change_experience"],
    }


def _sensitivity_analysis(
    records: list[dict[str, object]], config: dict[str, object]
) -> list[dict[str, object]]:
    model = config["preference_model"]
    grid = [float(value) for value in model["cost_sensitivity_grid"]]
    temperatures = [
        float(value)
        for value in config["prespecified_sensitivity_analyses"]["inverse_temperatures"]
    ]
    encodings = [
        [float(value) for value in encoding]
        for encoding in config["prespecified_sensitivity_analyses"]["impact_encodings"]
    ]
    settings = []
    for temperature in temperatures:
        for encoding in encodings:
            improvements = []
            for record in records:
                posterior = _replay_posterior(
                    record,
                    grid=grid,
                    temperature=temperature,
                    impact_encoding=encoding,
                )
                personalized = _heldout_log_loss(
                    record,
                    grid=grid,
                    temperature=temperature,
                    impact_encoding=encoding,
                    weights=posterior,
                )
                shared = _heldout_log_loss(
                    record,
                    grid=grid,
                    temperature=temperature,
                    impact_encoding=encoding,
                    weights=[1.0 / len(grid)] * len(grid),
                )
                if personalized is not None and shared is not None:
                    improvements.append(shared - personalized)
            settings.append(
                {
                    "inverse_temperature": temperature,
                    "impact_encoding": encoding,
                    "is_registered_primary_setting": (
                        temperature == float(model["inverse_temperature"])
                        and encoding == [1.0, 2.0, 3.0, 4.0]
                    ),
                    "n_participants": len(improvements),
                    "mean_log_loss_improvement": (
                        statistics.fmean(improvements) if improvements else None
                    ),
                    "participant_bootstrap_95_percent_ci": _bootstrap_mean_ci(improvements),
                    "exact_sign_test": _sign_test(improvements),
                }
            )
    return settings


def _exploratory_baselines(
    records: list[dict[str, object]], config: dict[str, object]
) -> dict[str, object]:
    model = config["preference_model"]
    grid = [float(value) for value in model["cost_sensitivity_grid"]]
    temperature = float(model["inverse_temperature"])
    encoding = [1.0, 2.0, 3.0, 4.0]
    personalized_vs_lopo = []
    personalized_vs_mismatched = []
    participant_rows = []
    for focal_index, focal in enumerate(records):
        personalized_weights = _replay_posterior(
            focal,
            grid=grid,
            temperature=temperature,
            impact_encoding=encoding,
        )
        personalized_loss = _heldout_log_loss(
            focal,
            grid=grid,
            temperature=temperature,
            impact_encoding=encoding,
            weights=personalized_weights,
        )
        lopo_weights = [1.0 / len(grid)] * len(grid)
        mismatched_losses = []
        for other_index, other in enumerate(records):
            if other_index == focal_index:
                continue
            lopo_weights = _replay_posterior(
                other,
                grid=grid,
                temperature=temperature,
                impact_encoding=encoding,
                initial_weights=lopo_weights,
            )
            other_weights = _replay_posterior(
                other,
                grid=grid,
                temperature=temperature,
                impact_encoding=encoding,
            )
            other_loss = _heldout_log_loss(
                focal,
                grid=grid,
                temperature=temperature,
                impact_encoding=encoding,
                weights=other_weights,
            )
            if other_loss is not None:
                mismatched_losses.append(other_loss)
        lopo_loss = _heldout_log_loss(
            focal,
            grid=grid,
            temperature=temperature,
            impact_encoding=encoding,
            weights=lopo_weights,
        )
        mismatched_loss = statistics.fmean(mismatched_losses) if mismatched_losses else None
        if personalized_loss is not None and lopo_loss is not None:
            personalized_vs_lopo.append(lopo_loss - personalized_loss)
        if personalized_loss is not None and mismatched_loss is not None:
            personalized_vs_mismatched.append(mismatched_loss - personalized_loss)
        participant_rows.append(
            {
                "participant_id": focal["participant_id"],
                "personalized_log_loss": personalized_loss,
                "leave_one_participant_out_population_log_loss": lopo_loss,
                "mean_mismatched_customer_log_loss": mismatched_loss,
            }
        )

    def summary(improvements: list[float]) -> dict[str, object]:
        return {
            "mean_log_loss_improvement": statistics.fmean(improvements),
            "participant_bootstrap_95_percent_ci": _bootstrap_mean_ci(improvements),
            "exact_sign_test": _sign_test(improvements),
        }

    return {
        "status": "exploratory_not_primary",
        "personalized_vs_leave_one_participant_out_population": summary(personalized_vs_lopo),
        "personalized_vs_mean_mismatched_customer": summary(personalized_vs_mismatched),
        "participants": participant_rows,
    }


def _context_response(records: list[dict[str, object]]) -> dict[str, object]:
    by_query: dict[str, dict[str, int]] = {}
    directional = {"more_thorough_for_customer": 0, "same": 0, "reverse": 0}
    for record in records:
        choices = {}
        for item in record["heldout_queries"]:
            query_id = str(item["query_id"])
            choice = str(item["choice"])
            choices[query_id] = choice
            counts = by_query.setdefault(query_id, {"quick": 0, "thorough": 0, "unsure": 0})
            counts[choice] += 1
        internal = choices.get("requests_internal_tool_heldout")
        customer = choices.get("requests_customer_service_heldout")
        if internal == "quick" and customer == "thorough":
            directional["more_thorough_for_customer"] += 1
        elif internal == customer:
            directional["same"] += 1
        else:
            directional["reverse"] += 1
    return {
        "heldout_choice_counts": by_query,
        "within_participant_direction": directional,
        "exact_paired_context_test": {
            "method": "two_sided_exact_mcnemar",
            "more_thorough_for_customer": directional["more_thorough_for_customer"],
            "more_thorough_for_internal": directional["reverse"],
            "two_sided_exact_p": _sign_test(
                [1.0] * directional["more_thorough_for_customer"]
                + [-1.0] * directional["reverse"]
            )["two_sided_exact_p"],
        },
        "interpretation": "Descriptive response to software context. The study does not identify a universal criticality policy.",
    }


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    records = _load(list(manifest["human_participant_ids"]))
    participants = [_participant_metrics(record) for record in records]
    scored = [row for row in participants if row["log_loss_improvement"] is not None]
    improvements = [float(row["log_loss_improvement"]) for row in scored]

    def mean_metric(name: str) -> float | None:
        values = [float(row[name]) for row in participants if row[name] is not None]
        return statistics.fmean(values) if values else None

    output = {
        "schema_version": "1.0",
        "experiment_id": "human_preference_study_v3_analysis",
        "n_participants": len(participants),
        "n_participants_with_scored_heldout_choice": len(scored),
        "statistical_unit": "participant",
        "primary": {
            "estimand": config["primary_estimand"],
            "mean_log_loss_improvement": statistics.fmean(improvements) if improvements else None,
            "participant_bootstrap_95_percent_ci": _bootstrap_mean_ci(improvements),
            "exact_sign_test": _sign_test(improvements),
        },
        "secondary": {
            name: mean_metric(name)
            for name in [
                "personalized_log_loss",
                "shared_prior_log_loss",
                "personalized_brier",
                "shared_prior_brier",
                "personalized_accuracy",
                "shared_prior_accuracy",
                "compiler_coverage",
                "compiler_selective_accuracy",
                "posterior_entropy_reduction",
                "posterior_mean_cost_sensitivity",
                "unsure_response_rate",
            ]
        },
        "prespecified_sensitivity_analysis": _sensitivity_analysis(records, config),
        "exploratory_baselines": _exploratory_baselines(records, config),
        "context_response": _context_response(records),
        "ratings": {
            name: statistics.fmean(float(row["ratings"][name]) for row in participants)
            if participants
            else None
            for name in ["clarity", "trust", "workflow_fit"]
        },
        "software_change_experience_counts": {
            level: sum(row["software_change_experience"] == level for row in participants)
            for level in ["never", "sometimes", "regularly"]
        },
        "participants": participants,
        "ready_for_pilot_table": len(participants) >= int(config["target_n"]),
        "interpretation_boundary": "Small convenience-sample pilot. Report participant-level paired outcomes and abstention. Do not interpret as population preference or patch-safety evidence.",
    }
    DESTINATION.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {DESTINATION}")
    print(f"humans={len(participants)} ready={output['ready_for_pilot_table']}")


if __name__ == "__main__":
    main()
