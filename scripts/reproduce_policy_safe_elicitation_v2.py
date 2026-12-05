"""Reproduce the simulated policy-safe preference elicitation experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import random
import statistics
import subprocess
import sys
from typing import Callable


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from devalign_verify.policy_safe_preference import (  # noqa: E402
    NuisanceAwarePosterior,
    compile_forced,
    compile_safe,
)
from devalign_verify.preference import (  # noqa: E402
    CertificateFeatures,
    PairwiseChoice,
    PreferencePoint,
    PreferenceQuery,
    utility,
)


CONFIG_PATH = ROOT / "configs" / "experiments" / "policy_safe_elicitation_v2.json"
CATALOG_PATH = ROOT / "data" / "development" / "validation_plan_catalog_v2.json"
DESTINATION = ROOT / "data" / "heldout" / "policy_safe_elicitation_v2.json"
RISK_CEILING = 0.15

_WORKER: dict[str, object] = {}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    override = os.environ.get("DEVALIGN_GIT_COMMIT")
    if override:
        return override.strip()
    stamp = ROOT / ".git_commit_override"
    if stamp.exists():
        return stamp.read_text(encoding="utf-8").strip()
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unavailable"


def _query(left: str, right: str, certificates: dict[str, CertificateFeatures]) -> PreferenceQuery:
    return PreferenceQuery(f"{left}__vs__{right}", certificates[left], certificates[right])


def _oracle_policy(truth: PreferencePoint, candidates: dict[str, CertificateFeatures]) -> str:
    return max(candidates, key=lambda name: (utility(candidates[name], truth), name))


def _true_regret(
    installed: str, truth: PreferencePoint, candidates: dict[str, CertificateFeatures]
) -> float:
    oracle = _oracle_policy(truth, candidates)
    return utility(candidates[oracle], truth) - utility(candidates[installed], truth)


def _heldout_metrics(
    posterior: NuisanceAwarePosterior,
    queries: list[PreferenceQuery],
    truth: PreferencePoint,
) -> tuple[float, float]:
    correct = 0
    log_loss = 0.0
    for query in queries:
        true_left = utility(query.left, truth) >= utility(query.right, truth)
        probability_left = posterior.choice_probability(query)
        correct += (probability_left >= 0.5) == true_left
        probability_true = probability_left if true_left else 1.0 - probability_left
        log_loss -= math.log(max(probability_true, 1e-12))
    return correct / len(queries), log_loss / len(queries)


def _parameter_error(posterior: NuisanceAwarePosterior, truth: PreferencePoint) -> float:
    mean = posterior.posterior_mean
    return math.hypot(mean.lambda_cost - truth.lambda_cost, mean.eta_evidence - truth.eta_evidence)


def _stable_unit(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _bt_probability(
    query: PreferenceQuery,
    truth: PreferencePoint,
    inverse_temperature: float,
    lapse_probability: float,
) -> float:
    difference = utility(query.left, truth) - utility(query.right, truth)
    if inverse_temperature * difference >= 0:
        base = 1.0 / (1.0 + math.exp(-inverse_temperature * difference))
    else:
        exponential = math.exp(inverse_temperature * difference)
        base = exponential / (1.0 + exponential)
    return lapse_probability * 0.5 + (1.0 - lapse_probability) * base


def _make_responder(
    kind: str,
    params: dict[str, float],
    truth: PreferencePoint,
    episode_key: str,
) -> Callable[[PreferenceQuery], str]:
    def respond(query: PreferenceQuery) -> str:
        draw = _stable_unit(f"{episode_key}:{query.query_id}")
        if kind == "well_specified_bradley_terry":
            probability = _bt_probability(query, truth, params["inverse_temperature"], 0.0)
            return "left" if draw < probability else "right"
        if kind == "bradley_terry_with_lapse":
            probability = _bt_probability(
                query,
                truth,
                params["inverse_temperature"],
                params["lapse_probability"],
            )
            return "left" if draw < probability else "right"
        if kind == "deterministic_with_flip":
            chosen = (
                "left"
                if utility(query.left, truth) >= utility(query.right, truth)
                else "right"
            )
            if draw < params["flip_probability"]:
                return "right" if chosen == "left" else "left"
            return chosen
        raise ValueError(f"Unknown response generator: {kind}")

    return respond


def _response_configs(config: dict[str, object]) -> list[tuple[str, dict[str, float]]]:
    rows: list[tuple[str, dict[str, float]]] = []
    generators = config["response_generators"]
    for temperature in generators["well_specified_bradley_terry"]["inverse_temperatures"]:
        rows.append(("well_specified_bradley_terry", {"inverse_temperature": float(temperature)}))
    for temperature in generators["bradley_terry_with_lapse"]["inverse_temperatures"]:
        for lapse in generators["bradley_terry_with_lapse"]["lapse_probabilities"]:
            rows.append(
                (
                    "bradley_terry_with_lapse",
                    {
                        "inverse_temperature": float(temperature),
                        "lapse_probability": float(lapse),
                    },
                )
            )
    for flip in generators["deterministic_with_flip"]["flip_probabilities"]:
        rows.append(("deterministic_with_flip", {"flip_probability": float(flip)}))
    return rows


def _build_posterior(config: dict[str, object], preference: dict[str, object], model: str):
    grid = preference["grid"]
    if model == "fixed_bradley_terry":
        settings = config["inference_models"]["fixed_bradley_terry"]
        return NuisanceAwarePosterior.rectangular(
            grid["lambda_cost"],
            grid["eta_evidence"],
            (settings["inverse_temperature"],),
            (settings["lapse_probability"],),
        )
    if model == "nuisance_aware_grid":
        settings = config["inference_models"]["nuisance_aware_grid"]
        return NuisanceAwarePosterior.rectangular(
            grid["lambda_cost"],
            grid["eta_evidence"],
            settings["inverse_temperatures"],
            settings["lapse_probabilities"],
        )
    raise ValueError(f"Unknown inference model: {model}")


def _load_catalogs(
    preference: dict[str, object],
    catalog: dict[str, object],
    certificates: dict[str, CertificateFeatures],
) -> dict[str, list[PreferenceQuery]]:
    unique = [
        _query(left, right, certificates)
        for left, right in preference["elicitation_queries"]
    ]
    plans = {plan["plan_id"]: plan for plan in catalog["plans"]}
    feasible = []
    for pair in catalog["query_pairs"]:
        left = plans[pair["left_plan_id"]]
        right = plans[pair["right_plan_id"]]
        feasible.append(
            PreferenceQuery(
                pair["query_id"],
                CertificateFeatures(
                    left["residual_risk"],
                    left["normalized_cost"],
                    left["discriminating_evidence"],
                ),
                CertificateFeatures(
                    right["residual_risk"],
                    right["normalized_cost"],
                    right["discriminating_evidence"],
                ),
            )
        )
    return {
        "frozen_unique_pairs": unique,
        "repeat_enabled_pairs": list(unique),
        "feasible_validation_plan_pairs": feasible,
    }


def _select(
    posterior: NuisanceAwarePosterior,
    method: str,
    pool: list[PreferenceQuery],
    candidates: dict[str, CertificateFeatures],
    config: dict[str, object],
    rng: random.Random,
) -> PreferenceQuery:
    if method == "random_without_replacement":
        return rng.choice(pool)
    return posterior.select_query(
        pool,
        candidates,
        method,
        entropy_penalty=config["answerability"]["human_response_entropy_penalty"],
        query_cost=config["answerability"]["query_cost"],
    )


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "standard_deviation": 0.0, "q05": 0.0, "q95": 0.0}
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(values),
        "standard_deviation": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "q05": ordered[max(0, round((len(ordered) - 1) * 0.05))],
        "q95": ordered[min(len(ordered) - 1, round((len(ordered) - 1) * 0.95))],
    }


def _paired_bootstrap(
    left: list[float],
    right: list[float],
    *,
    seed: int,
    draws: int = 1000,
) -> dict[str, float]:
    if len(left) != len(right):
        raise ValueError("Paired bootstrap requires equal-length samples")
    if not left:
        return {"mean_difference": 0.0, "ci05": 0.0, "ci95": 0.0}
    deltas = [a - b for a, b in zip(left, right)]
    rng = random.Random(seed)
    n = len(deltas)
    samples = []
    for _ in range(draws):
        total = 0.0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        samples.append(total / n)
    ordered = sorted(samples)
    return {
        "mean_difference": statistics.fmean(deltas),
        "ci05": ordered[max(0, round((draws - 1) * 0.05))],
        "ci95": ordered[min(draws - 1, round((draws - 1) * 0.95))],
    }


def _empty_bucket() -> dict[str, list[float]]:
    return {
        "forced_policy_regret": [],
        "safe_policy_regret": [],
        "forced_policy_recovered": [],
        "safe_policy_recovered": [],
        "forced_unsupported_personalization": [],
        "safe_unsupported_personalization": [],
        "safe_personalization_coverage": [],
        "safe_fallback_rate": [],
        "heldout_choice_accuracy": [],
        "heldout_log_loss": [],
        "parameter_euclidean_error": [],
        "query_count": [],
        "query_cost": [],
    }


def _init_worker(state: dict[str, object]) -> None:
    _WORKER.clear()
    _WORKER.update(state)


def _run_outer(task: dict[str, object]) -> dict[str, object]:
    config = _WORKER["config"]
    preference = _WORKER["preference"]
    candidates = _WORKER["candidates"]
    heldout = _WORKER["heldout"]
    catalogs = _WORKER["catalogs"]
    users = _WORKER["users"]
    safe_cfg = _WORKER["safe_cfg"]
    query_cost = _WORKER["query_cost"]
    replications = _WORKER["replications"]
    primary_budget = _WORKER["primary_budget"]
    thresholds = _WORKER["thresholds"]
    budgets = _WORKER["budgets"]
    max_budget = _WORKER["max_budget"]
    seed = _WORKER["seed"]

    user_id = task["user_id"]
    user_index = task["user_index"]
    truth = users[user_id]
    oracle = _oracle_policy(truth, candidates)
    response_kind = task["response_kind"]
    response_params = task["response_params"]
    response_index = task["response_index"]
    response_params_json = json.dumps(response_params, sort_keys=True)
    inference_model = task["inference_model"]
    catalog_name = task["catalog_name"]
    method = task["method"]
    base_pool = catalogs[catalog_name]
    without_replacement = catalog_name != "repeat_enabled_pairs"

    accumulators: dict[tuple, dict[str, list[float]]] = {}
    first_trajectories: dict[tuple, dict[str, object]] = {}
    paired_values: list[float] = []
    threshold_stats: dict[float, dict[str, list[float]]] = {
        threshold: {
            "unsupported_personalization": [],
            "personalization_coverage": [],
            "fallback_rate": [],
            "true_policy_regret": [],
        }
        for threshold in thresholds
    }

    for replication in range(replications):
        episode_key = (
            f"{seed}:{user_index}:{response_index}:"
            f"{inference_model}:{catalog_name}:{replication}"
        )
        respond = _make_responder(response_kind, response_params, truth, episode_key)
        selection_rng = random.Random(
            int.from_bytes(
                hashlib.sha256(f"{episode_key}:{method}:selection".encode()).digest()[:8],
                "big",
            )
        )
        posterior = _build_posterior(config, preference, inference_model)
        pool = list(base_pool)
        asked: list[str] = []
        recorded_budgets: set[int] = set()

        def record(budget: int) -> None:
            if budget in recorded_budgets:
                return
            recorded_budgets.add(budget)
            forced = compile_forced(
                posterior, candidates, residual_risk_ceiling=RISK_CEILING
            )
            safe = compile_safe(
                posterior,
                candidates,
                probability_threshold=safe_cfg["primary_policy_probability_threshold"],
                regret_quantile=safe_cfg["primary_posterior_regret_quantile"],
                maximum_regret=safe_cfg["primary_maximum_regret"],
                fallback_policy=safe_cfg["fallback_policy"],
                residual_risk_ceiling=RISK_CEILING,
            )
            accuracy, log_loss = _heldout_metrics(posterior, heldout, truth)
            sequence = list(asked)
            key = (
                user_id,
                response_kind,
                response_params_json,
                inference_model,
                catalog_name,
                method,
                budget,
            )
            bucket = accumulators.setdefault(key, _empty_bucket())
            forced_regret = _true_regret(forced.installed_policy, truth, candidates)
            bucket["forced_policy_regret"].append(forced_regret)
            bucket["safe_policy_regret"].append(
                _true_regret(safe.installed_policy, truth, candidates)
            )
            bucket["forced_policy_recovered"].append(
                float(forced.installed_policy == oracle)
            )
            bucket["safe_policy_recovered"].append(float(safe.installed_policy == oracle))
            bucket["forced_unsupported_personalization"].append(
                float(
                    forced.mode == "personalized" and forced.installed_policy != oracle
                )
            )
            bucket["safe_unsupported_personalization"].append(
                float(safe.mode == "personalized" and safe.installed_policy != oracle)
            )
            bucket["safe_personalization_coverage"].append(
                float(safe.mode == "personalized")
            )
            bucket["safe_fallback_rate"].append(float(safe.mode == "fallback"))
            bucket["heldout_choice_accuracy"].append(accuracy)
            bucket["heldout_log_loss"].append(log_loss)
            bucket["parameter_euclidean_error"].append(
                _parameter_error(posterior, truth)
            )
            bucket["query_count"].append(float(len(sequence)))
            bucket["query_cost"].append(float(len(sequence) * query_cost))
            if replication == 0 and key not in first_trajectories:
                first_trajectories[key] = {
                    "query_sequence": sequence,
                    "forced": {
                        "installed_policy": forced.installed_policy,
                        "mode": forced.mode,
                        "reason": forced.reason,
                        "selected_optimal_probability": (
                            forced.selected_optimal_probability
                        ),
                        "posterior_regret_quantile": forced.posterior_regret_quantile,
                    },
                    "safe": {
                        "installed_policy": safe.installed_policy,
                        "mode": safe.mode,
                        "reason": safe.reason,
                        "selected_optimal_probability": (
                            safe.selected_optimal_probability
                        ),
                        "posterior_regret_quantile": safe.posterior_regret_quantile,
                    },
                }
            if budget == primary_budget:
                paired_values.append(forced_regret)
                if method == "policy_disagreement_with_answerability":
                    for threshold in thresholds:
                        safe_threshold = compile_safe(
                            posterior,
                            candidates,
                            probability_threshold=threshold,
                            regret_quantile=safe_cfg[
                                "primary_posterior_regret_quantile"
                            ],
                            maximum_regret=safe_cfg["primary_maximum_regret"],
                            fallback_policy=safe_cfg["fallback_policy"],
                            residual_risk_ceiling=RISK_CEILING,
                        )
                        stats = threshold_stats[threshold]
                        stats["unsupported_personalization"].append(
                            float(
                                safe_threshold.mode == "personalized"
                                and safe_threshold.installed_policy != oracle
                            )
                        )
                        stats["personalization_coverage"].append(
                            float(safe_threshold.mode == "personalized")
                        )
                        stats["fallback_rate"].append(
                            float(safe_threshold.mode == "fallback")
                        )
                        stats["true_policy_regret"].append(
                            _true_regret(
                                safe_threshold.installed_policy, truth, candidates
                            )
                        )

        record(0)
        for step in range(1, max_budget + 1):
            if without_replacement and not pool:
                for budget in budgets:
                    if budget >= step:
                        record(budget)
                break
            query = _select(
                posterior,
                method,
                pool,
                candidates,
                config,
                selection_rng,
            )
            posterior.update(PairwiseChoice(query, respond(query)))
            asked.append(query.query_id)
            if without_replacement:
                pool = [item for item in pool if item.query_id != query.query_id]
            if step in budgets:
                record(step)
        for budget in budgets:
            record(budget)

    return {
        "accumulators": {repr(key): bucket for key, bucket in accumulators.items()},
        "accumulator_keys": {repr(key): key for key in accumulators},
        "first_trajectories": {
            repr(key): value for key, value in first_trajectories.items()
        },
        "first_trajectory_keys": {repr(key): key for key in first_trajectories},
        "pair_key": (
            user_id,
            response_kind,
            response_params_json,
            inference_model,
            catalog_name,
        ),
        "method": method,
        "paired_values": paired_values,
        "threshold_stats": threshold_stats,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce policy-safe elicitation v2 (CPU-only factorial)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Process pool size. Default uses all but two logical CPUs.",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument(
        "--shard-dir",
        type=Path,
        default=None,
        help="Node-local directory for intermediate shard JSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DESTINATION,
        help="Final compact result path.",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Merge shard JSON files from --shard-dir into --output.",
    )
    return parser.parse_args(argv)


def _build_tasks(
    users: dict[str, PreferencePoint],
    response_rows: list[tuple[str, dict[str, float]]],
    inference_models: list[str],
    query_catalog_names: list[str],
    methods: list[str],
) -> list[dict[str, object]]:
    tasks = []
    for user_index, user_id in enumerate(users):
        for response_index, (response_kind, response_params) in enumerate(response_rows):
            for inference_model in inference_models:
                for catalog_name in query_catalog_names:
                    for method in methods:
                        tasks.append(
                            {
                                "user_id": user_id,
                                "user_index": user_index,
                                "response_kind": response_kind,
                                "response_params": response_params,
                                "response_index": response_index,
                                "inference_model": inference_model,
                                "catalog_name": catalog_name,
                                "method": method,
                            }
                        )
    return tasks


def _empty_threshold_stats(thresholds: list[float]) -> dict[float, dict[str, list[float]]]:
    return {
        threshold: {
            "unsupported_personalization": [],
            "personalization_coverage": [],
            "fallback_rate": [],
            "true_policy_regret": [],
        }
        for threshold in thresholds
    }


def _ingest_result(
    result: dict[str, object],
    *,
    methods: list[str],
    accumulators: dict[tuple, dict[str, list[float]]],
    first_trajectories: dict[tuple, dict[str, object]],
    paired_primary: dict[tuple, dict[str, list[float]]],
    threshold_stats: dict[float, dict[str, list[float]]],
) -> None:
    for encoded, bucket in result["accumulators"].items():
        key = tuple(result["accumulator_keys"][encoded])
        accumulators[key] = bucket
    for encoded, trajectory in result["first_trajectories"].items():
        key = tuple(result["first_trajectory_keys"][encoded])
        first_trajectories[key] = trajectory
    pair_key = tuple(result["pair_key"])
    method = result["method"]
    paired_primary.setdefault(pair_key, {name: [] for name in methods})[method] = result[
        "paired_values"
    ]
    if method == "policy_disagreement_with_answerability":
        for threshold, stats in result["threshold_stats"].items():
            threshold = float(threshold)
            for name, values in stats.items():
                threshold_stats[threshold][name].extend(values)


def _assemble_output(
    *,
    config: dict[str, object],
    catalog: dict[str, object],
    methods: list[str],
    primary_budget: int,
    thresholds: list[float],
    accumulators: dict[tuple, dict[str, list[float]]],
    first_trajectories: dict[tuple, dict[str, object]],
    paired_primary: dict[tuple, dict[str, list[float]]],
    threshold_stats: dict[float, dict[str, list[float]]],
) -> dict[str, object]:
    slices = []
    for key, bucket in sorted(accumulators.items(), key=lambda item: item[0]):
        (
            user_id,
            response_kind,
            response_params_json,
            inference_model,
            catalog_name,
            method,
            budget,
        ) = key
        slices.append(
            {
                "user_id": user_id,
                "response_generator": response_kind,
                "response_parameters": json.loads(response_params_json),
                "inference_model": inference_model,
                "query_catalog": catalog_name,
                "acquisition_method": method,
                "query_budget": budget,
                "metrics": {name: _summary(values) for name, values in bucket.items()},
                "first_replication": first_trajectories.get(key),
            }
        )

    primary_rows = []
    bootstrap_seed = int(config["seed"]) + 17
    for pair_key, method_values in sorted(paired_primary.items(), key=lambda item: repr(item[0])):
        user_id, response_kind, response_params_json, inference_model, catalog_name = pair_key
        if (
            "expected_information_gain" not in method_values
            or "policy_disagreement_with_answerability" not in method_values
        ):
            continue
        digest = hashlib.sha256(repr(pair_key).encode("utf-8")).digest()
        comparison = _paired_bootstrap(
            method_values["policy_disagreement_with_answerability"],
            method_values["expected_information_gain"],
            seed=bootstrap_seed + int.from_bytes(digest[:4], "big"),
        )
        primary_rows.append(
            {
                "user_id": user_id,
                "response_generator": response_kind,
                "response_parameters": json.loads(response_params_json),
                "inference_model": inference_model,
                "query_catalog": catalog_name,
                "query_budget": primary_budget,
                "metric": "forced_true_policy_regret",
                "proposed_minus_eig": comparison,
                "proposed_mean": statistics.fmean(
                    method_values["policy_disagreement_with_answerability"]
                ),
                "eig_mean": statistics.fmean(method_values["expected_information_gain"]),
            }
        )

    risk_coverage = {
        "acquisition_method": "policy_disagreement_with_answerability",
        "query_budget": primary_budget,
        "thresholds": [
            {
                "probability_threshold": threshold,
                "unsupported_personalization_rate": _summary(
                    threshold_stats[threshold]["unsupported_personalization"]
                ),
                "personalization_coverage": _summary(
                    threshold_stats[threshold]["personalization_coverage"]
                ),
                "fallback_rate": _summary(threshold_stats[threshold]["fallback_rate"]),
                "true_policy_regret": _summary(
                    threshold_stats[threshold]["true_policy_regret"]
                ),
            }
            for threshold in thresholds
        ],
    }

    safety_comparison = [
        {
            "user_id": row["user_id"],
            "response_generator": row["response_generator"],
            "response_parameters": row["response_parameters"],
            "inference_model": row["inference_model"],
            "query_catalog": row["query_catalog"],
            "forced_unsupported_personalization": row["metrics"][
                "forced_unsupported_personalization"
            ],
            "safe_unsupported_personalization": row["metrics"][
                "safe_unsupported_personalization"
            ],
            "safe_personalization_coverage": row["metrics"]["safe_personalization_coverage"],
            "safe_fallback_rate": row["metrics"]["safe_fallback_rate"],
        }
        for row in slices
        if row["query_budget"] == primary_budget
        and row["acquisition_method"] == "policy_disagreement_with_answerability"
    ]

    return {
        "schema_version": "1.0",
        "experiment_id": config["experiment_id"],
        "scientific_role": config["scientific_role"],
        "source": {
            "config_sha256": _sha256(CONFIG_PATH),
            "preference_config_sha256": config["frozen_inputs"]["preference_config"]["sha256"],
            "catalog_sha256": _sha256(CATALOG_PATH),
            "git_commit": _git_commit(),
        },
        "interpretation_boundary": config["interpretation_boundary"],
        "metric_definitions": {
            "true_downstream_policy_regret": (
                "Utility of the oracle policy under the hidden simulated preference "
                "minus utility of the installed compiled policy."
            ),
            "unsupported_personalization": (
                "Compiler installed a personalized policy that differs from the oracle policy."
            ),
            "paired_bootstrap": (
                "Nonparametric bootstrap over paired replication deltas with a fixed seed."
            ),
        },
        "catalog_coverage": catalog["coverage"],
        "slices": slices,
        "primary_paired_comparisons": primary_rows,
        "safe_compiler_risk_coverage": risk_coverage,
        "safe_versus_forced_at_primary": safety_comparison,
    }


def _serialize_partial(
    *,
    methods: list[str],
    accumulators: dict[tuple, dict[str, list[float]]],
    first_trajectories: dict[tuple, dict[str, object]],
    paired_primary: dict[tuple, dict[str, list[float]]],
    threshold_stats: dict[float, dict[str, list[float]]],
    shard_index: int,
    shard_count: int,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "shard_index": shard_index,
        "shard_count": shard_count,
        "methods": methods,
        "accumulators": {
            json.dumps(key): bucket for key, bucket in sorted(accumulators.items())
        },
        "first_trajectories": {
            json.dumps(key): value for key, value in sorted(first_trajectories.items())
        },
        "paired_primary": {
            json.dumps(pair_key): method_values
            for pair_key, method_values in sorted(
                paired_primary.items(), key=lambda item: repr(item[0])
            )
        },
        "threshold_stats": {
            str(threshold): stats for threshold, stats in sorted(threshold_stats.items())
        },
    }


def _merge_partials(
    partials: list[dict[str, object]],
    *,
    methods: list[str],
    thresholds: list[float],
) -> tuple[
    dict[tuple, dict[str, list[float]]],
    dict[tuple, dict[str, object]],
    dict[tuple, dict[str, list[float]]],
    dict[float, dict[str, list[float]]],
]:
    accumulators: dict[tuple, dict[str, list[float]]] = {}
    first_trajectories: dict[tuple, dict[str, object]] = {}
    paired_primary: dict[tuple, dict[str, list[float]]] = {}
    threshold_stats = _empty_threshold_stats(thresholds)
    for partial in sorted(partials, key=lambda row: int(row["shard_index"])):
        for encoded, bucket in partial["accumulators"].items():
            key = tuple(json.loads(encoded))
            accumulators[key] = bucket
        for encoded, trajectory in partial["first_trajectories"].items():
            key = tuple(json.loads(encoded))
            first_trajectories[key] = trajectory
        for encoded, method_values in partial["paired_primary"].items():
            pair_key = tuple(json.loads(encoded))
            target = paired_primary.setdefault(pair_key, {name: [] for name in methods})
            for method, values in method_values.items():
                if values:
                    target[method] = values
        for threshold_text, stats in partial["threshold_stats"].items():
            threshold = float(threshold_text)
            for name, values in stats.items():
                threshold_stats[threshold][name].extend(values)
    return accumulators, first_trajectories, paired_primary, threshold_stats


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("Invalid shard-index/shard-count")

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for key, meta in config["frozen_inputs"].items():
        path = ROOT / meta["path"]
        if _sha256(path) != meta["sha256"]:
            raise SystemExit(f"Frozen input checksum mismatch for {key}: {path}")
    preference = json.loads(
        (ROOT / config["frozen_inputs"]["preference_config"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    if not CATALOG_PATH.exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_validation_plan_catalog_v2.py")],
            cwd=ROOT,
            check=True,
        )
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for path, expected in catalog["sources"].items():
        if _sha256(ROOT / path) != expected:
            raise SystemExit(f"Catalog source checksum mismatch: {path}")

    methods = list(config["acquisition_methods"])
    safe_cfg = config["safe_compiler"]
    primary_budget = int(config["primary_budget"])
    thresholds = [float(value) for value in safe_cfg["reported_policy_probability_thresholds"]]
    output_path = args.output

    if args.merge_only:
        if args.shard_dir is None:
            raise SystemExit("--merge-only requires --shard-dir")
        partial_paths = sorted(args.shard_dir.glob("shard_*.json"))
        if len(partial_paths) != args.shard_count:
            raise SystemExit(
                f"Expected {args.shard_count} shards, found {len(partial_paths)}"
            )
        partials = [
            json.loads(path.read_text(encoding="utf-8")) for path in partial_paths
        ]
        accumulators, first_trajectories, paired_primary, threshold_stats = _merge_partials(
            partials, methods=methods, thresholds=thresholds
        )
        output = _assemble_output(
            config=config,
            catalog=catalog,
            methods=methods,
            primary_budget=primary_budget,
            thresholds=thresholds,
            accumulators=accumulators,
            first_trajectories=first_trajectories,
            paired_primary=paired_primary,
            threshold_stats=threshold_stats,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {output_path}")
        print(
            f"slices={len(output['slices'])} "
            f"primary_comparisons={len(output['primary_paired_comparisons'])}"
        )
        return

    certificates = {
        name: CertificateFeatures(**features)
        for name, features in preference["certificates"].items()
    }
    heldout = [
        _query(left, right, certificates) for left, right in preference["heldout_queries"]
    ]
    candidates = {name: certificates[name] for name in preference["policy_candidates"]}
    users = {
        user_id: PreferencePoint(**parameters)
        for user_id, parameters in preference["simulated_users"].items()
    }
    catalogs = _load_catalogs(preference, catalog, certificates)
    response_rows = _response_configs(config)
    budgets = sorted(int(value) for value in config["query_budgets"])
    max_budget = max(budgets)
    inference_models = list(config["inference_models"])
    query_catalog_names = list(config["query_catalogs"])
    query_cost = float(config["answerability"]["query_cost"])
    replications = int(config["replications"])

    tasks = _build_tasks(
        users, response_rows, inference_models, query_catalog_names, methods
    )
    selected = [
        task
        for index, task in enumerate(tasks)
        if index % args.shard_count == args.shard_index
    ]

    worker_state = {
        "config": config,
        "preference": preference,
        "candidates": candidates,
        "heldout": heldout,
        "catalogs": catalogs,
        "users": users,
        "safe_cfg": safe_cfg,
        "query_cost": query_cost,
        "replications": replications,
        "primary_budget": primary_budget,
        "thresholds": thresholds,
        "budgets": budgets,
        "max_budget": max_budget,
        "seed": int(config["seed"]),
    }

    accumulators: dict[tuple, dict[str, list[float]]] = {}
    first_trajectories: dict[tuple, dict[str, object]] = {}
    paired_primary: dict[tuple, dict[str, list[float]]] = {}
    threshold_stats = _empty_threshold_stats(thresholds)

    cpu_count = os.cpu_count() or 2
    default_workers = max(1, cpu_count - 2)
    workers = args.workers if args.workers > 0 else default_workers
    workers = max(1, min(workers, cpu_count, len(selected) or 1))
    print(
        f"Running shard {args.shard_index}/{args.shard_count}: "
        f"{len(selected)}/{len(tasks)} outer combinations with {workers} workers "
        f"(cpus={cpu_count})",
        flush=True,
    )
    completed = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(worker_state,),
    ) as executor:
        futures = [executor.submit(_run_outer, task) for task in selected]
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            if completed == 1 or completed % 20 == 0 or completed == len(selected):
                print(f"progress {completed}/{len(selected)}", flush=True)
            _ingest_result(
                result,
                methods=methods,
                accumulators=accumulators,
                first_trajectories=first_trajectories,
                paired_primary=paired_primary,
                threshold_stats=threshold_stats,
            )

    if args.shard_count > 1:
        if args.shard_dir is None:
            raise SystemExit("Sharded runs require --shard-dir on node-local storage")
        args.shard_dir.mkdir(parents=True, exist_ok=True)
        partial = _serialize_partial(
            methods=methods,
            accumulators=accumulators,
            first_trajectories=first_trajectories,
            paired_primary=paired_primary,
            threshold_stats=threshold_stats,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
        )
        shard_path = args.shard_dir / f"shard_{args.shard_index:03d}.json"
        shard_path.write_text(json.dumps(partial) + "\n", encoding="utf-8")
        print(f"Wrote shard {shard_path}", flush=True)
        return

    output = _assemble_output(
        config=config,
        catalog=catalog,
        methods=methods,
        primary_budget=primary_budget,
        thresholds=thresholds,
        accumulators=accumulators,
        first_trajectories=first_trajectories,
        paired_primary=paired_primary,
        threshold_stats=threshold_stats,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")
    print(
        f"slices={len(output['slices'])} "
        f"primary_comparisons={len(output['primary_paired_comparisons'])}"
    )


if __name__ == "__main__":
    main()
