"""Preference learning with response noise and conservative policy compilation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

from .preference import (
    CertificateFeatures,
    PairwiseChoice,
    PreferencePoint,
    PreferenceQuery,
    utility,
)


@dataclass(frozen=True)
class NuisancePoint:
    """One preference point paired with response-model parameters."""

    preference: PreferencePoint
    inverse_temperature: float
    lapse_probability: float


@dataclass(frozen=True)
class SafeCompilation:
    """The selected policy and the result of conservative compilation gates."""

    selected_policy: str
    installed_policy: str
    mode: str
    selected_optimal_probability: float
    posterior_regret_quantile: float
    probability_gate_passed: bool
    regret_gate_passed: bool
    reason: str
    residual_risk_ceiling: float


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _entropy(probabilities: Iterable[float]) -> float:
    return -sum(value * math.log(value) for value in probabilities if value > 0)


def _binary_entropy(probability: float) -> float:
    return _entropy((probability, 1.0 - probability))


class NuisanceAwarePosterior:
    """Exact posterior over preferences and response-model nuisance parameters."""

    def __init__(
        self,
        points: Iterable[NuisancePoint],
        weights: Iterable[float] | None = None,
    ) -> None:
        self.points = tuple(points)
        if not self.points:
            raise ValueError("At least one nuisance point is required")
        for point in self.points:
            if point.inverse_temperature <= 0:
                raise ValueError("Inverse temperatures must be positive")
            if not 0 <= point.lapse_probability < 1:
                raise ValueError("Lapse probabilities must lie in [0, 1)")
        raw = tuple(weights) if weights is not None else (1.0,) * len(self.points)
        if len(raw) != len(self.points) or any(value < 0 for value in raw):
            raise ValueError("Weights must be non-negative and match the grid")
        total = sum(raw)
        if total <= 0:
            raise ValueError("At least one posterior weight must be positive")
        self.weights = tuple(value / total for value in raw)

    @classmethod
    def rectangular(
        cls,
        lambda_cost: Iterable[float],
        eta_evidence: Iterable[float],
        inverse_temperatures: Iterable[float],
        lapse_probabilities: Iterable[float],
    ) -> "NuisanceAwarePosterior":
        """Construct a uniform posterior over preference and response grids."""

        return cls(
            NuisancePoint(PreferencePoint(cost, evidence), temperature, lapse)
            for cost in lambda_cost
            for evidence in eta_evidence
            for temperature in inverse_temperatures
            for lapse in lapse_probabilities
        )

    def copy(self) -> "NuisanceAwarePosterior":
        """Return an independent posterior with the same state."""

        return NuisanceAwarePosterior(self.points, self.weights)

    @property
    def entropy(self) -> float:
        """Return posterior entropy in nats."""

        return _entropy(self.weights)

    @property
    def posterior_mean(self) -> PreferencePoint:
        """Return the posterior mean of the preference parameters."""

        return PreferencePoint(
            sum(weight * point.preference.lambda_cost for weight, point in zip(self.weights, self.points)),
            sum(weight * point.preference.eta_evidence for weight, point in zip(self.weights, self.points)),
        )

    @staticmethod
    def _state_left_probability(query: PreferenceQuery, point: NuisancePoint) -> float:
        difference = utility(query.left, point.preference) - utility(query.right, point.preference)
        base = _sigmoid(point.inverse_temperature * difference)
        return point.lapse_probability * 0.5 + (1.0 - point.lapse_probability) * base

    def choice_probability(self, query: PreferenceQuery) -> float:
        """Return the posterior predictive probability of choosing left."""

        return sum(
            weight * self._state_left_probability(query, point)
            for weight, point in zip(self.weights, self.points)
        )

    def update(self, observation: PairwiseChoice) -> None:
        """Update posterior weights with one observed pairwise choice."""

        likelihoods = []
        for point in self.points:
            left = self._state_left_probability(observation.query, point)
            likelihoods.append(left if observation.chosen == "left" else 1.0 - left)
        raw = [max(weight * likelihood, 1e-300) for weight, likelihood in zip(self.weights, likelihoods)]
        total = sum(raw)
        self.weights = tuple(value / total for value in raw)

    def expected_information_gain(self, query: PreferenceQuery) -> float:
        """Return the query's expected reduction in posterior entropy."""

        probability_left = self.choice_probability(query)
        left, right = self.copy(), self.copy()
        left.update(PairwiseChoice(query, "left"))
        right.update(PairwiseChoice(query, "right"))
        expected = probability_left * left.entropy + (1.0 - probability_left) * right.entropy
        return max(0.0, self.entropy - expected)

    def expected_utility(self, features: CertificateFeatures) -> float:
        """Return a plan's posterior expected utility."""

        return sum(
            weight * utility(features, point.preference)
            for weight, point in zip(self.weights, self.points)
        )

    @staticmethod
    def _optimal_policy_for_point(
        point: PreferencePoint, candidates: Mapping[str, CertificateFeatures]
    ) -> str:
        return max(candidates, key=lambda name: (utility(candidates[name], point), name))

    def compiled_policy(self, candidates: Mapping[str, CertificateFeatures]) -> str:
        """Select the candidate with greatest posterior expected utility."""

        if not candidates:
            raise ValueError("At least one policy candidate is required")
        return max(candidates, key=lambda name: (self.expected_utility(candidates[name]), name))

    def policy_probabilities(
        self, candidates: Mapping[str, CertificateFeatures]
    ) -> dict[str, float]:
        """Return posterior probabilities that each candidate is optimal."""

        probabilities = {name: 0.0 for name in candidates}
        for weight, point in zip(self.weights, self.points):
            probabilities[self._optimal_policy_for_point(point.preference, candidates)] += weight
        return probabilities

    def pointwise_regrets(
        self,
        selected_policy: str,
        candidates: Mapping[str, CertificateFeatures],
    ) -> tuple[tuple[float, float], ...]:
        """Return regret and posterior mass for each latent state."""

        if selected_policy not in candidates:
            raise ValueError(f"Unknown selected policy: {selected_policy}")
        selected = candidates[selected_policy]
        return tuple(
            (
                max(utility(features, point.preference) for features in candidates.values())
                - utility(selected, point.preference),
                weight,
            )
            for weight, point in zip(self.weights, self.points)
        )

    def expected_policy_regret(self, candidates: Mapping[str, CertificateFeatures]) -> float:
        """Return posterior expected regret of the compiled policy."""

        selected = self.compiled_policy(candidates)
        return sum(regret * weight for regret, weight in self.pointwise_regrets(selected, candidates))

    def policy_regret_quantile(
        self,
        selected_policy: str,
        candidates: Mapping[str, CertificateFeatures],
        quantile: float,
    ) -> float:
        """Return a weighted posterior quantile of compiled-policy regret."""

        if not 0 <= quantile <= 1:
            raise ValueError("Quantile must lie between zero and one")
        cumulative = 0.0
        ordered = sorted(self.pointwise_regrets(selected_policy, candidates))
        for regret, weight in ordered:
            cumulative += weight
            if cumulative >= quantile:
                return regret
        return ordered[-1][0]

    def expected_policy_regret_reduction(
        self, query: PreferenceQuery, candidates: Mapping[str, CertificateFeatures]
    ) -> float:
        """Return expected reduction in compiled-policy regret from a query."""

        probability_left = self.choice_probability(query)
        left, right = self.copy(), self.copy()
        left.update(PairwiseChoice(query, "left"))
        right.update(PairwiseChoice(query, "right"))
        after = probability_left * left.expected_policy_regret(candidates) + (
            1.0 - probability_left
        ) * right.expected_policy_regret(candidates)
        return max(0.0, self.expected_policy_regret(candidates) - after)

    def expected_human_response_entropy(self, query: PreferenceQuery) -> float:
        """Return expected response entropy conditional on latent state."""

        return sum(
            weight * _binary_entropy(self._state_left_probability(query, point))
            for weight, point in zip(self.weights, self.points)
        )

    def policy_response_information(
        self, query: PreferenceQuery, candidates: Mapping[str, CertificateFeatures]
    ) -> float:
        """Return mutual information between the response and optimal policy."""

        policy_probability = self.policy_probabilities(candidates)
        response_entropy = _binary_entropy(self.choice_probability(query))
        conditional = 0.0
        for policy, mass in policy_probability.items():
            if mass <= 0:
                continue
            left = sum(
                weight * self._state_left_probability(query, point)
                for weight, point in zip(self.weights, self.points)
                if self._optimal_policy_for_point(point.preference, candidates) == policy
            ) / mass
            conditional += mass * _binary_entropy(left)
        return max(0.0, response_entropy - conditional)

    def disagreement_answerability_score(
        self,
        query: PreferenceQuery,
        candidates: Mapping[str, CertificateFeatures],
        *,
        entropy_penalty: float,
        query_cost: float,
    ) -> float:
        """Score a query by decision value, answerability, and query cost."""

        if entropy_penalty < 0 or query_cost < 0:
            raise ValueError("Penalty and cost must be non-negative")
        return (
            self.expected_policy_regret_reduction(query, candidates)
            + self.policy_response_information(query, candidates)
            - entropy_penalty * self.expected_human_response_entropy(query)
            - query_cost
        )

    def select_query(
        self,
        queries: Iterable[PreferenceQuery],
        candidates: Mapping[str, CertificateFeatures],
        method: str,
        *,
        entropy_penalty: float = 0.0,
        query_cost: float = 0.0,
    ) -> PreferenceQuery:
        """Select a query using the requested acquisition method."""

        available = tuple(queries)
        if not available:
            raise ValueError("At least one preference query is required")
        if method == "expected_information_gain":
            prior_entropy = self.entropy

            def score(query: PreferenceQuery) -> float:
                probability_left = self.choice_probability(query)
                left, right = self.copy(), self.copy()
                left.update(PairwiseChoice(query, "left"))
                right.update(PairwiseChoice(query, "right"))
                expected = probability_left * left.entropy + (1.0 - probability_left) * right.entropy
                return max(0.0, prior_entropy - expected)

        elif method == "expected_policy_regret_reduction":
            prior_regret = self.expected_policy_regret(candidates)

            def score(query: PreferenceQuery) -> float:
                probability_left = self.choice_probability(query)
                left, right = self.copy(), self.copy()
                left.update(PairwiseChoice(query, "left"))
                right.update(PairwiseChoice(query, "right"))
                after = probability_left * left.expected_policy_regret(candidates) + (
                    1.0 - probability_left
                ) * right.expected_policy_regret(candidates)
                return max(0.0, prior_regret - after)

        elif method == "policy_disagreement_with_answerability":
            if entropy_penalty < 0 or query_cost < 0:
                raise ValueError("Penalty and cost must be non-negative")
            prior_regret = self.expected_policy_regret(candidates)

            def score(query: PreferenceQuery) -> float:
                probability_left = self.choice_probability(query)
                left, right = self.copy(), self.copy()
                left.update(PairwiseChoice(query, "left"))
                right.update(PairwiseChoice(query, "right"))
                after = probability_left * left.expected_policy_regret(candidates) + (
                    1.0 - probability_left
                ) * right.expected_policy_regret(candidates)
                reduction = max(0.0, prior_regret - after)
                return (
                    reduction
                    + self.policy_response_information(query, candidates)
                    - entropy_penalty * self.expected_human_response_entropy(query)
                    - query_cost
                )

        else:
            raise ValueError(f"Unknown acquisition method: {method}")
        return max(available, key=lambda query: (score(query), query.query_id))


def compile_forced(
    posterior: NuisanceAwarePosterior,
    candidates: Mapping[str, CertificateFeatures],
    *,
    residual_risk_ceiling: float,
) -> SafeCompilation:
    """Compile the posterior-optimal policy without uncertainty gates."""

    selected = posterior.compiled_policy(candidates)
    probability = posterior.policy_probabilities(candidates)[selected]
    regret = posterior.policy_regret_quantile(selected, candidates, 0.9)
    return SafeCompilation(
        selected, selected, "personalized", probability, regret, True, True,
        "forced compilation", residual_risk_ceiling,
    )


def compile_safe(
    posterior: NuisanceAwarePosterior,
    candidates: Mapping[str, CertificateFeatures],
    *,
    probability_threshold: float,
    regret_quantile: float,
    maximum_regret: float,
    fallback_policy: str,
    residual_risk_ceiling: float,
) -> SafeCompilation:
    """Compile a personalized policy only when both uncertainty gates pass."""

    if fallback_policy not in candidates:
        raise ValueError(f"Unknown fallback policy: {fallback_policy}")
    selected = posterior.compiled_policy(candidates)
    probability = posterior.policy_probabilities(candidates)[selected]
    regret = posterior.policy_regret_quantile(selected, candidates, regret_quantile)
    probability_passed = probability >= probability_threshold
    regret_passed = regret <= maximum_regret + 1e-12
    personalized = probability_passed and regret_passed
    failures = []
    if not probability_passed:
        failures.append("policy probability below threshold")
    if not regret_passed:
        failures.append("posterior regret above maximum")
    return SafeCompilation(
        selected_policy=selected,
        installed_policy=selected if personalized else fallback_policy,
        mode="personalized" if personalized else "fallback",
        selected_optimal_probability=probability,
        posterior_regret_quantile=regret,
        probability_gate_passed=probability_passed,
        regret_gate_passed=regret_passed,
        reason="both safety gates passed" if personalized else "; ".join(failures),
        residual_risk_ceiling=residual_risk_ceiling,
    )
