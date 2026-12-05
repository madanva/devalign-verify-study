"""Bayesian preference learning over validation-plan features."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Literal, Mapping


Choice = Literal["left", "right"]


@dataclass(frozen=True)
class CertificateFeatures:
    """Risk, cost, and evidence features for one validation plan."""

    residual_risk: float
    normalized_cost: float
    discriminating_evidence: float


@dataclass(frozen=True)
class PreferenceQuery:
    """A pairwise choice between two validation plans."""

    query_id: str
    left: CertificateFeatures
    right: CertificateFeatures


@dataclass(frozen=True)
class PairwiseChoice:
    """One observed answer to a pairwise preference query."""

    query: PreferenceQuery
    chosen: Choice


@dataclass(frozen=True)
class PreferencePoint:
    """One setting of cost sensitivity and evidence preference."""

    lambda_cost: float
    eta_evidence: float


@dataclass(frozen=True)
class PreferenceInterval:
    """Coordinate-wise posterior interval over preference parameters."""

    lower: PreferencePoint
    upper: PreferencePoint


def utility(features: CertificateFeatures, point: PreferencePoint) -> float:
    """Return the utility of a validation plan under one preference point."""

    return (
        -features.residual_risk
        - point.lambda_cost * features.normalized_cost
        + point.eta_evidence * features.discriminating_evidence
    )


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _entropy(weights: Iterable[float]) -> float:
    return -sum(weight * math.log(weight) for weight in weights if weight > 0)


def _weighted_quantile(values: Iterable[float], weights: Iterable[float], q: float) -> float:
    if not 0 <= q <= 1:
        raise ValueError("Quantile must be between zero and one")
    ordered = sorted(zip(values, weights))
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= q:
            return value
    return ordered[-1][0]


class GridPosterior:
    """Transparent Bayesian reference model for pairwise certificate choices."""

    def __init__(
        self,
        points: Iterable[PreferencePoint],
        weights: Iterable[float] | None = None,
        inverse_temperature: float = 2.0,
    ) -> None:
        self.points = tuple(points)
        if not self.points:
            raise ValueError("At least one preference point is required")
        raw_weights = tuple(weights) if weights is not None else (1.0,) * len(self.points)
        if len(raw_weights) != len(self.points) or any(weight < 0 for weight in raw_weights):
            raise ValueError("Weights must be non-negative and match the preference grid")
        total = sum(raw_weights)
        if total <= 0:
            raise ValueError("At least one posterior weight must be positive")
        if inverse_temperature <= 0:
            raise ValueError("Inverse temperature must be positive")
        self.weights = tuple(weight / total for weight in raw_weights)
        self.inverse_temperature = inverse_temperature

    @classmethod
    def rectangular(
        cls,
        lambda_cost: Iterable[float],
        eta_evidence: Iterable[float],
        inverse_temperature: float = 2.0,
    ) -> "GridPosterior":
        """Construct a uniform posterior over a rectangular parameter grid."""

        points = [
            PreferencePoint(cost, evidence)
            for cost in lambda_cost
            for evidence in eta_evidence
        ]
        return cls(points, inverse_temperature=inverse_temperature)

    def copy(self) -> "GridPosterior":
        """Return an independent posterior with the same points and weights."""

        return GridPosterior(self.points, self.weights, self.inverse_temperature)

    @property
    def entropy(self) -> float:
        """Return posterior entropy in nats."""

        return _entropy(self.weights)

    @property
    def posterior_mean(self) -> PreferencePoint:
        """Return the posterior mean preference parameters."""

        return PreferencePoint(
            lambda_cost=sum(w * p.lambda_cost for w, p in zip(self.weights, self.points)),
            eta_evidence=sum(w * p.eta_evidence for w, p in zip(self.weights, self.points)),
        )

    def credible_interval(self, mass: float = 0.9) -> PreferenceInterval:
        """Return a coordinate-wise equal-tail credible interval."""

        if not 0 < mass < 1:
            raise ValueError("Credible interval mass must be between zero and one")
        tail = (1.0 - mass) / 2.0
        return PreferenceInterval(
            lower=PreferencePoint(
                lambda_cost=_weighted_quantile(
                    (point.lambda_cost for point in self.points), self.weights, tail
                ),
                eta_evidence=_weighted_quantile(
                    (point.eta_evidence for point in self.points), self.weights, tail
                ),
            ),
            upper=PreferencePoint(
                lambda_cost=_weighted_quantile(
                    (point.lambda_cost for point in self.points), self.weights, 1.0 - tail
                ),
                eta_evidence=_weighted_quantile(
                    (point.eta_evidence for point in self.points),
                    self.weights,
                    1.0 - tail,
                ),
            ),
        )

    def credible_points(self, mass: float = 0.9) -> tuple[PreferencePoint, ...]:
        """Return a highest-posterior-mass set without splitting equal-weight ties."""
        if not 0 < mass <= 1:
            raise ValueError("Credible-set mass must be greater than zero and at most one")
        ranked = sorted(
            zip(self.points, self.weights),
            key=lambda item: (-item[1], item[0].lambda_cost, item[0].eta_evidence),
        )
        selected: list[PreferencePoint] = []
        cumulative = 0.0
        cutoff_weight: float | None = None
        for point, weight in ranked:
            if cumulative >= mass and cutoff_weight is not None and weight < cutoff_weight:
                break
            selected.append(point)
            cumulative += weight
            if cumulative >= mass and cutoff_weight is None:
                cutoff_weight = weight
        return tuple(selected)

    def unambiguous_policy(
        self,
        candidates: Mapping[str, CertificateFeatures],
        mass: float = 0.9,
        tie_tolerance: float = 1e-12,
    ) -> str | None:
        """Return a policy only when every credible preference point chooses it.

        Returning ``None`` tells a controller that the current preference evidence
        does not support one action across the requested posterior mass.
        """
        if not candidates:
            raise ValueError("At least one policy candidate is required")
        if tie_tolerance < 0:
            raise ValueError("Tie tolerance must be non-negative")
        names = tuple(sorted(candidates))
        winners: set[str] = set()
        for point in self.credible_points(mass):
            scores = {name: utility(candidates[name], point) for name in names}
            best = max(scores.values())
            point_winners = {
                name for name, score in scores.items() if best - score <= tie_tolerance
            }
            if len(point_winners) != 1:
                return None
            winners.update(point_winners)
            if len(winners) > 1:
                return None
        return next(iter(winners))

    def choice_probability(self, query: PreferenceQuery) -> float:
        """Return the posterior predictive probability of choosing left."""
        return sum(
            weight
            * _sigmoid(
                self.inverse_temperature
                * (utility(query.left, point) - utility(query.right, point))
            )
            for weight, point in zip(self.weights, self.points)
        )

    def update(self, observation: PairwiseChoice) -> None:
        """Update posterior weights with one Bradley-Terry observation."""

        if observation.chosen not in ("left", "right"):
            raise ValueError("Pairwise choice must be 'left' or 'right'")
        likelihoods = []
        for point in self.points:
            left_probability = _sigmoid(
                self.inverse_temperature
                * (utility(observation.query.left, point) - utility(observation.query.right, point))
            )
            likelihoods.append(
                left_probability if observation.chosen == "left" else 1.0 - left_probability
            )
        unnormalized = [
            max(weight * likelihood, 1e-300)
            for weight, likelihood in zip(self.weights, likelihoods)
        ]
        total = sum(unnormalized)
        self.weights = tuple(weight / total for weight in unnormalized)

    def expected_information_gain(self, query: PreferenceQuery) -> float:
        """Return the query's expected reduction in posterior entropy."""

        probability_left = self.choice_probability(query)
        left = self.copy()
        left.update(PairwiseChoice(query, "left"))
        right = self.copy()
        right.update(PairwiseChoice(query, "right"))
        expected_entropy = (
            probability_left * left.entropy + (1.0 - probability_left) * right.entropy
        )
        return max(0.0, self.entropy - expected_entropy)

    def select_query(self, queries: Iterable[PreferenceQuery]) -> PreferenceQuery:
        """Choose the query with greatest expected information gain."""

        candidates = tuple(queries)
        if not candidates:
            raise ValueError("At least one preference query is required")
        return max(candidates, key=lambda query: (self.expected_information_gain(query), query.query_id))

    def expected_policy_regret(
        self, candidates: Mapping[str, CertificateFeatures]
    ) -> float:
        """Bayes regret of the policy compiled from this posterior.

        This decision-focused quantity treats preference points that compile to
        the same policy as equivalent, even when their parameter values differ.
        """
        if not candidates:
            raise ValueError("At least one policy candidate is required")
        selected_name = max(
            candidates,
            key=lambda name: (self.expected_utility(candidates[name]), name),
        )
        selected = candidates[selected_name]
        return sum(
            weight
            * (
                max(utility(features, point) for features in candidates.values())
                - utility(selected, point)
            )
            for weight, point in zip(self.weights, self.points)
        )

    def expected_policy_regret_reduction(
        self,
        query: PreferenceQuery,
        candidates: Mapping[str, CertificateFeatures],
    ) -> float:
        """Expected reduction in downstream compiled-policy regret."""
        probability_left = self.choice_probability(query)
        left = self.copy()
        left.update(PairwiseChoice(query, "left"))
        right = self.copy()
        right.update(PairwiseChoice(query, "right"))
        expected_regret = (
            probability_left * left.expected_policy_regret(candidates)
            + (1.0 - probability_left) * right.expected_policy_regret(candidates)
        )
        return max(0.0, self.expected_policy_regret(candidates) - expected_regret)

    def select_query_for_policy(
        self,
        queries: Iterable[PreferenceQuery],
        candidates: Mapping[str, CertificateFeatures],
    ) -> PreferenceQuery:
        """Select the comparison with greatest expected policy-regret reduction."""
        available = tuple(queries)
        if not available:
            raise ValueError("At least one preference query is required")
        return max(
            available,
            key=lambda query: (
                self.expected_policy_regret_reduction(query, candidates),
                query.query_id,
            ),
        )

    def expected_utility(self, features: CertificateFeatures) -> float:
        """Return a plan's posterior expected utility."""

        return sum(
            weight * utility(features, point)
            for weight, point in zip(self.weights, self.points)
        )

