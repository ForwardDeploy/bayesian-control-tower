"""Evidence model: how far to trust each check, allowing for shared blind spots.

Within a family, and given the outcome, each check passes if a standard normal falls below a
threshold set by its reliability. Those normals share one hidden factor with correlation rho.
Families are independent of each other given the outcome. See docs/BUILD_PLAN.md, "The maths".
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr, ndtri

from bayesian_control_tower.core.schemas import Families, Trace

FloatArray = npt.NDArray[np.float64]

RHO_GRID: FloatArray = np.linspace(0.0, 0.95, 20)

_NODES, _raw_weights = np.polynomial.hermite_e.hermegauss(41)
_NODE_WEIGHTS: FloatArray = _raw_weights / _raw_weights.sum()


@dataclass(frozen=True)
class EvidenceModel:
    """Fitted reliabilities and blind-spot correlations. Build one with `fit`."""

    families: Mapping[str, Sequence[str]]
    prior_good: float
    pass_if_bad: Mapping[str, float]
    pass_if_good: Mapping[str, float]
    rho_weights: Mapping[str, FloatArray]
    """Posterior weight on each point of RHO_GRID, by family."""

    @property
    def checks(self) -> tuple[str, ...]:
        return tuple(check for members in self.families.values() for check in members)

    def likelihood(self, seen: Mapping[str, bool]) -> FloatArray:
        """P(seen | bad) and P(seen | good), averaged over rho. Checks not in `seen` drop out."""
        if unknown := set(seen) - set(self.checks):
            raise ValueError(f"unknown checks: {sorted(unknown)}")
        result = np.ones(2)
        for family, members in self.families.items():
            ran = [check for check in members if check in seen]
            if not ran:
                continue
            passed = [seen[check] for check in ran]
            for outcome, rates in enumerate((self.pass_if_bad, self.pass_if_good)):
                by_rho = _likelihood_by_rho([rates[check] for check in ran], passed)
                result[outcome] *= self.rho_weights[family] @ by_rho
        return result

    def p_ok(self, seen: Mapping[str, bool]) -> float:
        """P(good | seen)."""
        bad, good = self._joint(seen)
        return float(good / (bad + good))

    def p_pass(self, check: str, seen: Mapping[str, bool]) -> float:
        """P(check passes | seen), for a check that has not run yet."""
        if check in seen:
            raise ValueError(f"check already seen: {check!r}")
        return float(self._joint({**seen, check: True}).sum() / self._joint(seen).sum())

    def _joint(self, seen: Mapping[str, bool]) -> FloatArray:
        return np.array([1 - self.prior_good, self.prior_good]) * self.likelihood(seen)


def fit(traces: Iterable[Trace], families: Families | Mapping[str, Sequence[str]]) -> EvidenceModel:
    """Learn the prior, each check's reliability and each family's rho from labelled traces.

    `families` says which checks may share blind spots; see `Families`. Every check named in a
    trace must belong to one. To assume that checks are independent, give each its own family.
    """
    traces = list(traces)
    if not traces:
        raise ValueError("fit needs at least one trace")
    groups = Families.model_validate(families)
    checks = groups.checks
    if unknown := {check for trace in traces for check in trace.signals} - set(checks):
        raise ValueError(f"checks without a family: {sorted(unknown)}")

    pass_rates = {
        outcome: {
            check: _beta_mean(
                t.signals[check] for t in traces if t.outcome is outcome and check in t.signals
            )
            for check in checks
        }
        for outcome in (False, True)
    }
    return EvidenceModel(
        families=groups.root,
        prior_good=_beta_mean(trace.outcome for trace in traces),
        pass_if_bad=pass_rates[False],
        pass_if_good=pass_rates[True],
        rho_weights={
            family: _rho_posterior(traces, members, pass_rates)
            for family, members in groups.root.items()
        },
    )


def effective_votes(errors: npt.NDArray[np.bool_]) -> float:
    """How many independent checks a panel is worth: M / (1 + (M - 1) * r).

    `errors` has one row per case and one column per check, True where the check was wrong.
    r is the mean pairwise correlation between the columns.
    """
    n_checks = errors.shape[1]
    if n_checks < 2:
        raise ValueError("effective votes needs at least two checks")
    if (errors == errors[0]).all(axis=0).any():
        raise ValueError("effective votes is undefined: a check was always right or always wrong")
    correlation = np.corrcoef(errors.astype(float), rowvar=False)
    mean_pairwise = (correlation.sum() - n_checks) / (n_checks * (n_checks - 1))
    denominator = 1 + (n_checks - 1) * mean_pairwise
    if denominator < 1e-9:
        raise ValueError("effective votes is undefined: errors cancel out exactly")
    return float(n_checks / denominator)


def _beta_mean(results: Iterable[bool]) -> float:
    """Posterior mean of a rate under a uniform Beta(1, 1) prior."""
    values = list(results)
    return (sum(values) + 1) / (len(values) + 2)


def _likelihood_by_rho(pass_rates: Sequence[float], passed: Sequence[bool]) -> FloatArray:
    """P(results | one outcome, rho) for checks in one family, at every point of RHO_GRID."""
    rho = RHO_GRID[:, None, None]
    factor = _NODES[None, :, None]
    z = (ndtri(np.asarray(pass_rates)) - np.sqrt(rho) * factor) / np.sqrt(1 - rho)
    # P(fail) = 1 - Phi(z) = Phi(-z), which keeps precision in the tail.
    per_check = ndtr(np.where(passed, z, -z))
    result: FloatArray = per_check.prod(axis=2) @ _NODE_WEIGHTS
    return result


def _rho_posterior(
    traces: Sequence[Trace],
    members: Sequence[str],
    pass_rates: Mapping[bool, Mapping[str, float]],
) -> FloatArray:
    """Posterior over RHO_GRID from a uniform prior, with reliabilities held at their means."""
    if len(members) == 1:
        return np.eye(len(RHO_GRID))[0]
    patterns = Counter(
        (trace.outcome, tuple((c, trace.signals[c]) for c in members if c in trace.signals))
        for trace in traces
    )
    log_likelihood = np.zeros(len(RHO_GRID))
    for (outcome, results), count in patterns.items():
        if results:
            rates = [pass_rates[outcome][check] for check, _ in results]
            by_rho = _likelihood_by_rho(rates, [passed for _, passed in results])
            log_likelihood += count * np.log(by_rho)
    weights = np.exp(log_likelihood - np.max(log_likelihood))
    normalised: FloatArray = weights / weights.sum()
    return normalised
