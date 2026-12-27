"""Audit a panel of checks: reliability, error correlation and effective votes."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field
from scipy.special import betaincinv

from bayesian_control_tower.core.evidence import RHO_GRID, EvidenceModel, effective_votes
from bayesian_control_tower.core.schemas import Trace

ALL_CHECKS = "all checks"
TAIL = 0.025  # each side of a 95% interval
FEW_OUTCOMES = 30
MAX_UNDEFINED_RESAMPLES = 0.05


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Estimate(_Frozen):
    """A value with its 95% interval. The bounds are None when they cannot be estimated."""

    value: float
    low: float | None = None
    high: float | None = None


class CheckAudit(_Frozen):
    check: str
    family: str
    n_good: int = Field(description="Good cases on which this check ran")
    n_bad: int = Field(description="Bad cases on which this check ran")
    pass_if_good: Estimate
    pass_if_bad: Estimate


class PanelAudit(_Frozen):
    """How many independent votes a group of checks is worth."""

    name: str
    checks: tuple[str, ...]
    n_cases: int = Field(description="Cases on which every check in the panel ran")
    effective_votes: Estimate | None = Field(description="None when undefined; see note")
    rho: Estimate | None = Field(default=None, description="Learned blind-spot correlation")
    note: str | None = None


class AuditReport(_Frozen):
    n_traces: int
    prior_good: Estimate
    checks: tuple[CheckAudit, ...]
    panels: tuple[PanelAudit, ...]
    error_correlation: tuple[tuple[float | None, ...], ...] = Field(
        description="Rows and columns in the order of `checks`; None where undefined"
    )
    warnings: tuple[str, ...]


def audit(
    model: EvidenceModel, traces: Sequence[Trace], *, seed: int, n_resamples: int = 1000
) -> AuditReport:
    """Report on `model` using the traces it was fitted on."""
    names = model.checks
    outcome = np.array([trace.outcome for trace in traces])
    ran = np.array([[check in trace.signals for check in names] for trace in traces])
    # False where a check did not run; every use below masks with `ran`.
    passed = np.array([[trace.signals.get(check, False) for check in names] for trace in traces])
    errors = passed != outcome[:, None]
    rng = np.random.default_rng(seed)

    checks = tuple(
        CheckAudit(
            check=check,
            family=family,
            n_good=int((ran[:, i] & outcome).sum()),
            n_bad=int((ran[:, i] & ~outcome).sum()),
            pass_if_good=_rate(passed[ran[:, i] & outcome, i]),
            pass_if_bad=_rate(passed[ran[:, i] & ~outcome, i]),
        )
        for i, (family, check) in enumerate(
            (family, check) for family, members in model.families.items() for check in members
        )
    )

    groups = {family: tuple(m) for family, m in model.families.items() if len(m) > 1}
    if len(model.families) > 1:
        groups[ALL_CHECKS] = names
    panels = []
    for name, members in groups.items():
        columns = [names.index(check) for check in members]
        complete = errors[np.ix_(ran[:, columns].all(axis=1), columns)]
        votes, note = _votes(complete, rng, n_resamples)
        rho = _rho(model.rho_weights[name]) if name in model.rho_weights else None
        panels.append(
            PanelAudit(
                name=name,
                checks=members,
                n_cases=len(complete),
                effective_votes=votes,
                rho=rho,
                note=note,
            )
        )

    return AuditReport(
        n_traces=len(traces),
        prior_good=_rate(outcome),
        checks=checks,
        panels=tuple(panels),
        error_correlation=tuple(
            tuple(_correlation(errors, ran, i, j) for j in range(len(names)))
            for i in range(len(names))
        ),
        warnings=tuple(_warnings(checks, len(traces))),
    )


def _rate(results: npt.NDArray[np.bool_]) -> Estimate:
    """Beta(1, 1) posterior mean and interval."""
    a, b = int(results.sum()) + 1, int((~results).sum()) + 1
    low, high = betaincinv(a, b, [TAIL, 1 - TAIL])
    return Estimate(value=a / (a + b), low=float(low), high=float(high))


def _rho(weights: npt.NDArray[np.float64]) -> Estimate:
    cumulative = np.cumsum(weights)
    last = len(RHO_GRID) - 1
    low, high = (
        float(RHO_GRID[min(int(np.searchsorted(cumulative, q)), last)]) for q in (TAIL, 1 - TAIL)
    )
    return Estimate(value=float(RHO_GRID @ weights), low=low, high=high)


def _votes(
    errors: npt.NDArray[np.bool_], rng: np.random.Generator, n_resamples: int
) -> tuple[Estimate | None, str | None]:
    """Effective votes with a percentile bootstrap interval, or a note saying why not."""
    if not len(errors):
        return None, "no case has a result from every check"
    try:
        value = effective_votes(errors)
    except ValueError as error:
        return None, str(error)
    resampled = []
    for _ in range(n_resamples):
        try:
            resampled.append(effective_votes(errors[rng.integers(len(errors), size=len(errors))]))
        except ValueError:
            continue
    if len(resampled) < (1 - MAX_UNDEFINED_RESAMPLES) * n_resamples:
        return Estimate(value=value), "too few errors for an interval"
    low, high = np.quantile(resampled, [TAIL, 1 - TAIL])
    return Estimate(value=value, low=float(low), high=float(high)), None


def _correlation(
    errors: npt.NDArray[np.bool_], ran: npt.NDArray[np.bool_], i: int, j: int
) -> float | None:
    pair = errors[ran[:, i] & ran[:, j]][:, [i, j]].astype(float)
    if not len(pair) or (pair == pair[0]).all(axis=0).any():
        return None
    return float(np.corrcoef(pair, rowvar=False)[0, 1])


def _warnings(checks: Sequence[CheckAudit], n_traces: int) -> list[str]:
    found = []
    for c in checks:
        for label, count in (("good", c.n_good), ("bad", c.n_bad)):
            if count < FEW_OUTCOMES:
                found.append(f"{c.check}: only {count} {label} cases, so its estimates are weak.")
        if missing := n_traces - c.n_good - c.n_bad:
            found.append(
                f"{c.check}: did not run on {missing} of {n_traces} cases. If it was skipped for "
                "a reason linked to the outcome, the fit is biased."
            )
        if c.pass_if_good.value <= c.pass_if_bad.value:
            found.append(f"{c.check}: passes bad cases at least as often as good ones.")
    return found
