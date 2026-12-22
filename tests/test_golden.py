"""Golden tests A to D from docs/BUILD_PLAN.md. All numbers here are SYNTHETIC.

Never change a golden value or tolerance to make a test pass: stop and explain the mismatch.
"""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import product

import numpy as np
import numpy.typing as npt
import pytest
from scipy.special import ndtri

from bayesian_control_tower.core import (
    RHO_GRID,
    Costs,
    EvidenceModel,
    Trace,
    decide,
    effective_votes,
    fit,
)

BoolArray = npt.NDArray[np.bool_]

CHECKS = ("rev_a", "rev_b", "rev_c", "tests")
FAMILIES = {"llm": ("rev_a", "rev_b", "rev_c"), "tool": ("tests",)}
PRIOR_GOOD = 0.6
PASS_IF_BAD = (0.25, 0.25, 0.25, 0.05)
PASS_IF_GOOD = (0.85, 0.85, 0.85, 0.95)


def point_weight(rho: float) -> npt.NDArray[np.float64]:
    """All the weight on the grid point nearest rho."""
    weights = np.zeros(len(RHO_GRID))
    weights[np.argmin(np.abs(RHO_GRID - rho))] = 1.0
    return weights


def headline_model(llm_weights: npt.NDArray[np.float64]) -> EvidenceModel:
    return EvidenceModel(
        families=FAMILIES,
        prior_good=PRIOR_GOOD,
        pass_if_bad=dict(zip(CHECKS, PASS_IF_BAD, strict=True)),
        pass_if_good=dict(zip(CHECKS, PASS_IF_GOOD, strict=True)),
        rho_weights={"llm": llm_weights, "tool": point_weight(0.0)},
    )


def all_states(checks: tuple[str, ...]) -> Iterator[dict[str, bool]]:
    """Every combination of passed, failed and not yet run."""
    for values in product((True, False, None), repeat=len(checks)):
        yield {c: v for c, v in zip(checks, values, strict=True) if v is not None}


# --- A. The headline case


@pytest.mark.parametrize(
    ("rho", "p_ok", "action", "check"),
    [(0.0, 0.983, "ACT", None), (0.6, 0.922, "CHECK", "tests")],
)
def test_a_headline_case(rho: float, p_ok: float, action: str, check: str | None) -> None:
    costs = Costs(
        bad_action=50,
        human=5,
        missed=10,
        checks={"rev_a": 0.2, "rev_b": 0.2, "rev_c": 0.2, "tests": 1.0},
    )
    seen = {"rev_a": True, "rev_b": True, "rev_c": True}

    decision = decide(headline_model(point_weight(rho)), seen, costs)

    assert decision.p_ok == pytest.approx(p_ok, abs=0.002)
    assert (decision.action, decision.check) == (action, check)


# --- B. Coherence


@pytest.mark.parametrize(
    "llm_weights",
    [
        pytest.param(point_weight(0.0), id="rho=0"),
        pytest.param(point_weight(0.6), id="rho=0.6"),
        pytest.param(point_weight(0.95), id="rho=0.95"),
        pytest.param(np.full(len(RHO_GRID), 1 / len(RHO_GRID)), id="rho-averaged"),
    ],
)
def test_b_expected_posterior_equals_current(llm_weights: npt.NDArray[np.float64]) -> None:
    model = headline_model(llm_weights)
    for seen in all_states(CHECKS):
        for check in set(CHECKS) - set(seen):
            p_pass = model.p_pass(check, seen)
            expected = p_pass * model.p_ok({**seen, check: True}) + (1 - p_pass) * model.p_ok(
                {**seen, check: False}
            )
            assert expected == pytest.approx(model.p_ok(seen), abs=1e-9), (seen, check)


# --- C. Independence limit


def naive_bayes(seen: Mapping[str, bool]) -> float:
    good, bad = PRIOR_GOOD, 1 - PRIOR_GOOD
    for check, if_bad, if_good in zip(CHECKS, PASS_IF_BAD, PASS_IF_GOOD, strict=True):
        if check in seen:
            good *= if_good if seen[check] else 1 - if_good
            bad *= if_bad if seen[check] else 1 - if_bad
    return good / (good + bad)


def test_c_rho_zero_matches_naive_bayes() -> None:
    model = headline_model(point_weight(0.0))
    for seen in all_states(CHECKS):
        assert model.p_ok(seen) == pytest.approx(naive_bayes(seen), abs=1e-9), seen


# --- D. Learned behaviour

REVIEWERS = tuple(f"rev_{i}" for i in range(5))
N_FITS = 40
N_TRAIN = 200
N_TEST = 60_000
CHECK_COST = 1.0
BAD_ACTION = 25.0 * CHECK_COST


@dataclass(frozen=True)
class Sample:
    good: BoolArray  # (n,)
    passed: BoolArray  # (n, reviewers)


Generator = Callable[[np.random.Generator, int], Sample]


def shared_factor(rho: float) -> Generator:
    """The model's own assumption: one hidden normal factor with correlation rho."""

    def draw(rng: np.random.Generator, n: int) -> Sample:
        good = rng.random(n) < PRIOR_GOOD
        factor = rng.standard_normal((n, 1))
        own = rng.standard_normal((n, len(REVIEWERS)))
        threshold = np.where(good, ndtri(0.85), ndtri(0.25))[:, None]
        return Sample(good, np.sqrt(rho) * factor + np.sqrt(1 - rho) * own < threshold)

    return draw


def copying(probability: float) -> Generator:
    """Not the model's assumption: reviewers copy one shared verdict with this probability."""

    def draw(rng: np.random.Generator, n: int) -> Sample:
        good = rng.random(n) < PRIOR_GOOD
        p_pass = np.where(good, 0.85, 0.25)[:, None]
        shared = rng.random((n, 1)) < p_pass
        own = rng.random((n, len(REVIEWERS))) < p_pass
        copies = rng.random((n, len(REVIEWERS))) < probability
        return Sample(good, np.where(copies, shared, own))

    return draw


def to_traces(sample: Sample) -> list[Trace]:
    return [
        Trace(id=str(i), outcome=bool(y), signals=dict(zip(REVIEWERS, z.tolist(), strict=True)))
        for i, (y, z) in enumerate(zip(sample.good, sample.passed, strict=True))
    ]


def gate_cost(model: EvidenceModel, test: Sample) -> float:
    """Mean cost of an act-or-check gate, where checking everything costs 100.

    The posterior depends only on which reviewers passed, so score each pattern once.
    """
    patterns, inverse = np.unique(test.passed, axis=0, return_inverse=True)
    p_ok = np.array(
        [model.p_ok(dict(zip(REVIEWERS, row.tolist(), strict=True))) for row in patterns]
    )[inverse.ravel()]
    act = (1 - p_ok) * BAD_ACTION < CHECK_COST
    cost = np.where(act, np.where(test.good, 0.0, BAD_ACTION), CHECK_COST)
    return float(cost.mean() / CHECK_COST * 100)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("generate", "votes", "independent_cost", "model_cost"),
    [
        pytest.param(shared_factor(0.0), 4.7, 67, 69, id="independent"),
        pytest.param(shared_factor(0.3), 2.9, 107, 84, id="shared-0.3"),
        pytest.param(shared_factor(0.6), 2.0, 164, 102, id="shared-0.6"),
        pytest.param(copying(0.4), 3.0, 110, 80, id="copying-0.4"),
        pytest.param(copying(0.7), 1.7, 200, 100, id="copying-0.7"),
    ],
)
def test_d_learned_behaviour(
    generate: Generator, votes: float, independent_cost: float, model_cost: float
) -> None:
    rng = np.random.default_rng(0)
    test = generate(rng, N_TEST)
    together = {"llm": REVIEWERS}
    # One family per reviewer is exactly the assumption that they are independent.
    apart = {name: (name,) for name in REVIEWERS}

    costs = []
    for _ in range(N_FITS):
        traces = to_traces(generate(rng, N_TRAIN))
        costs.append((gate_cost(fit(traces, apart), test), gate_cost(fit(traces, together), test)))
    independent, model = np.mean(costs, axis=0)

    # The plan sets no tolerance for votes; the table is rounded to 0.1, so allow one unit.
    assert effective_votes(test.passed != test.good[:, None]) == pytest.approx(votes, abs=0.1)
    assert (model < independent) == (model_cost < independent_cost), (independent, model)
    assert model == pytest.approx(model_cost, abs=8)
