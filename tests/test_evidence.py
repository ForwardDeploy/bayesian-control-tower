"""Unit tests for the evidence model. All data here is synthetic."""

from itertools import product

import numpy as np
import pytest
from scipy.special import ndtri

from bayesian_control_tower.core import RHO_GRID, EvidenceModel, Trace, effective_votes, fit

PANEL = ("a", "b", "c")


def make_model(rho_weights: np.ndarray) -> EvidenceModel:
    return EvidenceModel(
        families={"llm": PANEL},
        prior_good=0.6,
        pass_if_bad={"a": 0.1, "b": 0.25, "c": 0.4},
        pass_if_good={"a": 0.7, "b": 0.85, "c": 0.95},
        rho_weights={"llm": rho_weights},
    )


def panel_traces(rho: float, n: int = 1000, seed: int = 0) -> list[Trace]:
    rng = np.random.default_rng(seed)
    good = rng.random(n) < 0.6
    latent = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal(
        (n, 3)
    )
    passed = latent < np.where(good, ndtri(0.85), ndtri(0.25))[:, None]
    return [
        Trace(id=str(i), outcome=bool(y), signals=dict(zip(PANEL, z.tolist(), strict=True)))
        for i, (y, z) in enumerate(zip(good, passed, strict=True))
    ]


class TestTrace:
    def test_parses_the_documented_jsonl_row(self) -> None:
        row = '{"id": "1", "outcome": true, "signals": {"rev_a": true, "tests": false}}'
        trace = Trace.model_validate_json(row)
        assert trace.outcome is True
        assert trace.signals == {"rev_a": True, "tests": False}


class TestFit:
    def test_reliability_is_the_beta_posterior_mean(self) -> None:
        traces = [
            Trace(id="1", outcome=True, signals={"a": True, "b": True}),
            Trace(id="2", outcome=True, signals={"a": True}),  # b did not run
            Trace(id="3", outcome=True, signals={"a": False, "b": True}),
            Trace(id="4", outcome=False, signals={"a": False, "b": True}),
        ]
        model = fit(traces, {"llm": ("a", "b")})
        assert model.prior_good == pytest.approx(4 / 6)
        assert model.pass_if_good == pytest.approx({"a": 3 / 5, "b": 3 / 4})
        assert model.pass_if_bad == pytest.approx({"a": 1 / 3, "b": 2 / 3})

    @pytest.mark.parametrize(("rho", "low", "high"), [(0.0, 0.0, 0.15), (0.6, 0.45, 0.75)])
    def test_learns_rho(self, rho: float, low: float, high: float) -> None:
        model = fit(panel_traces(rho), {"llm": PANEL})
        assert low <= float(RHO_GRID @ model.rho_weights["llm"]) <= high

    def test_single_check_family_uses_rho_zero(self) -> None:
        model = fit(panel_traces(0.6), {name: (name,) for name in PANEL})
        for weights in model.rho_weights.values():
            assert weights[0] == 1.0
            assert weights.sum() == 1.0

    def test_rejects_no_traces(self) -> None:
        with pytest.raises(ValueError, match="at least one trace"):
            fit([], {"llm": PANEL})

    def test_rejects_signal_without_a_family(self) -> None:
        with pytest.raises(ValueError, match="stray"):
            fit([Trace(id="1", outcome=True, signals={"stray": True})], {"llm": PANEL})

    def test_rejects_check_in_two_families(self) -> None:
        with pytest.raises(ValueError, match="more than one family"):
            fit(panel_traces(0.0, n=10), {"llm": PANEL, "tool": ("a",)})


class TestEvidenceModel:
    @pytest.mark.parametrize("grid_index", range(len(RHO_GRID)))
    def test_pattern_probabilities_sum_to_one(self, grid_index: int) -> None:
        model = make_model(np.eye(len(RHO_GRID))[grid_index])
        total = sum(
            model.likelihood(dict(zip(PANEL, z, strict=True)))
            for z in product((True, False), repeat=3)
        )
        assert total == pytest.approx([1.0, 1.0], abs=1e-12)

    def test_missing_check_equals_marginalising_over_it(self) -> None:
        model = make_model(np.full(len(RHO_GRID), 1 / len(RHO_GRID)))
        seen = {"a": True, "c": False}
        marginal = model.likelihood({**seen, "b": True}) + model.likelihood({**seen, "b": False})
        assert model.likelihood(seen) == pytest.approx(marginal, abs=1e-12)

    def test_nothing_seen_returns_the_prior(self) -> None:
        assert make_model(np.eye(len(RHO_GRID))[0]).p_ok({}) == pytest.approx(0.6)

    def test_rejects_unknown_check(self) -> None:
        with pytest.raises(ValueError, match="stray"):
            make_model(np.eye(len(RHO_GRID))[0]).p_ok({"stray": True})

    def test_p_pass_rejects_a_check_already_seen(self) -> None:
        with pytest.raises(ValueError, match="already"):
            make_model(np.eye(len(RHO_GRID))[0]).p_pass("a", {"a": True})


class TestEffectiveVotes:
    def test_independent_errors_count_in_full(self) -> None:
        errors = np.random.default_rng(0).random((50_000, 4)) < 0.2
        assert effective_votes(errors) == pytest.approx(4.0, abs=0.1)

    def test_identical_errors_count_once(self) -> None:
        errors = np.random.default_rng(0).random((100, 1)) < 0.3
        assert effective_votes(np.repeat(errors, 4, axis=1)) == pytest.approx(1.0)

    def test_undefined_when_a_check_never_varies(self) -> None:
        errors = np.array([[True, False], [False, False], [True, False]])
        with pytest.raises(ValueError, match="undefined"):
            effective_votes(errors)

    def test_needs_two_checks(self) -> None:
        with pytest.raises(ValueError, match="two checks"):
            effective_votes(np.array([[True], [False]]))
