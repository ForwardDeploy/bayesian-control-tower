"""Tests for the audit and the Tower front door. All data here is synthetic."""

import numpy as np
import pytest

from bayesian_control_tower import Costs, Families, Tower, Trace
from bayesian_control_tower.core import AuditReport, decide

REVIEWERS = ("a", "b", "c")
FAMILIES = {"llm": REVIEWERS, "tool": ("tests",)}


def make_traces(copying: float, n: int = 400, seed: int = 0) -> list[Trace]:
    """Reviewers repeat one shared verdict with probability `copying`; tests are independent."""
    rng = np.random.default_rng(seed)
    traces = []
    for i in range(n):
        good = bool(rng.random() < 0.6)
        p_pass = 0.85 if good else 0.25
        shared = bool(rng.random() < p_pass)
        signals = {
            name: shared if rng.random() < copying else bool(rng.random() < p_pass)
            for name in REVIEWERS
        }
        signals["tests"] = bool(rng.random() < (0.9 if good else 0.1))
        traces.append(Trace(id=str(i), outcome=good, signals=signals))
    return traces


def panel(report: AuditReport, name: str):  # noqa: ANN201
    return next(p for p in report.panels if p.name == name)


class TestFamilies:
    def test_lists_every_check(self) -> None:
        assert Families.model_validate(FAMILIES).checks == (*REVIEWERS, "tests")

    @pytest.mark.parametrize(
        "bad", [{}, {"llm": []}, {"llm": ["a", "a"]}, {"llm": ["a"], "tool": ["a"]}, {"llm": "a"}]
    )
    def test_rejects(self, bad: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            Families.model_validate(bad)


class TestAudit:
    def test_votes_and_intervals_track_copying(self) -> None:
        independent = panel(Tower.fit(make_traces(0.0), FAMILIES).audit(), "llm").effective_votes
        copied = panel(Tower.fit(make_traces(0.8), FAMILIES).audit(), "llm").effective_votes
        assert independent.low < 3 < independent.high
        assert copied.low < copied.value < copied.high < 2

    def test_bootstrap_interval_covers_the_large_sample_value(self) -> None:
        truth = panel(Tower.fit(make_traces(0.5, n=20_000), FAMILIES).audit(), "llm")
        covered = 0
        for seed in range(40):
            tower = Tower.fit(make_traces(0.5, n=200, seed=seed + 1), FAMILIES)
            votes = panel(tower.audit(), "llm").effective_votes
            covered += votes.low <= truth.effective_votes.value <= votes.high
        assert covered >= 34  # 95% intervals; 34 of 40 allows for simulation noise

    def test_reliability_agrees_with_the_model(self) -> None:
        tower = Tower.fit(make_traces(0.3), FAMILIES)
        for c in tower.audit().checks:
            assert c.pass_if_good.value == pytest.approx(tower.model.pass_if_good[c.check])
            assert c.pass_if_bad.value == pytest.approx(tower.model.pass_if_bad[c.check])
            assert c.pass_if_good.low < c.pass_if_good.value < c.pass_if_good.high

    def test_error_correlation_is_symmetric_and_separates_families(self) -> None:
        matrix = np.array(Tower.fit(make_traces(0.8), FAMILIES).audit().error_correlation)
        assert matrix == pytest.approx(matrix.T)
        assert np.diag(matrix) == pytest.approx(1.0)
        assert matrix[0, 1] > 0.5 > 0.2 > abs(matrix[0, 3])

    def test_same_seed_same_report(self) -> None:
        tower = Tower.fit(make_traces(0.3), FAMILIES)
        assert tower.audit(seed=1) == tower.audit(seed=1)

    def test_a_perfect_check_is_reported_as_undefined(self) -> None:
        traces = [
            t.model_copy(update={"signals": {**t.signals, "a": t.outcome}})
            for t in make_traces(0.0)
        ]
        report = Tower.fit(traces, FAMILIES).audit()
        assert panel(report, "llm").effective_votes is None
        assert "undefined" in panel(report, "llm").note
        assert report.error_correlation[0][1] is None

    def test_a_check_that_nearly_never_errs_gets_no_interval(self) -> None:
        traces = [
            t.model_copy(update={"signals": {**t.signals, "a": t.outcome if i else not t.outcome}})
            for i, t in enumerate(make_traces(0.0))
        ]
        votes = panel(Tower.fit(traces, FAMILIES).audit(), "llm")
        assert votes.effective_votes.low is None
        assert "too few errors" in votes.note

    def test_warns_about_missing_checks_and_small_samples(self) -> None:
        traces = make_traces(0.0, n=40)
        signals = {k: v for k, v in traces[0].signals.items() if k != "tests"}
        traces[0] = traces[0].model_copy(update={"signals": signals})
        warnings = "\n".join(Tower.fit(traces, FAMILIES).audit().warnings)
        assert "tests: did not run on 1 of 40" in warnings
        assert "a: only" in warnings

    def test_warns_about_a_check_that_is_backwards(self) -> None:
        traces = [
            t.model_copy(update={"signals": {**t.signals, "tests": not t.outcome}})
            for t in make_traces(0.0)
        ]
        warnings = Tower.fit(traces, FAMILIES).audit().warnings
        assert any(w.startswith("tests: passes bad cases") for w in warnings)

    def test_never_run_and_one_sided_data_do_not_crash(self) -> None:
        traces = [Trace(id="1", outcome=True, signals={"a": True})]
        report = Tower.fit(traces, FAMILIES).audit()
        assert all(p.effective_votes is None for p in report.panels)


def test_tower_decide_is_the_core_decision() -> None:
    tower = Tower.fit(make_traces(0.5), FAMILIES)
    costs = Costs(bad_action=50, human=5, missed=10, checks={"tests": 1})
    assert tower.decide({"a": True}, costs) == decide(tower.model, {"a": True}, costs)
