"""Unit tests for the decision function. All numbers here are synthetic."""

import numpy as np
import pytest
from pydantic import ValidationError

from bayesian_control_tower.core import RHO_GRID, Costs, EvidenceModel, decide


def one_check_model(prior_good: float) -> EvidenceModel:
    return EvidenceModel(
        families={"tool": ("tests",)},
        prior_good=prior_good,
        pass_if_bad={"tests": 0.1},
        pass_if_good={"tests": 0.9},
        rho_weights={"tool": np.eye(len(RHO_GRID))[0]},
    )


def test_losses_match_hand_calculation() -> None:
    costs = Costs(bad_action=50, human=5, missed=10, checks={"tests": 1.0})
    decision = decide(one_check_model(0.5), {}, costs)
    # P(pass) = 0.5. Pass: p = 0.9, best is ACT or ESCALATE at 5. Fail: p = 0.1, best is STOP at 1.
    assert decision.losses == pytest.approx(
        {"ACT": 25.0, "ESCALATE": 5.0, "STOP": 5.0, "CHECK:tests": 1.0 + 0.5 * 5 + 0.5 * 1}
    )
    assert (decision.action, decision.check) == ("CHECK", "tests")


@pytest.mark.parametrize(
    ("prior_good", "action"), [(0.99, "ACT"), (0.7, "ESCALATE"), (0.05, "STOP")]
)
def test_final_actions(prior_good: float, action: str) -> None:
    decision = decide(one_check_model(prior_good), {}, Costs(bad_action=50, human=5, missed=10))
    assert (decision.action, decision.check) == (action, None)
    assert decision.p_ok == pytest.approx(prior_good)


def test_check_already_seen_is_not_offered() -> None:
    costs = Costs(bad_action=50, human=5, missed=10, checks={"tests": 0.0})
    assert "CHECK:tests" not in decide(one_check_model(0.5), {"tests": True}, costs).losses


def test_check_without_a_cost_is_not_offered() -> None:
    decision = decide(one_check_model(0.5), {}, Costs(bad_action=50, human=5, missed=10))
    assert set(decision.losses) == {"ACT", "ESCALATE", "STOP"}


def test_rejects_cost_for_unknown_check() -> None:
    costs = Costs(bad_action=50, human=5, missed=10, checks={"stray": 1.0})
    with pytest.raises(ValueError, match="stray"):
        decide(one_check_model(0.5), {}, costs)


@pytest.mark.parametrize(
    "bad", [{"bad_action": -1}, {"human": float("nan")}, {"checks": {"tests": -1}}]
)
def test_rejects_invalid_costs(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Costs.model_validate({"bad_action": 50, "human": 5, "missed": 10, **bad})
