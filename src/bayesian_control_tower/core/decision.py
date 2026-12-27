"""Pick the action with the lowest expected loss, looking one check ahead."""

from collections.abc import Mapping

from bayesian_control_tower.core.evidence import EvidenceModel
from bayesian_control_tower.core.schemas import Action, Costs, Decision


def decide(model: EvidenceModel, seen: Mapping[str, bool], costs: Costs) -> Decision:
    """Act, escalate, stop, or run one more check, given the checks seen so far.

    Only checks with a price in `costs.checks` that have not run yet are considered. On a tie,
    a final action beats a check, in the order ACT, ESCALATE, STOP.
    """
    if unknown := set(costs.checks) - set(model.checks):
        raise ValueError(f"costs given for unknown checks: {sorted(unknown)}")

    p_ok = model.p_ok(seen)
    final = _final_losses(p_ok, costs)
    options: dict[tuple[Action, str | None], float] = {
        (action, None): loss for action, loss in final.items()
    }
    for check, price in costs.checks.items():
        if check not in seen:
            options["CHECK", check] = price + _expected_loss_after(model, check, seen, costs)

    action, chosen = min(options, key=lambda option: options[option])
    return Decision(
        action=action,
        check=chosen,
        p_ok=p_ok,
        losses={a if c is None else f"{a}:{c}": loss for (a, c), loss in options.items()},
    )


def _final_losses(p_ok: float, costs: Costs) -> dict[Action, float]:
    return {
        "ACT": (1 - p_ok) * costs.bad_action,
        "ESCALATE": costs.human,
        "STOP": p_ok * costs.missed,
    }


def _expected_loss_after(
    model: EvidenceModel, check: str, seen: Mapping[str, bool], costs: Costs
) -> float:
    """Expected loss of the best final action once `check` has reported."""
    p_pass = model.p_pass(check, seen)
    if_pass, if_fail = (
        min(_final_losses(model.p_ok({**seen, check: result}), costs).values())
        for result in (True, False)
    )
    return p_pass * if_pass + (1 - p_pass) * if_fail
