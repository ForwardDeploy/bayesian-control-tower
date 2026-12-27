"""Typed inputs and outputs of the core."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Action = Literal["ACT", "CHECK", "ESCALATE", "STOP"]
Cost = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class Trace(BaseModel):
    """One logged case: what the checks said and how it turned out."""

    model_config = ConfigDict(frozen=True)

    id: str
    outcome: bool = Field(description="True if the case turned out good")
    signals: dict[str, bool] = Field(description="Check name to passed; omit checks that never ran")


class Costs(BaseModel):
    """What each mistake and each check costs, all in the same unit."""

    model_config = ConfigDict(frozen=True)

    bad_action: Cost = Field(description="Acting when the outcome is bad")
    human: Cost = Field(description="Escalating to a person")
    missed: Cost = Field(description="Stopping when the outcome would have been good")
    checks: dict[str, Cost] = Field(
        default_factory=dict, description="Price of each check that may still be run"
    )


class Decision(BaseModel):
    """The action with the lowest expected loss, and the losses it was chosen from."""

    model_config = ConfigDict(frozen=True)

    action: Action
    check: str | None = Field(default=None, description="Which check to run, if action is CHECK")
    p_ok: float = Field(ge=0.0, le=1.0, description="P(good | checks seen so far)")
    losses: dict[str, float] = Field(description="Expected loss by option; checks are CHECK:<name>")
