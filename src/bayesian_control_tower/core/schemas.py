"""Typed inputs and outputs of the core."""

from collections import Counter
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

Action = Literal["ACT", "CHECK", "ESCALATE", "STOP"]
Cost = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class Trace(BaseModel):
    """One logged case: what the checks said and how it turned out."""

    model_config = ConfigDict(frozen=True)

    id: str
    outcome: bool = Field(description="True if the case turned out good")
    signals: dict[str, bool] = Field(description="Check name to passed; omit checks that never ran")


class Families(RootModel[dict[str, Annotated[tuple[str, ...], Field(min_length=1)]]]):
    """Which checks may be wrong for the same reason. You choose both the names and the groups.

    Keys are labels of your own; they only appear in reports. Values are check names, spelled as
    in `Trace.signals`. Every check belongs to exactly one family:

        Families({"llm": ("rev_a", "rev_b", "rev_c"), "tool": ("tests",)})

    Group checks that share a cause of error: the same base model, vendor, prompt or source data.
    The strength of the sharing is learned from traces, so grouping checks that turn out to be
    independent costs little. Splitting checks that do share blind spots is the costly mistake:
    separate families are always treated as independent given the outcome.
    """

    model_config = ConfigDict(frozen=True)

    @property
    def checks(self) -> tuple[str, ...]:
        return tuple(check for members in self.root.values() for check in members)

    @model_validator(mode="after")
    def _one_family_per_check(self) -> Self:
        if not self.root:
            raise ValueError("at least one family is needed")
        if repeated := sorted(c for c, n in Counter(self.checks).items() if n > 1):
            raise ValueError(f"checks listed twice or in more than one family: {repeated}")
        return self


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
