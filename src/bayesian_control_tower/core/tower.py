"""The front door: fit once from traces, then audit and decide."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Self

from bayesian_control_tower.core.audit import AuditReport, audit
from bayesian_control_tower.core.decision import decide
from bayesian_control_tower.core.evidence import EvidenceModel, fit
from bayesian_control_tower.core.schemas import Costs, Decision, Families, Trace


class Tower:
    """A fitted evidence model together with the traces it was fitted on."""

    def __init__(self, model: EvidenceModel, traces: Sequence[Trace]) -> None:
        self.model = model
        self.traces = traces

    @classmethod
    def fit(cls, traces: Iterable[Trace], families: Families | Mapping[str, Sequence[str]]) -> Self:
        """Learn reliabilities and shared blind spots. See `Families` for how to group checks."""
        rows = tuple(traces)
        return cls(fit(rows, families), rows)

    def audit(self, seed: int = 0) -> AuditReport:
        """How reliable each check is, and how many independent votes each panel is worth."""
        return audit(self.model, self.traces, seed=seed)

    def decide(self, seen: Mapping[str, bool], costs: Costs) -> Decision:
        """Act, check, escalate or stop, given the checks that have reported so far."""
        return decide(self.model, seen, costs)
