"""The README example, on bundled SYNTHETIC traces. Its output is quoted in the README.

Run: uv run python examples/quickstart.py
"""

from pathlib import Path

from bayesian_control_tower import Costs, Tower
from bayesian_control_tower.io import read_families, read_traces

DATA = Path(__file__).parent / "synthetic"


def main() -> None:
    traces = read_traces(DATA / "traces.jsonl")
    families = read_families(DATA / "families.yaml")
    costs = Costs(bad_action=50, human=5, missed=10, checks={"tests": 2.0})
    seen = {"rev_a": True, "rev_b": True, "rev_c": True}

    tower = Tower.fit(traces, families)
    naive = Tower.fit(traces, {check: [check] for check in families.checks})
    for label, fitted in (("assuming independence", naive), ("learned blind spots", tower)):
        decision = fitted.decide(seen, costs)
        action = " ".join(filter(None, (decision.action, decision.check)))
        print(f"{label:22} p_ok={decision.p_ok:.3f} -> {action}")

    for panel in tower.audit().panels:
        votes = panel.effective_votes
        assert votes is not None
        print(
            f"{panel.name}: {len(panel.checks)} checks, worth {votes.value:.1f} independent votes "
            f"(95% interval {votes.low:.1f} to {votes.high:.1f})"
        )


if __name__ == "__main__":
    main()
