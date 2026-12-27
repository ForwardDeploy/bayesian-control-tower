"""Command line entry point: `bct`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from bayesian_control_tower.core import Tower
from bayesian_control_tower.io import read_families, read_traces
from bayesian_control_tower.report import render_markdown


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bct", description="Audit a panel of agents and checks.")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="write a Markdown report and two charts")
    audit.add_argument("traces", type=Path, help="JSONL file, one labelled case per line")
    audit.add_argument("--families", type=Path, required=True, help="YAML: family to checks")
    audit.add_argument("--out", type=Path, default=Path("audit"), help="output folder")
    audit.add_argument("--note", default="", help="shown on every output, e.g. 'Synthetic data'")
    audit.add_argument("--seed", type=int, default=0, help="seed for the bootstrap intervals")
    args = parser.parse_args(argv)

    try:
        return _audit(args.traces, args.families, args.out, args.note, args.seed)
    except ImportError as error:
        print(f"bct: {error}. Install bayesian-control-tower[audit].", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"bct: {error}", file=sys.stderr)
    return 1


def _audit(traces: Path, families: Path, out: Path, note: str, seed: int) -> int:
    from bayesian_control_tower.charts import effective_votes_chart, error_correlation_chart

    report = Tower.fit(read_traces(traces), read_families(families)).audit(seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(render_markdown(report, note=note), encoding="utf-8")
    error_correlation_chart(report, note=note).savefig(out / "error_correlation.png", dpi=150)
    effective_votes_chart(report, note=note).savefig(out / "effective_votes.png", dpi=150)
    print(f"Wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
