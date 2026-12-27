"""Render an audit as Markdown."""

from bayesian_control_tower.core.audit import AuditReport, Estimate


def render_markdown(report: AuditReport, *, note: str = "") -> str:
    """The audit as a Markdown page, with its charts expected alongside it."""
    lines = ["# Panel audit", ""]
    if note:
        lines += [f"> {note}", ""]
    lines += [
        f"{report.n_traces} labelled cases. Share that turned out good: "
        f"{_show(report.prior_good, percent=True)}. Brackets are 95% intervals.",
        "",
    ]
    if report.warnings:
        lines += ["## Warnings", "", *(f"- {warning}" for warning in report.warnings), ""]
    lines += [
        "## How many votes do you really have?",
        "",
        "| Panel | Checks | Effective votes | Blind-spot correlation (rho) | Cases |",
        "|---|---|---|---|---|",
    ]
    for panel in report.panels:
        votes = _show(panel.effective_votes) if panel.effective_votes else "undefined"
        if panel.note:
            votes += f" ({panel.note})"
        rho = _show(panel.rho, digits=2) if panel.rho else "n/a"
        lines.append(f"| {panel.name} | {len(panel.checks)} | {votes} | {rho} | {panel.n_cases} |")
    if not report.panels:
        lines.append("| (needs at least two checks) | | | | |")
    lines += [
        "",
        "![Nominal and effective votes](effective_votes.png)",
        "",
        "## Reliability",
        "",
        "| Check | Family | Passes good cases | Passes bad cases | Good / bad cases |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {c.check} | {c.family} | {_show(c.pass_if_good, percent=True)} "
        f"| {_show(c.pass_if_bad, percent=True)} | {c.n_good} / {c.n_bad} |"
        for c in report.checks
    ]
    names = [c.check for c in report.checks]
    lines += [
        "",
        "## Do the checks make the same mistakes?",
        "",
        "Correlation of errors: 0 means unrelated mistakes, 1 means identical ones.",
        "",
        "| | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
    ]
    lines += [
        f"| **{name}** | " + " | ".join("n/a" if r is None else f"{r:.2f}" for r in row) + " |"
        for name, row in zip(names, report.error_correlation, strict=True)
    ]
    lines += ["", "![Error correlation](error_correlation.png)", ""]
    return "\n".join(lines)


def _show(estimate: Estimate, *, percent: bool = False, digits: int = 1) -> str:
    def number(value: float) -> str:
        return f"{value:.0%}" if percent else f"{value:.{digits}f}"

    if estimate.low is None or estimate.high is None:
        return number(estimate.value)
    return f"{number(estimate.value)} [{number(estimate.low)}, {number(estimate.high)}]"
