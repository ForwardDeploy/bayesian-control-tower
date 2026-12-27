"""Audit charts. Needs the [audit] extra."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from bayesian_control_tower.core.audit import AuditReport

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
NOMINAL, EFFECTIVE = "#84b9f3", "#1b64be"
# Blue and red poles with a neutral midpoint, so that no correlation looks like nothing.
DIVERGING = LinearSegmentedColormap.from_list("bct", ["#257de0", "#efefef", "#ec4647"])


def error_correlation_chart(report: AuditReport, *, note: str = "") -> Figure:
    """Heatmap of how often checks make the same mistakes."""
    names = [c.check for c in report.checks]
    values = np.array(
        [[np.nan if r is None else r for r in row] for row in report.error_correlation], dtype=float
    )
    side = 2.4 + 0.75 * len(names)
    figure = Figure(figsize=(side + 0.8, side), layout="constrained")
    axes = figure.subplots()
    image = axes.imshow(values, cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            value = values[i, j]
            text = "n/a" if np.isnan(value) else f"{value:.2f}"
            axes.text(j, i, text, ha="center", va="center", color=INK, fontsize=10)
    axes.set_xticks(range(len(names)), names, rotation=30, ha="right")
    axes.set_yticks(range(len(names)), names)
    # White gaps between the cells.
    axes.set_xticks(np.arange(len(names) - 1) + 0.5, minor=True)
    axes.set_yticks(np.arange(len(names) - 1) + 0.5, minor=True)
    axes.grid(which="minor", color="white", linewidth=2)
    axes.tick_params(which="both", length=0, colors=MUTED)
    axes.spines[:].set_visible(False)
    bar = figure.colorbar(image, ax=axes, shrink=0.8, ticks=[-1, 0, 1])
    bar.outline.set_visible(False)  # type: ignore[operator]
    bar.ax.tick_params(length=0, colors=MUTED)
    _title(figure, "Do the checks make the same mistakes?", "Correlation of errors", note)
    return figure


def effective_votes_chart(report: AuditReport, *, note: str = "") -> Figure:
    """Number of checks in each panel against the independent votes they are worth."""
    panels = [p for p in report.panels if p.effective_votes is not None]
    figure = Figure(figsize=(7, 1.9 + 0.7 * max(len(panels), 1)), layout="constrained")
    axes = figure.subplots()
    for row, panel in enumerate(panels):
        votes = panel.effective_votes
        assert votes is not None
        if votes.low is not None and votes.high is not None:
            axes.plot([votes.low, votes.high], [row, row], color=EFFECTIVE, linewidth=2, zorder=2)
        axes.scatter(len(panel.checks), row, s=90, color=NOMINAL, zorder=3)
        axes.scatter(votes.value, row, s=90, color=EFFECTIVE, edgecolor="white", zorder=4)
        # Labels on opposite sides, so they stay legible when the two values are close.
        for x, text, offset in (
            (len(panel.checks), str(len(panel.checks)), -18),
            (votes.value, f"{votes.value:.1f}", 9),
        ):
            axes.annotate(
                text, (x, row), (0, offset), textcoords="offset points", ha="center", color=INK
            )
    if panels:
        axes.scatter([], [], s=90, color=NOMINAL, label="Checks in the panel")
        axes.scatter([], [], s=90, color=EFFECTIVE, label="Effective votes (line: 95% interval)")
        figure.legend(loc="outside lower left", ncols=2, frameon=False, labelcolor=MUTED)
    else:
        axes.text(0.5, 0.5, "No panel has defined effective votes", ha="center", color=MUTED)
    axes.set_yticks(range(len(panels)), [p.name for p in panels])
    axes.set_ylim(max(len(panels), 1) - 0.5, -0.6)
    axes.set_xlim(left=0)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(axis="x", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(length=0, colors=MUTED)
    axes.spines[:].set_visible(False)
    _title(figure, "How many votes do you really have?", "", note)
    return figure


def _title(figure: Figure, title: str, subtitle: str, note: str) -> None:
    rest = ". ".join(part.rstrip(".") for part in (subtitle, note) if part)
    figure.suptitle(title + (f"\n{rest}" if rest else ""), color=INK, fontsize=12)
