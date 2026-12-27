"""Tests for file reading and `bct audit`. All data here is synthetic."""

from pathlib import Path

import pytest

from bayesian_control_tower.cli import main
from bayesian_control_tower.io import read_families, read_traces

DATA = Path(__file__).parent.parent / "examples" / "synthetic"
TRACES, FAMILIES = str(DATA / "traces.jsonl"), str(DATA / "families.yaml")


def test_audit_writes_report_and_charts(tmp_path: Path) -> None:
    out = tmp_path / "audit"
    assert main(["audit", TRACES, "--families", FAMILIES, "--out", str(out), "--note", "SYN"]) == 0
    report = (out / "report.md").read_text()
    assert "SYN" in report and "| llm | 3 |" in report
    for chart in ("error_correlation.png", "effective_votes.png"):
        assert f"({chart})" in report
        assert (out / chart).read_bytes().startswith(b"\x89PNG")


def test_audit_with_undefined_votes_still_writes(tmp_path: Path) -> None:
    traces, families = tmp_path / "t.jsonl", tmp_path / "f.yaml"
    traces.write_text('{"id": "1", "outcome": true, "signals": {"a": true, "b": true}}\n')
    families.write_text("llm: [a, b]\n")
    args = ["audit", str(traces), "--families", str(families), "--out", str(tmp_path / "out")]
    assert main(args) == 0
    assert "undefined" in (tmp_path / "out" / "report.md").read_text()


def test_audit_reports_bad_input_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = str(tmp_path / "missing.jsonl")
    assert main(["audit", missing, "--families", FAMILIES, "--out", str(tmp_path)]) == 1
    assert "missing.jsonl" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["not json", '{"id": "2", "signals": {}}', '{"id": "1"}'])
def test_read_traces_names_the_bad_line(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text('{"id": "1", "outcome": true, "signals": {"a": true}}\n\n' + bad)
    with pytest.raises(ValueError, match="line 3"):
        read_traces(path)


def test_read_traces_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text('{"id": "1", "outcome": true, "signals": {}}\n' * 2)
    with pytest.raises(ValueError, match="duplicate id"):
        read_traces(path)


@pytest.mark.parametrize("bad", ["llm: [a", "llm: a", "", "llm: [a]\ntool: [a]"])
def test_read_families_rejects_bad_files(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "f.yaml"
    path.write_text(bad)
    with pytest.raises(ValueError, match="f.yaml"):
        read_families(path)
