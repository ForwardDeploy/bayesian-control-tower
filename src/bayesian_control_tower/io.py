"""Read traces and families from disk."""

from pathlib import Path

from pydantic import ValidationError

from bayesian_control_tower.core import Families, Trace


def read_traces(path: str | Path) -> list[Trace]:
    """Read one JSON trace per line. Blank lines are skipped."""
    traces: list[Trace] = []
    seen_ids: set[str] = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            trace = Trace.model_validate_json(line)
        except ValidationError as error:
            raise ValueError(f"{path}, line {number}: {error}") from error
        if trace.id in seen_ids:
            raise ValueError(f"{path}, line {number}: duplicate id {trace.id!r}")
        seen_ids.add(trace.id)
        traces.append(trace)
    return traces


def read_families(path: str | Path) -> Families:
    """Read a YAML mapping of family name to a list of check names."""
    import yaml  # part of the [audit] and [server] extras, not the base install

    try:
        return Families.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except (ValidationError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: {error}") from error
