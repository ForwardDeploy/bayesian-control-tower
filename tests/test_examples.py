"""The README and the notebook must keep matching the code."""

import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).parent.parent


def run_example(name: str) -> str:
    return subprocess.run(
        [sys.executable, ROOT / "examples" / name], capture_output=True, text=True, check=True
    ).stdout


def test_readme_quotes_the_quickstart_output() -> None:
    assert run_example("quickstart.py").strip() in (ROOT / "README.md").read_text()


def test_tutorial_notebook_runs() -> None:
    path = ROOT / "notebooks" / "01_tutorial.ipynb"
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, resources={"metadata": {"path": path.parent}}, timeout=120).execute()
