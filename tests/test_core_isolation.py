"""The core must not pull in the server stack."""

import subprocess
import sys

SERVER_PACKAGES = ("a2a", "google.adk", "anthropic", "openai", "litellm", "uvicorn", "httpx")


def test_importing_core_loads_no_server_packages() -> None:
    code = (
        "import sys, bayesian_control_tower.core; "
        f"print([p for p in {SERVER_PACKAGES!r} if p in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
