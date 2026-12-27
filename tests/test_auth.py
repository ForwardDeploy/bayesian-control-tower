"""Tests for the optional bearer-token check. All data here is synthetic."""

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient, Response
from pydantic import ValidationError
from structlog.testing import capture_logs

from bayesian_control_tower.auth import BearerAuth
from bayesian_control_tower.config import Settings
from bayesian_control_tower.server import create_app, main

DATA = Path(__file__).parent.parent / "examples" / "synthetic"
ALICE, BOB = "a" * 64, "b" * 64
CARD = "/.well-known/agent-card.json"
COSTS = {"bad_action": 50, "human": 5, "missed": 10}
SEND = {
    "message": {
        "messageId": "1",
        "role": "ROLE_USER",
        "parts": [{"data": {"signals": {}, "costs": COSTS}}],
    }
}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # away from any local .env
    for name in ("AUTH_TOKENS", "EXPLAINER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRACES_PATH", str(DATA / "traces.jsonl"))
    monkeypatch.setenv("FAMILIES_PATH", str(DATA / "families.yaml"))


async def call(method: str, path: str, headers: list[tuple[str, str]] | None = None) -> Response:
    transport = ASGITransport(app=create_app())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(
            method,
            path,
            headers=[("A2A-Version", "1.0"), *(headers or [])],
            json=SEND if method == "POST" else None,
        )


@pytest.mark.parametrize("header", [f"Bearer {ALICE}", f"bearer {BOB}"])
async def test_any_listed_token_is_accepted(monkeypatch: pytest.MonkeyPatch, header: str) -> None:
    monkeypatch.setenv("AUTH_TOKENS", f"{ALICE}, {BOB}")
    assert (await call("POST", "/message:send", [("Authorization", header)])).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [("Authorization", "")],
        [("Authorization", "Bearer")],
        [("Authorization", "Bearer ")],
        [("Authorization", ALICE)],
        [("Authorization", f"Basic {ALICE}")],
        [("Authorization", f"Bearer {ALICE[:-1]}")],
        [("Authorization", f"Bearer {ALICE},{BOB}")],
        [("Authorization", f"Bearer {ALICE}"), ("Authorization", "Bearer x")],
    ],
)
async def test_anything_else_is_refused(
    monkeypatch: pytest.MonkeyPatch, headers: list[tuple[str, str]]
) -> None:
    monkeypatch.setenv("AUTH_TOKENS", f"{ALICE},{BOB}")
    response = await call("POST", "/message:send", headers)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Bearer")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/"),
        ("POST", "/message:send"),
        ("POST", "/message:stream"),
        ("GET", "/tasks"),
        ("GET", "/tasks/1"),
        ("POST", "/tenant/message:send"),
        ("GET", "/extendedAgentCard"),
        ("GET", CARD + "/"),
        ("GET", "/no-such-page"),
    ],
)
async def test_every_other_route_needs_a_token(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str
) -> None:
    monkeypatch.setenv("AUTH_TOKENS", ALICE)
    assert (await call(method, path)).status_code == 401


async def test_the_card_is_public_and_declares_the_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_TOKENS", ALICE)
    response = await call("GET", CARD)
    assert response.status_code == 200
    card = response.json()
    assert card["securitySchemes"]["bearer"]["httpAuthSecurityScheme"]["scheme"] == "bearer"
    assert "bearer" in card["securityRequirements"][0]["schemes"]
    assert ALICE not in response.text


async def test_without_tokens_the_server_is_open_and_says_so() -> None:
    with capture_logs() as logs:
        assert (await call("POST", "/message:send")).status_code == 200
    assert any(entry["event"] == "no_authentication" for entry in logs)
    assert "securitySchemes" not in (await call("GET", CARD)).json()


@pytest.mark.parametrize("bad", ["short", ",", " ", f"{ALICE},", f"{ALICE},short", "é" * 40])
def test_unusable_tokens_stop_start_up_without_being_shown(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setenv("AUTH_TOKENS", bad)
    with pytest.raises(SystemExit) as stopped:
        main()
    assert "auth_tokens" in str(stopped.value)
    assert ALICE not in str(stopped.value) and "short" not in str(stopped.value)


def test_other_setting_errors_do_not_show_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_TOKENS", ALICE)
    monkeypatch.delenv("TRACES_PATH")
    with pytest.raises(ValidationError) as error:
        Settings()  # type: ignore[call-arg]
    assert ALICE not in str(error.value)
    assert ALICE not in repr(Settings(traces_path=DATA))  # type: ignore[call-arg]


def test_the_check_cannot_be_built_without_tokens() -> None:
    with pytest.raises(ValueError, match="at least one token"):
        BearerAuth(create_app(), tokens=(), public_path=CARD)
