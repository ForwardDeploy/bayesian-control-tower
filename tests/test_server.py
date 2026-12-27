"""In-process tests of the A2A decide skill. All data here is synthetic."""

from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai.types import Content, Part
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from bayesian_control_tower import Costs, Decision, Tower
from bayesian_control_tower.agent import Explain, create_explainer
from bayesian_control_tower.config import Settings
from bayesian_control_tower.io import read_families, read_traces
from bayesian_control_tower.server import build_app, create_app, main

DATA = Path(__file__).parent.parent / "examples" / "synthetic"
COSTS = {"bad_action": 50, "human": 5, "missed": 10, "checks": {"tests": 2}}
SIGNALS = {"rev_a": True, "rev_b": True, "rev_c": True}


@pytest.fixture(scope="module")
def tower() -> Tower:
    return Tower.fit(read_traces(DATA / "traces.jsonl"), read_families(DATA / "families.yaml"))


async def send(tower: Tower, parts: list[dict[str, Any]], explain: Explain | None = None) -> Any:
    transport = ASGITransport(app=build_app(tower, explain=explain))
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            "/message:send",
            headers={"A2A-Version": "1.0"},
            json={"message": {"messageId": "m1", "role": "ROLE_USER", "parts": parts}},
        )


async def test_decide_returns_the_core_decision(tower: Tower) -> None:
    response = await send(tower, [{"data": {"signals": SIGNALS, "costs": COSTS}}])
    assert response.status_code == 200
    (part,) = response.json()["message"]["parts"]
    assert Decision.model_validate(part["data"]) == tower.decide(
        SIGNALS, Costs.model_validate(COSTS)
    )


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([{"text": "should I merge?"}], "exactly one data part"),
        ([{"data": {"signals": {}}}], "costs: Field required"),
        ([{"data": {"signals": {}, "costs": {**COSTS, "human": -1}}}], "costs.human"),
        ([{"data": {"signals": {"stray": True}, "costs": COSTS}}], "stray"),
        ([{"data": {"signals": {}, "costs": COSTS, "signal": {}}}], "signal: Extra"),
        ([{"data": {"signals": {}, "costs": COSTS, "explain": True}}], "EXPLAINER_MODEL"),
        ([{"data": [1, 2]}], "payload"),
    ],
)
async def test_bad_requests_are_rejected_with_a_reason(
    tower: Tower, parts: list[dict[str, Any]], expected: str
) -> None:
    response = await send(tower, parts)
    assert response.status_code == 400
    assert expected in response.text


class FakeLlm(BaseLlm):
    """Echoes its prompt, so tests can see what the model was given."""

    model: str = "fake"

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncIterator[LlmResponse]:
        prompt = llm_request.contents[-1].parts[0].text
        yield LlmResponse(content=Content(role="model", parts=[Part(text=f"ECHO {prompt}")]))


async def test_explanation_follows_an_unchanged_decision(tower: Tower) -> None:
    payload = {"signals": SIGNALS, "costs": COSTS, "explain": True}
    response = await send(tower, [{"data": payload}], create_explainer(FakeLlm()))
    data, text = response.json()["message"]["parts"]
    decision = tower.decide(SIGNALS, Costs.model_validate(COSTS))
    assert Decision.model_validate(data["data"]) == decision
    assert text["text"].startswith("ECHO") and str(decision.p_ok) in text["text"]


async def test_decision_survives_a_failing_explainer(tower: Tower) -> None:
    async def broken(seen: Mapping[str, bool], costs: Costs, decision: Decision) -> str:
        raise ConnectionError("provider is down")

    payload = {"signals": SIGNALS, "costs": COSTS, "explain": True}
    response = await send(tower, [{"data": payload}], broken)
    data, text = response.json()["message"]["parts"]
    assert data["data"]["action"] == "CHECK"
    assert "No explanation" in text["text"] and "provider" not in text["text"]


def test_explainer_rejects_an_unknown_model_at_start_up() -> None:
    with pytest.raises(ValueError, match="no-such-model"):
        create_explainer("no-such-model")


@pytest.mark.parametrize("model", ["openai/any-name", "ollama_chat/any-name", "groq/any-name"])
def test_explainer_accepts_any_provider_without_a_catalogue(model: str) -> None:
    create_explainer(model)


def test_settings_have_no_default_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # away from any local .env
    monkeypatch.delenv("EXPLAINER_MODEL", raising=False)
    settings = Settings(traces_path=DATA / "traces.jsonl", families_path=DATA / "families.yaml")
    assert settings.explainer_model is None
    create_app(settings)


def test_missing_traces_stop_start_up_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRACES_PATH", raising=False)
    monkeypatch.delenv("FAMILIES_PATH", raising=False)
    with pytest.raises(ValidationError, match="traces_path"):
        Settings()  # type: ignore[call-arg]
    with pytest.raises(SystemExit, match="Cannot start"):
        main()
