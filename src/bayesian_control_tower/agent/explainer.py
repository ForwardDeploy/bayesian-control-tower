"""Optional LLM explainer. It describes a decision already made and never changes it."""

import json
from collections.abc import Awaitable, Callable, Mapping

from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm
from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part

from bayesian_control_tower.core import Costs, Decision

Explain = Callable[[Mapping[str, bool], Costs, Decision], Awaitable[str]]

INSTRUCTION = """
You explain a decision that has already been made by a statistical model fitted to logged outcomes.

The user message is JSON with:
- seen: the checks that have run, and whether each passed
- costs: what each mistake and each check costs
- decision: the chosen action, p_ok (the probability that the case is good) and the expected loss
  of every option. The lowest expected loss was chosen.

In at most four plain sentences, say what was chosen and why it beat the closest alternative.
Use only numbers that appear in the JSON. Never estimate a probability, and never suggest a
different action.
"""


def create_explainer(model: str | BaseLlm) -> Explain:
    """Build an explainer. Raises ValueError straight away if the model name is not recognised."""
    agent = LlmAgent(name="explainer", model=model, instruction=INSTRUCTION)
    _ = agent.canonical_model  # resolves the name now, not on the first request
    runner = InMemoryRunner(agent=agent, app_name="explainer")
    sessions = runner.session_service

    async def explain(seen: Mapping[str, bool], costs: Costs, decision: Decision) -> str:
        prompt = json.dumps(
            {"seen": dict(seen), "costs": costs.model_dump(), "decision": decision.model_dump()}
        )
        session = await sessions.create_session(app_name="explainer", user_id="server")
        try:
            texts = [
                part.text
                async for event in runner.run_async(
                    user_id="server",
                    session_id=session.id,
                    new_message=Content(role="user", parts=[Part(text=prompt)]),
                )
                if event.is_final_response() and event.content
                for part in event.content.parts or []
                if part.text
            ]
        finally:
            await sessions.delete_session(
                app_name="explainer", user_id="server", session_id=session.id
            )
        if not texts:
            raise RuntimeError("the model returned no text")
        return "\n".join(texts)

    return explain
