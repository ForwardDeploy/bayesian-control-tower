"""A2A executor for the decide skill: typed JSON in, a Decision out."""

import structlog
from a2a.helpers.proto_helpers import get_data_parts, new_data_part, new_message, new_text_part
from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue_v2 import EventQueue
from a2a.utils.errors import InvalidParamsError, UnsupportedOperationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bayesian_control_tower.agent.explainer import Explain
from bayesian_control_tower.core import Costs, Tower

logger = structlog.get_logger(__name__)


class DecideRequest(BaseModel):
    """The payload of the decide skill."""

    model_config = ConfigDict(extra="forbid")

    signals: dict[str, bool] = Field(description="Checks that have run, and whether each passed")
    costs: Costs
    explain: bool = Field(default=False, description="Also return a plain-English explanation")


class DecideExecutor(AgentExecutor):
    """Answers each message with one data part holding the Decision.

    If an explanation was asked for, a text part follows. The decision never depends on it.
    """

    def __init__(self, tower: Tower, explain: Explain | None = None) -> None:
        self._tower = tower
        self._explain = explain

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        request = _parse(context)
        if request.explain and self._explain is None:
            raise InvalidParamsError("explain is not available: EXPLAINER_MODEL is not set")
        try:
            decision = self._tower.decide(request.signals, request.costs)
        except ValueError as error:
            raise InvalidParamsError(str(error)) from error
        logger.info("decide", action=decision.action, check=decision.check, p_ok=decision.p_ok)

        parts = [new_data_part(decision.model_dump(), media_type="application/json")]
        if request.explain and self._explain is not None:
            try:
                text = await self._explain(request.signals, request.costs, decision)
            except Exception:  # any provider failure; the decision still stands
                logger.exception("explain_failed")
                text = "No explanation: the explainer model failed. The decision is unaffected."
            parts.append(new_text_part(text))
        await event_queue.enqueue_event(new_message(parts, context_id=context.context_id))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise UnsupportedOperationError("decide answers immediately; there is nothing to cancel")


def _parse(context: RequestContext) -> DecideRequest:
    payloads = get_data_parts(context.message.parts) if context.message else []
    if len(payloads) != 1:
        raise InvalidParamsError(
            "send exactly one data part, such as "
            '{"signals": {"rev_a": true}, "costs": {"bad_action": 50, "human": 5, "missed": 10}}'
        )
    try:
        return DecideRequest.model_validate(payloads[0])
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'payload'}: {e['msg']}" for e in error.errors()
        )
        raise InvalidParamsError(problems) from error
