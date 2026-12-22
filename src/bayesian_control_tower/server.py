"""A2A server. Fits a Tower from traces at start-up, then answers decide requests.

Run with `uv run serve`; settings are in config.py.
"""

import sys

import uvicorn
from a2a.server.request_handlers.default_request_handler_v2 import DefaultRequestHandlerV2
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.routes.rest_routes import create_rest_routes
from a2a.server.tasks.inmemory_task_store import InMemoryTaskStore
from a2a.types.a2a_pb2 import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from dotenv import load_dotenv
from starlette.applications import Starlette

from bayesian_control_tower import __version__
from bayesian_control_tower.agent import DecideExecutor, Explain, create_explainer
from bayesian_control_tower.config import Settings
from bayesian_control_tower.core import Tower
from bayesian_control_tower.io import read_families, read_traces

EXAMPLE = (
    '{"signals": {"rev_a": true, "rev_b": true}, '
    '"costs": {"bad_action": 50, "human": 5, "missed": 10, "checks": {"tests": 2}}}'
)


def agent_card(tower: Tower, public_url: str) -> AgentCard:
    checks = ", ".join(tower.model.checks)
    return AgentCard(
        name="bayesian-control-tower",
        description="Decides whether to act, check, escalate or stop, from fitted evidence.",
        version=__version__,
        supported_interfaces=[
            AgentInterface(url=public_url, protocol_binding=binding, protocol_version="1.0")
            for binding in ("JSONRPC", "HTTP+JSON")
        ],
        capabilities=AgentCapabilities(),
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(
                id="decide",
                name="Decide",
                description=(
                    "Send one data part with the checks seen so far and your costs. Returns the "
                    "action with the lowest expected loss, P(good) and the loss of every option. "
                    f"Known checks: {checks}."
                ),
                tags=["decision", "evidence", "bayesian"],
                examples=[EXAMPLE],
                output_modes=["application/json", "text/plain"],
            )
        ],
    )


def build_app(
    tower: Tower, *, public_url: str = "http://localhost:8000", explain: Explain | None = None
) -> Starlette:
    card = agent_card(tower, public_url)
    handler = DefaultRequestHandlerV2(
        agent_executor=DecideExecutor(tower, explain),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(
        routes=[
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, rpc_url="/"),
            *create_rest_routes(handler),
        ]
    )


def create_app(settings: Settings | None = None) -> Starlette:
    """Build the app from settings. Raises ValueError or OSError if they are unusable."""
    load_dotenv(".env")  # model providers read their API keys from the environment
    settings = settings or Settings()  # type: ignore[call-arg]
    tower = Tower.fit(read_traces(settings.traces_path), read_families(settings.families_path))
    explain = create_explainer(settings.explainer_model) if settings.explainer_model else None
    return build_app(tower, public_url=settings.public_url, explain=explain)


def main() -> None:
    try:
        settings = Settings()  # type: ignore[call-arg]
        app = create_app(settings)
    except (ValueError, OSError) as error:
        sys.exit(f"Cannot start: {error}")
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level.lower())


if __name__ == "__main__":
    main()
