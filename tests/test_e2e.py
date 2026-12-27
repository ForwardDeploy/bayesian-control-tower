"""End to end over real HTTP, using the official A2A client. All data here is synthetic.

By default this starts `serve` as its own process. Set BCT_E2E_URL to test a server that is
already running on the bundled traces, such as a container (`make e2e-docker`), and
BCT_E2E_TOKEN to a token it accepts.
"""

import asyncio
import os
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from a2a.client import AuthInterceptor, ClientCallContext, ClientConfig, create_client
from a2a.client.auth.credentials import CredentialService
from a2a.client.errors import A2AClientError
from a2a.helpers.proto_helpers import get_data_parts, new_data_message
from a2a.types.a2a_pb2 import Role, SendMessageRequest
from a2a.utils.errors import A2AError

from bayesian_control_tower import Costs, Decision, Tower
from bayesian_control_tower.io import read_families, read_traces

DATA = Path(__file__).parent.parent / "examples" / "synthetic"
COSTS = Costs(bad_action=50, human=5, missed=10, checks={"tests": 2})
BINDINGS = ["JSONRPC", "HTTP+JSON"]
TOKEN = os.environ.get("BCT_E2E_TOKEN") or secrets.token_hex(32)


@pytest.fixture(scope="module")
def url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    if running := os.environ.get("BCT_E2E_URL"):
        yield running
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    env = os.environ | {
        "TRACES_PATH": str(DATA / "traces.jsonl"),
        "FAMILIES_PATH": str(DATA / "families.yaml"),
        "HOST": "127.0.0.1",
        "PORT": str(port),
        "PUBLIC_URL": address,
        "EXPLAINER_MODEL": "",
        "AUTH_TOKENS": TOKEN,
    }
    log = tmp_path_factory.mktemp("server") / "server.log"
    with log.open("w") as output:
        server = subprocess.Popen(
            [sys.executable, "-m", "bayesian_control_tower.server"],
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                httpx.get(f"{address}/.well-known/agent-card.json").raise_for_status()
                break
            except httpx.HTTPError:
                if server.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(f"server did not start:\n{log.read_text()}")
                time.sleep(0.1)
        yield address
    finally:
        server.terminate()
        server.wait(timeout=10)


class OneToken(CredentialService):
    def __init__(self, token: str) -> None:
        self._token = token

    async def get_credentials(
        self, security_scheme_name: str, context: ClientCallContext | None
    ) -> str | None:
        return self._token if security_scheme_name == "bearer" else None


async def ask(url: str, binding: str, payload: dict[str, Any], token: str = TOKEN) -> Decision:
    client = await create_client(
        url,
        ClientConfig(supported_protocol_bindings=[binding]),
        interceptors=[AuthInterceptor(OneToken(token))],
    )
    async with client:
        request = SendMessageRequest(message=new_data_message(payload, role=Role.ROLE_USER))
        (reply,) = [event async for event in client.send_message(request)]
    (data,) = get_data_parts(reply.message.parts)
    return Decision.model_validate(data)


@pytest.mark.parametrize("binding", BINDINGS)
async def test_an_agent_works_a_case_from_first_review_to_action(url: str, binding: str) -> None:
    """Each answer over the wire must equal the library's, up to the final action."""
    tower = Tower.fit(read_traces(DATA / "traces.jsonl"), read_families(DATA / "families.yaml"))
    actions = []
    signals: dict[str, bool] = {}
    for check in ("rev_a", "rev_b", "rev_c", "tests"):
        signals[check] = True
        decision = await ask(url, binding, {"signals": signals, "costs": COSTS.model_dump()})
        expected = tower.decide(signals, COSTS)
        assert (decision.action, decision.check) == (expected.action, expected.check)
        # The server may run on another platform, where the last digits of a float can differ.
        assert decision.p_ok == pytest.approx(expected.p_ok, abs=1e-9)
        assert decision.losses == pytest.approx(expected.losses, abs=1e-9)
        actions.append((decision.action, decision.check))
    assert actions[-2:] == [("CHECK", "tests"), ("ACT", None)]


@pytest.mark.parametrize("binding", BINDINGS)
async def test_bad_input_reaches_the_client_as_an_error(url: str, binding: str) -> None:
    payload = {"signals": {"stray": True}, "costs": COSTS.model_dump()}
    with pytest.raises((A2AError, A2AClientError), match="stray"):
        await ask(url, binding, payload)


@pytest.mark.parametrize("binding", BINDINGS)
async def test_a_wrong_token_is_refused(url: str, binding: str) -> None:
    payload = {"signals": {}, "costs": COSTS.model_dump()}
    with pytest.raises(A2AClientError, match="401"):
        await ask(url, binding, payload, token="x" * 64)


async def test_parallel_requests_do_not_mix_answers(url: str) -> None:
    payloads = [{"signals": {"rev_a": i % 2 == 0}, "costs": COSTS.model_dump()} for i in range(20)]
    answers = await asyncio.gather(*(ask(url, "HTTP+JSON", p) for p in payloads))
    assert len({a.p_ok for a in answers[::2]}) == len({a.p_ok for a in answers[1::2]}) == 1
    assert answers[0].p_ok > answers[1].p_ok
