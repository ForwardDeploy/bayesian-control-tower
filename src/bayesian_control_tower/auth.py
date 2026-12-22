"""Optional bearer-token check in front of the A2A server."""

import hmac
from collections.abc import Collection

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class BearerAuth:
    """Reject any HTTP request without a known token, except those for `public_path`.

    Clients read the agent card at `public_path` to learn that a token is needed.
    """

    def __init__(self, app: ASGIApp, tokens: Collection[str], public_path: str) -> None:
        if not tokens:
            raise ValueError("BearerAuth needs at least one token")
        self._app = app
        self._tokens = [token.encode() for token in tokens]
        self._public_path = public_path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or scope.get("path") == self._public_path:
            await self._app(scope, receive, send)
            return
        headers = [value for name, value in scope["headers"] if name == b"authorization"]
        if len(headers) == 1 and self._accepts(headers[0]):
            await self._app(scope, receive, send)
            return
        challenge = 'Bearer error="invalid_token"' if headers else "Bearer"
        response = JSONResponse(
            {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": "Bearer token needed"}},
            status_code=401,
            headers={"WWW-Authenticate": challenge},
        )
        await response(scope, receive, send)

    def _accepts(self, header: bytes) -> bool:
        scheme, _, token = header.partition(b" ")
        # Compare against every token, in constant time, so timing reveals nothing.
        matches = [hmac.compare_digest(token.strip(), known) for known in self._tokens]
        return scheme.lower() == b"bearer" and any(matches)
