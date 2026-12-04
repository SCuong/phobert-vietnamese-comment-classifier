"""Bound prediction bodies before form or JSON parsing and prevent response caching."""

from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class PredictionRequestGuard:
    def __init__(self, app: ASGIApp, limits: dict[str, int], error_detail: str):
        self.app = app
        self.limits = limits
        self.error_detail = error_detail

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        limit = self.limits.get(scope["path"].rstrip("/"))
        if limit is None:
            await self.app(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > limit:
                response = JSONResponse(
                    {"detail": self.error_detail},
                    status_code=413,
                    headers={"Cache-Control": "no-store"},
                )
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body"):
                break

        async def receive_body():
            nonlocal body
            if body is None:
                return await receive()
            content = bytes(body)
            body = None
            return {"type": "http.request", "body": content, "more_body": False}

        async def send_no_store(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive_body, send_no_store)
