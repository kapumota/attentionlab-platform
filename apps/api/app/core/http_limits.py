"""Límite efectivo de bytes antes de deserializar solicitudes JSON públicas."""
import math
from threading import Lock
from time import monotonic

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class RequestBodyLimit:
    def __init__(self, app: ASGIApp, max_bytes: int = 256 * 1024):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith("/api/"):
            await self.app(scope, receive, send)
            return
        payload = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            body = event.get("body", b"")
            if len(payload) + len(body) > self.max_bytes:
                await JSONResponse({"detail": "Cuerpo excede 256 KiB"}, status_code=413)(scope, receive, send)
                return
            payload.extend(body)
            if not event.get("more_body", False):
                break
        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": bytes(payload), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


class RequestRateLimit:
    """Límite de POST /api por proceso; no sustituye el límite del proxy.

    Usa el peer del servidor ASGI, nunca interpreta cabeceras del cliente.
    El límite global acota también el número de peers almacenados.
    """

    def __init__(self, app: ASGIApp, per_peer: int = 120, total: int = 600, window: int = 60):
        if not 0 < per_peer <= total or window <= 0:
            raise ValueError("límites de solicitudes inválidos")
        self.app, self.per_peer, self.total, self.window = app, per_peer, total, window
        self._lock = Lock()
        self._end = monotonic() + window
        self._count = 0
        self._peers: dict[str, int] = {}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith("/api/"):
            await self.app(scope, receive, send)
            return
        peer = (scope.get("client") or ("unknown", 0))[0]
        with self._lock:
            now = monotonic()
            if now >= self._end:
                self._end = now + self.window
                self._count = 0
                self._peers.clear()
            count = self._peers.get(peer, 0)
            blocked = count >= self.per_peer or self._count >= self.total
            retry = max(1, math.ceil(self._end - now))
            if not blocked:
                self._count += 1
                self._peers[peer] = count + 1
        if blocked:
            await JSONResponse({"detail": "Límite temporal de solicitudes"}, status_code=429,
                               headers={"Retry-After": str(retry)})(scope, receive, send)
            return
        await self.app(scope, receive, send)
