"""Keep the generation request and response entities before provider normalization."""

from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from uuid import uuid4

import httpx


attempt_directory: ContextVar[Path | None] = ContextVar(
    "llm_archive_directory", default=None
)


def _exchange(request: httpx.Request) -> Path | None:
    directory = attempt_directory.get()
    if directory is None or request.method != "POST":
        return None
    path = request.url.path.rstrip("/")
    if not path.endswith(
        (
            "/responses",
            "/completions",
            "/messages",
            "/chat",
            "/generate",
            ":generateContent",
            ":streamGenerateContent",
        )
    ):
        return None
    exchange = directory / "http" / uuid4().hex
    exchange.mkdir(parents=True, mode=0o700)
    return exchange


class _SyncBody(httpx.SyncByteStream):
    def __init__(self, stream: httpx.SyncByteStream, path: Path):
        self.stream = stream
        self.path = path

    def __iter__(self):
        with self.path.open("wb") as out:
            for chunk in self.stream:
                out.write(chunk)
                yield chunk

    def close(self):
        self.stream.close()


class _AsyncBody(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, path: Path):
        self.stream = stream
        self.path = path

    async def __aiter__(self):
        with self.path.open("wb") as out:
            async for chunk in self.stream:
                out.write(chunk)
                yield chunk

    async def aclose(self):
        await self.stream.aclose()


def _record_response(response: httpx.Response, exchange: Path, wrap: Callable):
    path = exchange / "response.body"
    if response.is_stream_consumed:
        path.write_bytes(response.content)
        encoding = "identity"
    else:
        response.stream = wrap(response.stream, path)
        encoding = response.headers.get("content-encoding", "identity")
    (exchange / "response.meta").write_text(f"{response.status_code}\n{encoding}\n")


def install_http_archive():
    # HTTPX may already have cached clients. Intercept individual exchanges so
    # SDK calls keep their original transport, proxy, pooling and streaming.
    sync_send = httpx.Client._send_single_request
    async_send = httpx.AsyncClient._send_single_request

    @wraps(sync_send)
    def send(client, request):
        exchange = _exchange(request)
        if exchange:
            (exchange / "request.body").write_bytes(request.read())
        response = sync_send(client, request)
        if exchange:
            _record_response(response, exchange, _SyncBody)
        return response

    @wraps(async_send)
    async def asend(client, request):
        exchange = _exchange(request)
        if exchange:
            (exchange / "request.body").write_bytes(await request.aread())
        response = await async_send(client, request)
        if exchange:
            _record_response(response, exchange, _AsyncBody)
        return response

    httpx.Client._send_single_request = send
    httpx.AsyncClient._send_single_request = asend
