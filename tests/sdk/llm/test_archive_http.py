import asyncio

import httpx

from openhands.sdk.llm.archive_http import attempt_directory, install_http_archive


def test_generation_entities_preserved_in_sync_and_async_streams(tmp_path, monkeypatch):
    # Restore the process-wide HTTPX methods after this test.
    for client in (httpx.Client, httpx.AsyncClient):
        monkeypatch.setattr(client, "_send_single_request", client._send_single_request)
    install_http_archive()
    request_body = b'{"input":"complete request"}'
    stream_body = b'data: {"type":"extra.provider.event"}\n\ndata: [DONE]\n\n'

    def reply(request):
        assert request.content == request_body
        return httpx.Response(200, stream=httpx.ByteStream(stream_body))

    async def async_call():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            async with client.stream(
                "POST", "https://model.test/v1/responses", content=request_body
            ) as response:
                assert await response.aread() == stream_body

    token = attempt_directory.set(tmp_path)
    try:
        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            with client.stream(
                "POST", "https://model.test/v1/responses", content=request_body
            ) as response:
                assert response.read() == stream_body
        asyncio.run(async_call())
    finally:
        attempt_directory.reset(token)

    exchanges = list((tmp_path / "http").iterdir())
    assert len(exchanges) == 2
    for exchange in exchanges:
        assert (exchange / "request.body").read_bytes() == request_body
        assert (exchange / "response.body").read_bytes() == stream_body
