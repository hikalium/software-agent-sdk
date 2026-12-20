"""Persist the native OpenHands SDK's provider attempts, including retries."""

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import wraps
from inspect import iscoroutinefunction
from pathlib import Path
from uuid import uuid4

from httpx import Response
from pydantic import BaseModel

from openhands.sdk.llm.utils.telemetry import _safe_json
from openhands.sdk.utils.redact import redact_text_secrets

ARCHIVE = Path("/var/lib/openhands/llm-archive")
_current_attempt = ContextVar("openhands_archive_attempt", default=None)

# Keep generation controls; transport credentials, clients and HTTP headers
# are outside the model input. Preserve message and tool content verbatim.
GENERATION_OPTIONS = (
    "temperature", "top_p", "max_tokens", "max_completion_tokens",
    "max_output_tokens", "stream", "stop", "seed", "reasoning", "reasoning_effort",
    "tool_choice", "parallel_tool_calls", "response_format", "text", "include",
    "previous_response_id", "truncation", "store",
)


def as_json(value):
    if isinstance(value, type) and issubclass(value, BaseModel):
        return value.model_json_schema()
    return _safe_json(value)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as file:
        json.dump(value, file, default=as_json, ensure_ascii=False)
    os.replace(temporary, path)


def record_response(response):
    directory = _current_attempt.get()
    if directory is not None:
        write_json(directory / "response.json", response)


def record_chunk(chunk):
    directory = _current_attempt.get()
    if directory is not None:
        with (directory / "stream.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(chunk, default=_safe_json, ensure_ascii=False) + "\n")


def archive_attempt(llm, payload, options):
    @contextmanager
    def attempt(overrides):
        now = datetime.now(UTC)
        directory = ARCHIVE / now.date().isoformat() / uuid4().hex
        directory.mkdir(parents=True, mode=0o700)
        effective = options | overrides
        request = {
            "started_at": now.isoformat(),
            "model": llm.model,
            "usage_id": llm.usage_id,
            "options": {k: effective[k] for k in GENERATION_OPTIONS if k in effective},
            **payload,
        }
        write_json(directory / "request.json", request)
        token = _current_attempt.set(directory)
        try:
            yield
        except BaseException as error:
            details = {
                "type": type(error).__name__,
                "message": redact_text_secrets(str(error)),
            }
            response = getattr(error, "response", None)
            if isinstance(response, Response):
                details["http_status"] = response.status_code
                if response.is_stream_consumed:
                    details["body"] = response.text
            elif getattr(error, "body", None) is not None:
                details["body"] = error.body
            write_json(directory / "error.json", details)
            raise
        finally:
            _current_attempt.reset(token)

    def decorate(call):
        if iscoroutinefunction(call):
            @wraps(call)
            async def async_call(**kwargs):
                with attempt(kwargs):
                    return await call(**kwargs)

            return async_call

        @wraps(call)
        def sync_call(**kwargs):
            with attempt(kwargs):
                return call(**kwargs)

        return sync_call

    return decorate
