"""Read the context actually allocated to a running Ollama model."""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

import httpx

from openhands.sdk.llm.utils.litellm_provider import LLMProvider
from openhands.sdk.llm.utils.runtime_metadata import (
    RUNTIME_METADATA_TIMEOUT_SECONDS,
    ModelRuntimeMetadata,
)


if TYPE_CHECKING:
    from openhands.sdk.llm.llm import LLM


def _ollama_route(llm: LLM) -> tuple[str, str] | None:
    native = llm.model.startswith(("ollama/", "ollama_chat/"))
    if not llm.base_url and not native:
        return None
    try:
        base = urlsplit(llm.base_url or "http://localhost:11434")
        if not native and base.port != 11434:
            return None
    except ValueError:
        return None
    if base.scheme not in {"http", "https"} or not base.hostname:
        return None

    provider = LLMProvider.from_model(model=llm.model, api_base=llm.base_url)
    if provider.name not in {"ollama", "ollama_chat", "openai"}:
        return None

    path = base.path.rstrip("/").removesuffix("/v1").removesuffix("/api")
    url = urlunsplit((base.scheme, base.netloc, f"{path}/api/ps", "", ""))
    model = provider.model
    if ":" not in model.rsplit("/", 1)[-1]:
        model += ":latest"
    return url, model


def is_ollama_runtime_route(llm: LLM) -> bool:
    return _ollama_route(llm) is not None


async def aresolve_ollama(llm: LLM) -> ModelRuntimeMetadata | None:
    route = _ollama_route(llm)
    if route is None:
        return None
    url, model = route
    async with httpx.AsyncClient(timeout=RUNTIME_METADATA_TIMEOUT_SECONDS) as client:
        response = await client.get(url)
        response.raise_for_status()
    for running in response.json().get("models", []):
        if model not in (running.get("name"), running.get("model")):
            continue
        limit = running.get("context_length")
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            return ModelRuntimeMetadata(
                source="ollama_running_model",
                max_input_tokens=limit,
                confidence="exact",
            )
    return None
