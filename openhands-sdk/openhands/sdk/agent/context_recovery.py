"""Bounded recovery from provider-reported context exhaustion."""

from __future__ import annotations

from typing import TYPE_CHECKING

from openhands.sdk.context.condenser.reporting import commit_compaction, count_context
from openhands.sdk.context.view import View
from openhands.sdk.event import Condensation, CondensationRequest, SystemPromptEvent
from openhands.sdk.llm import TextContent
from openhands.sdk.llm.exceptions import LLMContextWindowExceedError
from openhands.sdk.llm.utils.providers.ollama import is_ollama_runtime_route


if TYPE_CHECKING:
    from openhands.sdk.conversation import ConversationCallbackType, ConversationState
    from openhands.sdk.event import LLMConvertibleEvent
    from openhands.sdk.llm import LLM, LLMResponse


def context_model(llm: LLM) -> LLM:
    """The router itself has no /api/ps endpoint or allocated context."""
    from openhands.sdk.llm.router import RouterLLM

    while isinstance(llm, RouterLLM) and llm.active_llm is not None:
        llm = llm.active_llm
    return llm


def check_ollama_headroom(state: ConversationState, model: LLM) -> None:
    """Reserve generation space before Ollama truncates a tool call."""
    usage = state.stats.context_usage
    if not usage or not is_ollama_runtime_route(model):
        return
    limit = model.effective_max_input_tokens
    if not limit or len(state.view.events) < 6:
        return
    # The latest server count includes template and tool definitions. Approximate
    # only the additional tool results or user messages since that response.
    used = usage.per_turn_token
    reserve = min(4096, limit // 8)
    if used < limit - reserve:
        tail = []
        for event in reversed(state.view.events):
            if event.to_llm_message().role not in ("user", "tool"):
                break
            tail.append(event)
        if tail:
            used += count_context(tail[::-1], model) or 0
    if used >= limit - reserve:
        raise recovery_error("Reserving space for the next tool call.")


def truncated_before_output_budget(response: LLMResponse) -> tuple[int, int] | None:
    """A cutoff with no usable reply, before the requested output limit."""
    budget = response.requested_output_tokens
    if not isinstance(budget, int) or budget <= 0:
        return None
    if response.message.tool_calls or any(
        isinstance(part, TextContent) and part.text.strip()
        for part in response.message.content
    ):
        return None
    usage = response.length_limited_usage
    if usage is None or usage[1] >= budget:
        return None
    return usage


def fills_context_window(usage: tuple[int, int], limit: int | None) -> bool:
    # Some providers omit a few template or stop tokens from their usage.
    return limit is not None and abs(sum(usage) - limit) <= min(1024, limit // 100)


def recovery_error(detail: str) -> LLMContextWindowExceedError:
    return LLMContextWindowExceedError(
        f"The model ran out of context. {detail} "
        "Try Compact context, shorten the latest input, or switch to a model "
        "with a larger context window before resuming."
    )


def _serialized_message_size(events: list[LLMConvertibleEvent]) -> int:
    return sum(len(event.to_llm_message().model_dump_json()) for event in events)


def apply_recovery_compaction(
    state: ConversationState,
    result: View | Condensation,
    llm: LLM,
    on_event: ConversationCallbackType,
) -> View:
    """Commit a compaction only if the next request will be smaller."""
    if not isinstance(result, Condensation):
        raise recovery_error("The condenser could not compact the conversation.")

    events = state.view.events
    protected = {ev.id for ev in events if isinstance(ev, SystemPromptEvent)}
    result = result.preserving_latest_user_message(events)
    forgotten = result.forgotten_event_ids - protected
    result = result.model_copy(update={"forgotten_event_ids": forgotten})

    compacted = result.apply(events)
    old_tokens = count_context(events, llm)
    new_tokens = count_context(compacted, llm)
    if old_tokens and new_tokens:
        shrunk = old_tokens - new_tokens >= max(1, min(1024, old_tokens // 20))
    else:
        # A custom model may not have a tokenizer known to the SDK.
        old_size = _serialized_message_size(events)
        shrunk = _serialized_message_size(compacted) <= old_size * 0.95
    if not forgotten or not shrunk:
        raise recovery_error("Compaction did not free enough context to retry.")

    on_event(CondensationRequest())
    commit_compaction(state, result, llm, on_event, (old_tokens, new_tokens))
    return View(events=compacted)
