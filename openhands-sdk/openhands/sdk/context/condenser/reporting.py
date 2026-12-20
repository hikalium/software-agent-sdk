"""Publish compaction progress without adding any messages to the model prompt."""

from asyncio import CancelledError
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from openhands.sdk.context.condenser.utils import get_total_token_count
from openhands.sdk.event.conversation_state import ConversationStateUpdateEvent
from openhands.sdk.logger import get_logger


if TYPE_CHECKING:
    from openhands.sdk.conversation import ConversationCallbackType, ConversationState
    from openhands.sdk.event import Condensation, LLMConvertibleEvent
    from openhands.sdk.llm import LLM


logger = get_logger(__name__)
CONTEXT_COMPACTION_KEY = "context_compaction"


@contextmanager
def report_compaction_progress(on_event: "ConversationCallbackType") -> Iterator[None]:
    on_event(
        ConversationStateUpdateEvent(
            key=CONTEXT_COMPACTION_KEY, value={"status": "started"}
        )
    )
    try:
        yield
    except (Exception, CancelledError):
        on_event(
            ConversationStateUpdateEvent(
                key=CONTEXT_COMPACTION_KEY, value={"status": "failed"}
            )
        )
        raise


def count_context(events: "list[LLMConvertibleEvent]", llm: "LLM") -> int | None:
    try:
        # Zero means the tokenizer could not provide a useful reading.
        return get_total_token_count(events, llm) or None
    except Exception:
        logger.debug("Could not estimate context usage", exc_info=True)
        return None


def commit_compaction(
    state: "ConversationState",
    result: "Condensation | None",
    llm: "LLM",
    on_event: "ConversationCallbackType",
    counts: tuple[int | None, int | None] | None = None,
) -> None:
    """Persist the compaction, then report what the agent will actually see."""
    events = state.view.events
    if counts is None:
        before = count_context(events, llm)
        after = (
            count_context(result.apply(events), llm) if result is not None else before
        )
        counts = before, after
    before, after = counts
    if result is not None:
        on_event(result)
    if after is not None:
        state.set_context_usage(after, llm.effective_max_input_tokens or 0)
    on_event(
        ConversationStateUpdateEvent(
            key=CONTEXT_COMPACTION_KEY,
            value={
                "status": "completed",
                "before_tokens": before,
                "after_tokens": after,
            },
        )
    )
