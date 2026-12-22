from __future__ import annotations

from contextlib import nullcontext

import pytest
from litellm import ModelResponse, ResponsesAPIResponse
from litellm.types.llms.openai import (
    ResponseIncompleteEvent,
    ResponsesAPIStreamEvents,
)

from openhands.sdk import LLM, Agent, Conversation, Message, TextContent
from openhands.sdk.agent.context_recovery import (
    fills_context_window,
    truncated_before_output_budget,
)
from openhands.sdk.context.condenser import LLMSummarizingCondenser
from openhands.sdk.conversation.exceptions import ConversationRunError
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event import Condensation, MessageEvent
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.llm import LLMResponse
from openhands.sdk.llm.exceptions import (
    LLMContentPolicyViolationError,
    LLMContextWindowExceedError,
)
from openhands.sdk.llm.utils.metrics import MetricsSnapshot
from openhands.sdk.settings.model import OpenHandsAgentSettings


def _response(
    *, text="", finish="length", prompt=32747, output=21, window=32768, budget=16384
) -> LLMResponse:
    return LLMResponse(
        message=Message(role="assistant", content=[TextContent(text=text)]),
        raw_response=ModelResponse(
            choices=[{"finish_reason": finish, "message": {"content": text}}],
            usage={"prompt_tokens": prompt, "completion_tokens": output},
        ),
        metrics=MetricsSnapshot(),
        context_window=window,
        requested_output_tokens=budget,
    )


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("outcome", ["empty-length", "explicit", "still-full", "off"])
@pytest.mark.asyncio
async def test_auto_compaction_retries_same_turn(
    monkeypatch, tmp_path, use_async, outcome
):
    calls: list[list[Message]] = []
    summaries = []

    def generate(self, messages, **kwargs):
        if self.usage_id == "condenser":
            summaries.append(messages)
            return _response(text="Earlier work was completed.", finish="stop")

        calls.append(messages)
        if outcome == "explicit" and len(calls) == 1:
            raise LLMContextWindowExceedError("context length exceeded")
        if len(calls) == 1 or outcome == "still-full":
            return _response()
        return _response(text="Final answer after compaction.", finish="stop")

    async def agenerate(self, messages, **kwargs):
        return generate(self, messages, **kwargs)

    monkeypatch.setattr(LLM, "generate", generate)
    monkeypatch.setattr(LLM, "agenerate", agenerate)
    llm = LLM(model="gpt-4o-mini", max_input_tokens=32768)
    convo = Conversation(
        workspace=str(tmp_path),
        agent=Agent(
            llm=llm,
            condenser=LLMSummarizingCondenser(
                llm=llm.model_copy(update={"usage_id": "condenser"})
            ),
            auto_compact_on_context_exhaustion=outcome != "off",
        ),
    )
    convo._ensure_agent_ready()
    for i in range(8):
        convo._on_event(
            MessageEvent(
                source="user" if i % 2 == 0 else "agent",
                llm_message=Message(
                    role="user" if i % 2 == 0 else "assistant",
                    content=[TextContent(text=f"Old exchange {i}. " * 250)],
                ),
            )
        )
    latest_instruction = "Evaluate the result without making changes."
    convo.send_message(latest_instruction)

    # Limit the disabled case to one sampling step: there should be no compact
    # or retry inside it, even when the response meets the exhaustion criteria.
    if outcome == "off":
        if use_async:
            await convo.agent.astep(convo, convo._on_event)
        else:
            convo.agent.step(convo, convo._on_event)
        assert len(calls) == 1
        assert not summaries
        return

    expected_error = (
        pytest.raises(ConversationRunError, match="still does not fit")
        if outcome == "still-full"
        else nullcontext()
    )
    with expected_error:
        if use_async:
            await convo.arun()
        else:
            convo.run()

    assert len(calls) == 2
    assert len(summaries) == 1
    assert latest_instruction in str(calls[1])
    assert "Old exchange 3" not in str(calls[1])
    assert any(isinstance(e, Condensation) for e in convo.state.events)
    assert any("Old exchange 3" in str(e) for e in convo.state.events)
    if outcome == "still-full":
        assert convo.state.execution_status == ConversationExecutionStatus.ERROR
        assert any(
            isinstance(e, ConversationErrorEvent) and "still does not fit" in e.detail
            for e in convo.state.events
        )
    else:
        assert convo.state.execution_status == ConversationExecutionStatus.FINISHED
        assert any(
            "Final answer after compaction." in str(e) for e in convo.state.events
        )


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ({}, True),
        ({"prompt": 32673, "output": 93}, True),
        ({"budget": 21}, False),
        ({"prompt": 9000}, False),
        ({"window": None}, False),
        ({"text": "Usable answer"}, False),
        ({"finish": "stop"}, False),
    ],
)
def test_detect_only_confirmed_context_exhaustion(parameters, expected):
    result = _response(**parameters)
    usage = truncated_before_output_budget(result)
    assert (
        usage is not None and fills_context_window(usage, result.context_window)
    ) == (expected)


def test_responses_stream_incomplete_usage_reaches_agent(monkeypatch):
    incomplete = ResponsesAPIResponse.model_validate(
        {
            "id": "resp_test",
            "created_at": 0,
            "output": [],
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {
                "input_tokens": 32747,
                "output_tokens": 21,
                "total_tokens": 32768,
            },
        }
    )

    def stream(**kwargs):
        assert kwargs["max_output_tokens"] == 16384
        return iter(
            [
                ResponseIncompleteEvent(
                    type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
                    response=incomplete,
                )
            ]
        )

    monkeypatch.setattr("openhands.sdk.llm.llm.litellm_responses", stream)
    llm = LLM(model="gpt-4o-mini", max_input_tokens=32768, max_output_tokens=16384)
    result = llm.responses(
        messages=[Message(role="system", content=[TextContent(text="Answer.")])],
        stream=True,
        on_token=lambda *_: None,
    )
    assert truncated_before_output_budget(result) == (32747, 21)
    assert fills_context_window((32747, 21), result.context_window)


@pytest.mark.parametrize("config", [{}, {"auto_compact_on_context_exhaustion": False}])
def test_profile_option_defaults_on_and_round_trips(config):
    settings = OpenHandsAgentSettings.model_validate({"condenser": config})
    round_tripped = OpenHandsAgentSettings.model_validate(settings.model_dump())
    agent = round_tripped.create_agent()
    assert agent.auto_compact_on_context_exhaustion is config.get(
        "auto_compact_on_context_exhaustion", True
    )
    assert isinstance(agent.condenser, LLMSummarizingCondenser)


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_model_error_feedback_does_not_replace_latest_user_input(
    monkeypatch, tmp_path, use_async
):
    def fail(*args, **kwargs):
        raise LLMContentPolicyViolationError("Provider rejected the request")

    async def afail(*args, **kwargs):
        fail(*args, **kwargs)

    monkeypatch.setattr(LLM, "generate", fail)
    monkeypatch.setattr(LLM, "agenerate", afail)
    convo = Conversation(
        agent=Agent(llm=LLM(model="gpt-4o-mini")), workspace=str(tmp_path)
    )
    convo.send_message("Review PR #123 without editing it.")
    original_id = convo.state.last_user_message_id
    assert original_id is not None

    if use_async:
        await convo.agent.astep(convo, convo._on_event)
    else:
        convo.agent.step(convo, convo._on_event)

    assert convo.state.last_user_message_id == original_id
    feedback = convo.state.view.events[-1]
    assert isinstance(feedback, MessageEvent)
    assert feedback.source == "environment"
    assert feedback.llm_message.role == "user"


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_routed_ollama_reserves_tool_space_after_reload(
    tmp_path, monkeypatch, use_async
):
    import asyncio

    from openhands.sdk.llm.router import RandomRouter
    from openhands.sdk.llm.utils.providers import ollama
    from openhands.sdk.llm.utils.runtime_metadata import ModelRuntimeMetadata

    calls = []
    probes = []

    async def running_model(llm):
        probes.append(llm.model)
        return ModelRuntimeMetadata(
            source="ollama_running_model", max_input_tokens=32768, confidence="exact"
        )

    monkeypatch.setattr(ollama, "aresolve_ollama", running_model)

    def sample(self, messages, **kwargs):
        calls.append((self.model, self.usage_id, messages))
        return _response(
            text="Summary." if self.usage_id == "condenser" else "Done.",
            finish="stop",
            prompt=18000,
        )

    async def async_sample(self, messages, **kwargs):
        return sample(self, messages, **kwargs)

    monkeypatch.setattr(LLM, "generate", sample)
    monkeypatch.setattr(LLM, "agenerate", async_sample)
    model = LLM(model="openai/test:q4", base_url="http://ollama.invalid:11434/v1")
    router = RandomRouter(
        model="router", llms_for_routing={"test": model}
    ).with_manual_route("test")
    agent = Agent(
        llm=router,
        condenser=LLMSummarizingCondenser(
            llm=router.model_copy(update={"usage_id": "condenser"})
        ),
    )
    restored = Agent.model_validate_json(agent.model_dump_json())
    convo = Conversation(workspace=str(tmp_path), agent=restored)
    convo._ensure_agent_ready()
    for i in range(10):
        convo._on_event(
            MessageEvent(
                source="user" if i % 2 == 0 else "agent",
                llm_message=Message(
                    role="user" if i % 2 == 0 else "assistant",
                    content=[TextContent(text=f"Old exchange {i}. " * 250)],
                ),
            )
        )
    convo.send_message("Keep this instruction.")
    convo.state.set_context_usage(32702, 0)
    if use_async:
        await convo.arun()
    else:
        await asyncio.to_thread(convo.run)
    assert probes == [model.model]
    assert [call[0] for call in calls] == [model.model, model.model]
    assert calls[0][1] == "condenser"
    assert "Keep this instruction." in str(calls[1][2])
    assert "Old exchange 3" not in str(calls[1][2])
    assert sum(isinstance(e, Condensation) for e in convo.state.events) == 1
