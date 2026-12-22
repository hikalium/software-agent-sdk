import asyncio
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from openhands.agent_server.api import create_app
from openhands.agent_server.config import Config
from openhands.sdk.llm import LLM, Message, TextContent
from openhands.sdk.llm.model_instructions import (
    DIRECTORY,
    read_instructions,
    with_instructions,
)
from openhands.sdk.llm.router import RandomRouter
from openhands.sdk.tool.builtins.edit_model_instructions import (
    EditModelInstructionsAction,
    EditModelInstructionsExecutor,
    EditModelInstructionsTool,
)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(tmp_path))
    monkeypatch.setenv(DIRECTORY, str(tmp_path / "instructions"))
    client = TestClient(
        create_app(Config(static_files_path=None, session_api_keys=[], secret_key=None))
    )
    llm = LLM(model="openai/example", base_url="http://one/v1")
    assert (
        client.post(
            "/api/profiles/demo",
            json={"llm": {"model": llm.model, "base_url": llm.base_url}},
        ).status_code
        == 201
    )
    return client, llm


def propose(llm, text="日本語で回答"):
    action = EditModelInstructionsAction(instructions=text, reason="test")
    conv = MagicMock()
    conv.agent.llm = llm
    obs = EditModelInstructionsExecutor()(action, conv)
    assert not obs.is_error
    return f"/api/profiles/instructions/reviews/{obs.review_id}"


path = "/api/profiles/demo/instructions"


def test_only_explicit_review_changes_prompt(setup, monkeypatch):
    client, llm = setup
    router = RandomRouter(model="router", llms_for_routing={"demo": llm})
    router.last_selected_route_name = "demo"
    url = propose(router)
    view = client.get(url).json()
    assert view["status"] == "pending" and view["diff_lines"] == [["+", "日本語で回答"]]
    assert (
        client.post(url, json={"decision": "approve", "text": "injected"}).status_code
        == 422
    )
    assert client.post(url, json={}).status_code == 422
    assert client.get(path).json()["text"] == ""
    assert client.post(url, json={"decision": "approve"}).json()["status"] == "approved"
    assert client.post(url, json={"decision": "reject"}).json()["status"] == "approved"
    assert client.get(path).json()["text"] == "日本語で回答"
    other = llm.model_copy(update={"base_url": "http://two/v1"})
    assert read_instructions(other).text == ""
    assert (
        read_instructions(llm.model_copy(update={"model": "openai/other"})).text == ""
    )
    messages = [Message(role="system", content=[TextContent(text="original")])]
    tools = EditModelInstructionsTool.create()

    def capture(self, messages, **kwargs):
        return messages

    async def acapture(self, messages, **kwargs):
        return messages

    monkeypatch.setattr(LLM, "completion", capture)
    monkeypatch.setattr(LLM, "aresponses", acapture)
    monkeypatch.setattr(LLM, "uses_responses_api", lambda self: False)
    result = router.generate(messages, tools)
    monkeypatch.setattr(LLM, "uses_responses_api", lambda self: True)
    assert asyncio.run(router.agenerate(messages, tools)) == result
    assert "日本語で回答" in str(result)
    assert "日本語で回答" not in str(messages)
    assert with_instructions(other, messages) == messages


def test_rejection_and_concurrent_updates(setup):
    client, llm = setup
    url = propose(llm)
    for decision in ["reject", "approve"]:
        assert (
            client.post(url, json={"decision": decision}).json()["status"] == "rejected"
        )
    assert not read_instructions(llm).text
    url = propose(llm)
    before = client.get(path).json()
    update = {"target": before["target"], "revision": "", "text": "first"}
    assert client.put(path, json=update).status_code == 200
    assert client.put(path, json=update).status_code == 409
    assert client.post(url, json={"decision": "approve"}).json()["status"] == "stale"
    assert read_instructions(llm).text == "first"
    first = propose(llm, "second")
    second = propose(llm, "third")
    assert (
        client.post(first, json={"decision": "approve"}).json()["status"] == "approved"
    )
    assert client.post(second, json={"decision": "approve"}).json()["status"] == "stale"
    assert read_instructions(llm).text == "first\nsecond"
