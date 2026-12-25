"""Regression tests: base_state.json is the single source of truth for the agent.

These pin the behavior behind the meta.json / base_state.json de-duplication:

* ``ConversationState.create`` resumes the agent from ``base_state.json`` when the
  caller supplies ``agent=None`` — a durable model switch survives a reload.
* Passing an explicit agent on resume keeps the legacy verify-and-override
  behavior (back-compat for callers that reconfigure on resume).
"""

import json
import uuid

import pytest
from pydantic import SecretStr

from openhands.sdk import LLM, Agent
from openhands.sdk.conversation.persistence_const import BASE_STATE
from openhands.sdk.conversation.state import ConversationState
from openhands.sdk.io import LocalFileStore
from openhands.sdk.llm import RouterLLM
from openhands.sdk.mcp.config import MCPServer
from openhands.sdk.utils.cipher import Cipher
from openhands.sdk.workspace import LocalWorkspace


def _agent(model: str, usage_id: str = "default") -> Agent:
    return Agent(llm=LLM(model=model, usage_id=usage_id), tools=[])


def test_resume_with_agent_none_keeps_persisted_agent(tmp_path):
    """A model change written to base_state.json survives a reload with agent=None."""
    file_store = LocalFileStore(str(tmp_path))
    workspace = LocalWorkspace(working_dir=str(tmp_path))

    cid = uuid.uuid4()
    state = ConversationState.create(
        id=cid,
        agent=_agent("model-a"),
        workspace=workspace,
        file_store=file_store,
    )
    # Simulate a durable switch: rewrite the agent on base_state.json.
    state.agent = _agent("model-b")
    assert state.agent.llm.model == "model-b"

    # Reload without supplying an agent -> base_state.json is authoritative.
    reloaded = ConversationState.create(
        id=cid,
        agent=None,
        workspace=workspace,
        file_store=LocalFileStore(str(tmp_path)),
    )
    assert reloaded.agent.llm.model == "model-b"


def test_resume_with_explicit_agent_overrides(tmp_path):
    """Passing an agent on resume keeps the legacy verify-and-override behavior."""
    file_store = LocalFileStore(str(tmp_path))
    workspace = LocalWorkspace(working_dir=str(tmp_path))
    cid = uuid.uuid4()

    ConversationState.create(
        id=cid,
        agent=_agent("model-a"),
        workspace=workspace,
        file_store=file_store,
    )

    reloaded = ConversationState.create(
        id=cid,
        agent=_agent("model-c"),
        workspace=workspace,
        file_store=LocalFileStore(str(tmp_path)),
    )
    assert reloaded.agent.llm.model == "model-c"


def test_new_conversation_requires_agent(tmp_path):
    """Creating a brand-new state (no base_state.json) still requires an agent."""
    with pytest.raises(ValueError, match="agent is required"):
        ConversationState.create(
            id=uuid.uuid4(),
            agent=None,
            workspace=LocalWorkspace(working_dir=str(tmp_path)),
            file_store=LocalFileStore(str(tmp_path)),
        )


def test_resume_drops_stored_mcp_server_without_command_or_url(tmp_path):
    """A state stored while the settings API accepted ``{}`` still resumes."""
    file_store = LocalFileStore(str(tmp_path))
    workspace = LocalWorkspace(working_dir=str(tmp_path))
    cid = uuid.uuid4()
    agent = Agent(
        llm=LLM(model="model-a", usage_id="default"),
        tools=[],
        mcp_config={"good": MCPServer(command="uvx", args=["fetch"])},
    )
    ConversationState.create(
        id=cid, agent=agent, workspace=workspace, file_store=file_store
    )
    base_state = tmp_path / BASE_STATE
    payload = json.loads(base_state.read_text())
    payload["agent"]["mcp_config"]["qa-empty"] = {"enabled": True}
    base_state.write_text(json.dumps(payload))

    reloaded = ConversationState.create(
        id=cid,
        agent=None,
        workspace=workspace,
        file_store=LocalFileStore(str(tmp_path)),
    )
    assert list(reloaded.agent.mcp_config) == ["good"]


@pytest.mark.parametrize("nested", [False, True])
def test_resume_decrypts_router_api_keys(tmp_path, nested):
    workspace = LocalWorkspace(working_dir=str(tmp_path))
    cipher = Cipher(secret_key="test-conversation-secret")
    routes = {
        name: LLM(model="model-a", usage_id=name, api_key=SecretStr(f"test-{name}"))
        for name in ("primary", "secondary")
    }
    router = RouterLLM(llms_for_routing=routes).with_manual_route("secondary")
    if nested:
        router = RouterLLM(
            llms_for_routing={"default": routes["primary"], "group": router}
        ).with_manual_route("group")
    state = ConversationState.create(
        id=uuid.uuid4(),
        agent=Agent(llm=router, tools=[]),
        workspace=workspace,
        persistence_dir=str(tmp_path),
        cipher=cipher,
    )
    saved = json.loads((tmp_path / BASE_STATE).read_text())["agent"]["llm"]
    if nested:
        saved = saved["llms_for_routing"]["group"]
    for name, route in routes.items():
        assert (
            cipher.decrypt(saved["llms_for_routing"][name]["api_key"]) == route.api_key
        )

    resumed = ConversationState.create(
        id=state.id,
        agent=None,
        workspace=workspace,
        persistence_dir=str(tmp_path),
        cipher=cipher,
    )
    restored = resumed.agent.llm
    assert isinstance(restored, RouterLLM)
    if nested:
        assert restored.selection.manual_route_name == "group"
        restored = restored.active_llm
        assert isinstance(restored, RouterLLM)
    assert restored.selection.manual_route_name == "secondary"
    for name, route in routes.items():
        assert restored.llms_for_routing[name].api_key == route.api_key
