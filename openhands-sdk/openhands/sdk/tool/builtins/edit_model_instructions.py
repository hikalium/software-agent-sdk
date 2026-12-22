"""Stage edits for review in Canvas. This tool cannot apply a proposal."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Literal, Self

from pydantic import Field
from rich.text import Text

from openhands.sdk.llm.model_instructions import LIMIT, propose
from openhands.sdk.tool.tool import Action, Observation, ToolDefinition, ToolExecutor


if TYPE_CHECKING:
    from openhands.sdk.conversation.impl.local_conversation import LocalConversation
    from openhands.sdk.conversation.state import ConversationState


class EditModelInstructionsAction(Action):
    instructions: str = Field(
        max_length=LIMIT, description="Proposed instruction text."
    )
    reason: str = Field(min_length=1, max_length=500, description="Why this helps.")
    mode: Literal["append", "replace"] = Field(
        default="append", description="Replace uses the full new text. Empty clears it."
    )
    profile_name: str | None = Field(
        default=None,
        description="Exact saved profile name. Omit for the current model.",
    )

    @property
    def visualize(self) -> Text:
        return Text(self.reason)


class EditModelInstructionsObservation(Observation):
    review_id: str | None = None

    @property
    def visualize(self) -> Text:
        return Text(self.text)


class EditModelInstructionsExecutor(ToolExecutor):
    def __call__(
        self,
        action: EditModelInstructionsAction,
        conversation: "LocalConversation | None" = None,
    ) -> EditModelInstructionsObservation:
        from openhands.sdk.llm.router import RouterLLM

        if conversation is None:
            return EditModelInstructionsObservation.from_text(
                "A conversation is required.", is_error=True
            )
        try:
            llm = conversation.agent.llm
            if action.profile_name:
                llm = conversation.instruction_profile(action.profile_name)
            while isinstance(llm, RouterLLM):
                selected = llm.active_llm
                if selected is None:
                    raise ValueError("Select a model first.")
                llm = selected
            if action.mode == "append" and not action.instructions.strip():
                raise ValueError("Provide a nonempty instruction to append.")
            review = propose(
                llm, action.instructions, action.reason, action.mode == "append"
            )
        except (FileNotFoundError, ValueError) as exc:
            return EditModelInstructionsObservation.from_text(str(exc), is_error=True)
        return EditModelInstructionsObservation.from_text(
            "Proposed only. The user can approve or reject the diff in chat. "
            "No instructions have changed. Do not retry or claim approval.",
            review_id=str(review.id),
        )


class EditModelInstructionsTool(
    ToolDefinition[EditModelInstructionsAction, EditModelInstructionsObservation]
):
    catalog_description: ClassVar[str] = "Propose changes to model instructions."

    @classmethod
    def create(
        cls,
        conv_state: "ConversationState | None" = None,  # noqa: ARG003
        **params,  # noqa: ARG003
    ) -> Sequence[Self]:
        return [
            cls(
                description=(
                    "Propose persistent instructions for a model "
                    "and endpoint across chats. Never include secrets. Only the "
                    "user can apply the diff. Do not wait or retry."
                ),
                action_type=EditModelInstructionsAction,
                observation_type=EditModelInstructionsObservation,
                executor=EditModelInstructionsExecutor(),
            )
        ]
