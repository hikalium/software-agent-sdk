"""Per-endpoint model instructions and durable, single-use edit proposals."""

import hashlib
import json
import os
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from filelock import FileLock
from pydantic import BaseModel, Field

from openhands.sdk.llm.message import Message, TextContent


if TYPE_CHECKING:
    from openhands.sdk.llm.llm import LLM


DIRECTORY = "OH_MODEL_INSTRUCTIONS_DIR"
LIMIT = 8000


class InstructionConflict(Exception):
    """The target or text has changed since review began."""


class Instructions(BaseModel):
    target: str = Field(pattern=r"^[a-f0-9]{64}$")
    model: str
    host: str
    revision: str = ""
    text: str = Field(default="", max_length=LIMIT)


class Review(BaseModel):
    id: UUID
    before: Instructions
    after: str = Field(max_length=LIMIT)
    reason: str
    status: Literal["pending", "approved", "rejected", "stale"] = "pending"

    def diff(self) -> list[tuple[str, str]]:
        # Preserve blank lines and final newlines, without interpreting markup.
        old = self.before.text.splitlines(keepends=True)
        new = self.after.splitlines(keepends=True)
        rows = []
        for tag, a, b, c, d in SequenceMatcher(None, old, new).get_opcodes():
            if tag == "equal":
                rows.extend((" ", line) for line in old[a:b])
            else:
                rows.extend(("-", line) for line in old[a:b])
                rows.extend(("+", line) for line in new[c:d])
        return rows


def _write(path: Path, record: BaseModel) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(record.model_dump_json())
    Path(tmp.name).replace(path)


def _root() -> Path:
    root = Path(os.environ[DIRECTORY])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def read_instructions(llm: "LLM") -> Instructions:
    url = (llm.base_url or "").rstrip("/")
    key = hashlib.sha256(json.dumps([url, llm.model]).encode()).hexdigest()
    try:
        return _load(key)
    except FileNotFoundError:
        endpoint = urlsplit(url)
        return Instructions(
            target=key, model=llm.model, host=endpoint.netloc.rsplit("@", 1)[-1]
        )


def _load(target: str) -> Instructions:
    return Instructions.model_validate_json((_root() / f"{target}.json").read_bytes())


def _save(current: Instructions, text: str, revision: str) -> Instructions:
    updated = Instructions(
        **current.model_dump(exclude={"text", "revision"}), text=text, revision=revision
    )
    _write(_root() / f"{current.target}.json", updated)
    return updated


def save_manual(llm: "LLM", target: str, revision: str, text: str) -> Instructions:
    with FileLock(_root() / ".instructions.lock"):
        current = read_instructions(llm)
        if current.target != target or current.revision != revision:
            raise InstructionConflict
        return _save(current, text, uuid4().hex)


def _review_path(review_id: UUID) -> Path:
    return _root() / "reviews" / f"{review_id.hex}.json"


def propose(llm: "LLM", text: str, reason: str, append: bool) -> Review:
    before = read_instructions(llm)
    after = before.text + "\n" + text if append and before.text else text
    if after == before.text or len(after) > LIMIT:
        raise ValueError(f"No change or result exceeds {LIMIT} characters.")
    review = Review(id=uuid4(), before=before, after=after, reason=reason)
    _write(_review_path(review.id), review)
    return review


def review_edit(
    review_id: UUID, decision: Literal["approve", "reject"] | None = None
) -> Review:
    """A decision selects a stored snapshot. It cannot supply replacement text."""
    with FileLock(_root() / ".instructions.lock"):
        path = _review_path(review_id)
        review = Review.model_validate_json(path.read_bytes())
        if review.status != "pending":
            return review
        try:
            current = _load(review.before.target)
        except FileNotFoundError:
            current = review.before.model_copy(update={"text": "", "revision": ""})
        if current.revision == review.id.hex:
            # Recover if the process stopped between the two atomic replaces.
            review.status = "approved"
        elif current != review.before:
            review.status = "stale"
        elif decision == "approve":
            _save(current, review.after, review.id.hex)
            review.status = "approved"
        elif decision == "reject":
            review.status = "rejected"
        if review.status != "pending":
            _write(path, review)
        return review


def with_instructions(llm: "LLM", messages: list[Message]) -> list[Message]:
    """Apply after routing, only to the request, never to shared chat history."""
    text = read_instructions(llm).text
    if not text:
        return messages
    addition = TextContent(text="\n\nUser preferences for this model:\n" + text)
    if messages and messages[0].role == "system":
        system = messages[0]
        return [
            system.model_copy(update={"content": [*system.content, addition]}),
            *messages[1:],
        ]
    return [Message(role="system", content=[addition]), *messages]
