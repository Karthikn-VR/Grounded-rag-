"""Chat models.

:class:`ChatMessage` is the unit exchanged with the LLM and persisted to the
chat history. The wire format for the OpenAI-compatible endpoint is a plain
``{"role", "content"}`` mapping, which :meth:`ChatMessage.to_wire` produces.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel


class ChatRole(StrEnum):
    """The role of a chat message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """A single message in a conversation.

    ``content`` may be empty: an assistant turn that produces no text is still a
    legitimate history entry and must persist without raising.
    """

    role: ChatRole
    content: str

    def to_wire(self) -> dict[str, str]:
        """Serialize to the OpenAI-compatible ``{"role", "content"}`` shape."""
        return {"role": self.role.value, "content": self.content}
