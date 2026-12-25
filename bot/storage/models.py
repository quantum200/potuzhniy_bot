from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ChatMessage:
    chat_id: int
    thread_id: int
    message_id: int
    user_id: int | None
    author_name: str
    text: str
    reply_to_author: str | None
    reply_to_message_id: int | None
    created_at: datetime


@dataclass(frozen=True)
class ChatStyle:
    chat_id: int
    instructions: str
    previous_instructions: str | None
    updated_by: str | None
    updated_at: datetime
