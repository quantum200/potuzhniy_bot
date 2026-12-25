from abc import ABC, abstractmethod

from bot.storage.models import ChatMessage, ChatStyle


class MessageStore(ABC):
    @abstractmethod
    async def init(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def save_message(self, message: ChatMessage) -> None:
        raise NotImplementedError

    @abstractmethod
    async def save_messages_batch(self, messages: list[ChatMessage]) -> int:
        raise NotImplementedError

    @abstractmethod
    async def update_message_text(self, chat_id: int, message_id: int, new_text: str) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get_recent_messages(
        self,
        chat_id: int,
        limit: int,
        thread_id: int | None = None,
    ) -> list[ChatMessage]:
        raise NotImplementedError

    @abstractmethod
    async def get_message_by_id(
        self,
        chat_id: int,
        message_id: int,
    ) -> ChatMessage | None:
        raise NotImplementedError

    @abstractmethod
    async def count_messages(
        self,
        chat_id: int,
        thread_id: int | None = None,
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    async def clear_chat(
        self,
        chat_id: int,
        thread_id: int | None = None,
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    async def get_chat_style(self, chat_id: int) -> ChatStyle | None:
        raise NotImplementedError

    @abstractmethod
    async def save_chat_style(
        self,
        chat_id: int,
        instructions: str,
        updated_by: str | None = None,
    ) -> ChatStyle:
        raise NotImplementedError

    @abstractmethod
    async def undo_chat_style(
        self,
        chat_id: int,
        updated_by: str | None = None,
    ) -> ChatStyle | None:
        raise NotImplementedError

    @abstractmethod
    async def reset_chat_style(self, chat_id: int) -> bool:
        raise NotImplementedError
