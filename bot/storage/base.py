from abc import ABC, abstractmethod

from bot.storage.models import ChatMessage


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
