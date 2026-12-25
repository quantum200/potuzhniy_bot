from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import math
import time


class ChatBusyError(Exception):
    pass


class ChatCooldownError(Exception):
    def __init__(self, remaining_seconds: int) -> None:
        super().__init__(f'Cooldown active: {remaining_seconds}s remaining')
        self.remaining_seconds = remaining_seconds


class ChatExecutionGuard:
    def __init__(self, cooldown_seconds: int = 10) -> None:
        self._cooldown_seconds = cooldown_seconds
        self._active_chats: set[int] = set()
        self._last_finished: dict[int, float] = {}

    @asynccontextmanager
    async def acquire(self, chat_id: int) -> AsyncIterator[None]:
        if chat_id in self._active_chats:
            raise ChatBusyError('Request already in progress for this chat')

        now = time.monotonic()
        last = self._last_finished.get(chat_id)
        if last is not None and self._cooldown_seconds > 0:
            elapsed = now - last
            if elapsed < self._cooldown_seconds:
                remaining = max(1, math.ceil(self._cooldown_seconds - elapsed))
                raise ChatCooldownError(remaining)

        self._active_chats.add(chat_id)
        try:
            yield
        finally:
            self._active_chats.discard(chat_id)
            self._last_finished[chat_id] = time.monotonic()
