"""Short-term memory: the last N user+assistant turns of one chat session."""

from collections import deque

from ask_habilelabs import config


class ConversationMemory:
    def __init__(self, max_turns: int = config.MEMORY_TURNS):
        # One turn = one user message + one assistant reply, so we keep 2 * max_turns
        # messages. deque(maxlen=...) drops the oldest automatically.
        self._messages: deque[dict] = deque(maxlen=2 * max_turns)

    def add_turn(self, question: str, answer: str) -> None:
        self._messages.append({"role": "user", "content": question})
        self._messages.append({"role": "assistant", "content": answer})

    def messages(self) -> list[dict]:
        return list(self._messages)

    def last_question(self) -> str:
        user_messages = [m["content"] for m in self._messages if m["role"] == "user"]
        return user_messages[-1] if user_messages else ""

    def clear(self) -> None:
        self._messages.clear()
