"""Open LangGraph's SQLite persistence and read completed conversation turns."""

from _thread import LockType
from collections.abc import Generator
from contextlib import contextmanager
from itertools import batched
from pathlib import Path
from threading import Lock
from typing import Literal, TypedDict, cast
from weakref import WeakValueDictionary

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import GetOp, Item
from langgraph.store.sqlite import SqliteStore

from config import AGENT_DB_PATH


class Source(TypedDict):
    chunk_id: str
    title: str
    source_path: str
    heading_path: list[str]


class AgentReply(TypedDict):
    decision: Literal["answer", "clarify", "abstain"]
    text: str
    sources: list[Source]


class ConversationTurn(TypedDict):
    id: int
    question: str
    reply: AgentReply
    created_at: str


def thread_config(conversation_id: str) -> RunnableConfig:
    if not conversation_id.strip():
        raise ValueError("conversation_id must not be empty")
    return RunnableConfig(configurable={"thread_id": conversation_id})


def turn_namespace(conversation_id: str) -> tuple[str, ...]:
    # Encode opaque IDs so they can also be used as store namespace labels.
    return ("conversations", conversation_id.encode("utf-8").hex())


def read_history(
    checkpointer: SqliteSaver,
    store: SqliteStore,
    conversation_id: str,
    *,
    limit: int | None = None,
) -> list[ConversationTurn]:
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    checkpoint = checkpointer.get(thread_config(conversation_id))
    last_turn = checkpoint["channel_values"].get("turn_number", 0) if checkpoint else 0
    start = 1 if limit is None else max(1, last_turn - limit + 1)
    namespace = turn_namespace(conversation_id)

    # Read only turns whose graph checkpoint was committed.
    turns: list[ConversationTurn] = []
    for numbers in batched(range(start, last_turn + 1), 500):
        items = store.batch(GetOp(namespace, str(number)) for number in numbers)
        turns.extend(cast(ConversationTurn, item.value) for item in items if isinstance(item, Item))
    return turns


_storage_lock = Lock()
_turn_locks: WeakValueDictionary[tuple[Path, str], LockType] = WeakValueDictionary()


class ConversationStore:
    def __init__(self, path: str | Path = AGENT_DB_PATH) -> None:
        self._path = Path(path).resolve()

    @contextmanager
    def connect(self) -> Generator[tuple[SqliteSaver, SqliteStore], None, None]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        path = str(self._path)
        with (
            SqliteSaver.from_conn_string(path) as checkpointer,
            SqliteStore.from_conn_string(path) as store,
        ):
            with _storage_lock:
                checkpointer.setup()
                store.setup()
            yield checkpointer, store

    def turn_lock(self, conversation_id: str) -> LockType:
        # A concurrent run on the same thread must start from the preceding checkpoint.
        with _storage_lock:
            return _turn_locks.setdefault((self._path, conversation_id), Lock())

    def get_history(
        self, conversation_id: str, *, limit: int | None = None
    ) -> list[ConversationTurn]:
        """Read archived turns without creating an agent or model."""
        with self.connect() as (checkpointer, store):
            return read_history(checkpointer, store, conversation_id, limit=limit)
