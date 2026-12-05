"""Manage connections to the existing SQLite FTS5 and Qdrant indexes."""

import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from qdrant_client import QdrantClient

from config import QDRANT_PATH, SQLITE_PATH


@dataclass(frozen=True)
class SearchSession:
    sqlite_path: Path
    qdrant: QdrantClient

    @contextmanager
    def sqlite_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Open a read-only connection in the thread running the query."""
        uri = f"{self.sqlite_path.as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            yield connection


_active_session: SearchSession | None = None
_session_lock = Lock()


def get_session() -> SearchSession:
    session = _active_session
    if session is None:
        raise RuntimeError("Open a RAG session with open_session() before searching")
    return session


@contextmanager
def open_session() -> Generator[SearchSession, None, None]:
    """Open the process-wide search session for the configured corpus."""
    global _active_session

    with _session_lock:
        if _active_session is not None:
            raise RuntimeError("A RAG search session is already open")
        if not SQLITE_PATH.is_file() or not QDRANT_PATH.is_dir():
            raise FileNotFoundError(f"Expected indexes at {SQLITE_PATH} and {QDRANT_PATH}")
        session = SearchSession(SQLITE_PATH, QdrantClient(path=str(QDRANT_PATH)))
        _active_session = session

    try:
        yield session
    finally:
        with _session_lock:
            _active_session = None
            session.qdrant.close()
