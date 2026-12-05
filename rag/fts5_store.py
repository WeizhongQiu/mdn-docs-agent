"""Persist preprocessed keyword-search text and its FTS5 index."""

import re
import sqlite3
from collections.abc import Iterable

import jieba


SEARCH_WORDS = re.compile(r"[^\W_]+")

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED, text, content='chunks', content_rowid='id', tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, chunk_id, text) VALUES (new.id, new.chunk_id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_update AFTER UPDATE OF text ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, text)
    VALUES ('delete', old.id, old.chunk_id, old.text);
    INSERT INTO chunks_fts(rowid, chunk_id, text) VALUES (new.id, new.chunk_id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, text)
    VALUES ('delete', old.id, old.chunk_id, old.text);
END;
"""


def initialize(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA)


def _prepare_text(text: str, tokenizer: str) -> str:
    return " ".join(jieba.cut(text)) if tokenizer == "jieba" else text


def upsert(
    connection: sqlite3.Connection, rows: Iterable[tuple[str, str]], tokenizer: str
) -> None:
    if tokenizer == "jieba":
        rows = ((chunk_id, _prepare_text(text, tokenizer))
                for chunk_id, text in rows)
    with connection:
        connection.executemany(
            """
            INSERT INTO chunks(chunk_id, text) VALUES (?, ?)
            ON CONFLICT(chunk_id) DO UPDATE SET text = excluded.text
            WHERE chunks.text <> excluded.text
            """,
            rows,
        )


def delete_missing(connection: sqlite3.Connection, current_ids: set[str]) -> None:
    stale = [
        (chunk_id,)
        for (chunk_id,) in connection.execute("SELECT chunk_id FROM chunks")
        if chunk_id not in current_ids
    ]
    with connection:
        connection.executemany("DELETE FROM chunks WHERE chunk_id = ?", stale)


def search(
    connection: sqlite3.Connection, query: str, tokenizer: str, top_k: int
) -> list[tuple[str, float]]:
    words = dict.fromkeys(SEARCH_WORDS.findall(_prepare_text(query, tokenizer)))
    if not words:
        return []
    match = " OR ".join(f'"{word}"' for word in words)
    return connection.execute(
        """
        SELECT chunk_id, -rank AS score
        FROM chunks_fts
        WHERE chunks_fts MATCH ?
        ORDER BY rank
        LIMIT ?
        """,
        (match, top_k),
    ).fetchall()
