"""Build local SQLite FTS5 and Qdrant indexes from a chunk JSONL file."""

import argparse
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from itertools import batched, chain
from pathlib import Path
from typing import NotRequired, TypedDict, cast
from uuid import UUID

from qdrant_client import QdrantClient

from config import CORPUS_NAME, INDEXES_DIR, JSONL_PATH, QDRANT_PATH, SQLITE_PATH

from . import fts5_store, qdrant_store
from .embeddings import EmbeddingClient


class Chunk(TypedDict):
    chunk_id: str
    text: str
    title: NotRequired[str]
    heading_path: NotRequired[list[str]]


def read_chunks(path: Path) -> Iterator[Chunk]:
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("expected an object")
                chunk_id = data.get("chunk_id")
                if not isinstance(chunk_id, str):
                    raise ValueError("chunk_id must be a UUID string")
                data["chunk_id"] = str(UUID(chunk_id))
                text = data.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("text must be a non-empty string")
                if not isinstance(data.get("title", ""), str):
                    raise ValueError("title must be a string")
                headings = data.get("heading_path", [])
                if not isinstance(headings, list) or not all(
                    isinstance(item, str) for item in headings
                ):
                    raise ValueError(
                        "heading_path must be an array of strings")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            yield cast(Chunk, data)


def embedding_text(chunk: Chunk) -> str:
    headings = [chunk.get("title", ""), *chunk.get("heading_path", [])]
    context = " > ".join(heading for heading in headings if heading)
    return f"{context}\n\n{chunk['text']}" if context else chunk["text"]


def ingest(
    source: Path,
    sqlite_path: Path,
    qdrant_path: Path,
    tokenizer: str,
    batch_size: int,
    embedder: EmbeddingClient,
) -> int:
    current_ids: set[str] = set()
    with closing(read_chunks(source)) as chunks:
        batches = batched(chunks, batch_size)
        first = next(batches, None)
        if first is None:
            raise ValueError(f"No chunks found in {source}")

        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            closing(QdrantClient(path=str(qdrant_path))) as qdrant,
            closing(sqlite3.connect(sqlite_path)) as sqlite,
        ):
            for batch_number, batch in enumerate(chain((first,), batches)):
                for chunk in batch:
                    chunk_id = chunk["chunk_id"]
                    if chunk_id in current_ids:
                        raise ValueError(
                            f"Duplicate chunk_id in {source}: {chunk_id}")
                    current_ids.add(chunk_id)

                vectors = embedder.embed(
                    [embedding_text(chunk) for chunk in batch])
                if batch_number == 0:
                    qdrant_store.initialize(
                        qdrant, len(vectors[0]), embedder.model)
                    fts5_store.initialize(sqlite)

                point_rows = (
                    (
                        chunk["chunk_id"],
                        vector,
                        {key: value for key, value in chunk.items() if key !=
                         "chunk_id"},
                    )
                    for chunk, vector in zip(batch, vectors, strict=True)
                )
                qdrant_store.upsert(qdrant, point_rows)
                fts_rows = ((chunk["chunk_id"], chunk["text"])
                            for chunk in batch)
                fts5_store.upsert(sqlite, fts_rows, tokenizer)

            fts5_store.delete_missing(sqlite, current_ids)
            qdrant_store.delete_missing(qdrant, current_ids)
    return len(current_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        help="Chunk JSONL file (default: JSONL for CORPUS in config.py)")
    parser.add_argument("--output-dir", type=Path,
                        help="Directory for both indexes (default: data/indexes)")
    parser.add_argument("--tokenizer", choices=("jieba",
                        "unicode61"), help="Override the keyword tokenizer")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Chunks per embedding request")
    args = parser.parse_args()

    source = JSONL_PATH
    name = CORPUS_NAME
    sqlite_path, qdrant_path = SQLITE_PATH, QDRANT_PATH
    if args.input is not None:
        source = args.input
        name = source.stem if source.suffix.lower() == ".jsonl" else source.name
        name = name.removesuffix(".chunks")
        if not name:
            parser.error("Input file name must include a dataset name")
        sqlite_path = INDEXES_DIR / f"{name}.fts5.sqlite3"
        qdrant_path = INDEXES_DIR / f"{name}.qdrant"
    if args.output_dir is not None:
        sqlite_path = args.output_dir / sqlite_path.name
        qdrant_path = args.output_dir / qdrant_path.name
    if not source.is_file():
        parser.error(f"Input file does not exist: {source}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    is_chinese = name.lower() == "zh-cn" or name.lower().startswith("zh-cn-")
    tokenizer = args.tokenizer or ("jieba" if is_chinese else "unicode61")

    try:
        embedder = EmbeddingClient.from_environment()
        count = ingest(source, sqlite_path, qdrant_path,
                       tokenizer, args.batch_size, embedder)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Indexed {count} chunks")
    print(f"SQLite FTS5: {sqlite_path}")
    print(f"Qdrant: {qdrant_path}")


if __name__ == "__main__":
    main()
