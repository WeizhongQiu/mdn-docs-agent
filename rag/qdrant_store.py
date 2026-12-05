"""Persist original text and API embeddings in a local Qdrant collection."""

from collections.abc import Iterable, Sequence
from typing import Any

from qdrant_client import QdrantClient, models


COLLECTION_NAME = "chunks"


def initialize(client: QdrantClient, size: int, model: str) -> None:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=size, distance=models.Distance.COSINE),
            metadata={"embedding_model": model},
        )
        return

    if collection_size(client, model) != size:
        raise ValueError("Qdrant vector size does not match the embedding size")


def collection_size(client: QdrantClient, model: str) -> int:
    config = client.get_collection(COLLECTION_NAME).config
    vectors = config.params.vectors
    if not isinstance(vectors, models.VectorParams) or vectors.distance != models.Distance.COSINE:
        raise ValueError("Expected a Qdrant collection with a single cosine vector")
    stored_model = (config.metadata or {}).get("embedding_model")
    if stored_model is not None and stored_model != model:
        raise ValueError(f"Qdrant collection was built with {stored_model!r}, not {model!r}")
    return vectors.size


def upsert(
    client: QdrantClient, rows: Iterable[tuple[str, list[float], dict[str, Any]]]
) -> None:
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(id=chunk_id, vector=vector, payload=payload)
            for chunk_id, vector, payload in rows
        ],
    )


def delete_missing(client: QdrantClient, current_ids: set[str]) -> None:
    if client.count(COLLECTION_NAME).count == len(current_ids):
        return
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1024,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        stale = [point.id for point in points if point.id not in current_ids]
        if stale:
            client.delete(COLLECTION_NAME,
                          points_selector=models.PointIdsList(points=stale))
        if offset is None:
            return


def search(client: QdrantClient, vector: list[float], top_k: int) -> list[models.ScoredPoint]:
    return client.query_points(
        collection_name=COLLECTION_NAME, query=vector, limit=top_k, with_payload=True
    ).points


def retrieve_payloads(
    client: QdrantClient, chunk_ids: Sequence[str]
) -> dict[str, dict[str, Any] | None]:
    return {
        str(point.id): point.payload
        for point in client.retrieve(COLLECTION_NAME, ids=chunk_ids, with_payload=True)
    }
