"""Search the existing dense and sparse MDN indexes."""

from typing import Any, TypedDict

from qdrant_client import QdrantClient

from . import fts5_store, qdrant_store
from .embeddings import EmbeddingClient
from .session import SearchSession, get_session


class SearchHit(TypedDict):
    chunk_id: str
    score: float
    payload: dict[str, Any] | None


def _search_query(query: str, top_k: int) -> str:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    return query.strip()


def _fill_payloads(client: QdrantClient, hits: list[SearchHit]) -> None:
    missing = [hit for hit in hits if hit["payload"] is None]
    if missing:
        payloads = qdrant_store.retrieve_payloads(client, [hit["chunk_id"] for hit in missing])
        for hit in missing:
            hit["payload"] = payloads.get(hit["chunk_id"])


def _dense_hits(
    query: str,
    client: QdrantClient,
    top_k: int,
    embedder: EmbeddingClient | None,
) -> list[SearchHit]:
    embedder = embedder if embedder is not None else EmbeddingClient.from_environment()
    size = qdrant_store.collection_size(client, embedder.model)
    vector = embedder.embed([query])[0]
    if len(vector) != size:
        raise ValueError(f"Query vector has {len(vector)} dimensions, expected {size}")
    return [
        SearchHit(chunk_id=str(point.id), score=point.score, payload=point.payload)
        for point in qdrant_store.search(client, vector, top_k)
    ]


def _sparse_hits(
    query: str,
    session: SearchSession,
    top_k: int,
    tokenizer: str | None,
) -> list[SearchHit]:
    if tokenizer is None:
        dataset = session.sqlite_path.name.lower().removesuffix(".fts5.sqlite3")
        is_chinese = dataset == "zh-cn" or dataset.startswith("zh-cn-")
        tokenizer = "jieba" if is_chinese else "unicode61"
    if tokenizer not in {"jieba", "unicode61"}:
        raise ValueError("tokenizer must be jieba or unicode61")

    with session.sqlite_connection() as connection:
        return [
            SearchHit(chunk_id=chunk_id, score=score, payload=None)
            for chunk_id, score in fts5_store.search(connection, query, tokenizer, top_k)
        ]


def dense_search(
    query: str,
    *,
    top_k: int = 10,
    embedder: EmbeddingClient | None = None,
) -> list[SearchHit]:
    """Rank chunks by cosine similarity to the query embedding."""
    query = _search_query(query, top_k)
    if not query:
        return []
    return _dense_hits(query, get_session().qdrant, top_k, embedder)


def sparse_search(
    query: str,
    *,
    top_k: int = 10,
    tokenizer: str | None = None,
) -> list[SearchHit]:
    """Rank chunks by BM25 and fetch their payloads."""
    query = _search_query(query, top_k)
    if not query:
        return []
    session = get_session()
    hits = _sparse_hits(query, session, top_k, tokenizer)
    _fill_payloads(session.qdrant, hits)
    return hits


def hybrid_search(
    query: str,
    *,
    top_k: int = 10,
    candidate_k: int | None = None,
    rrf_k: int = 60,
    tokenizer: str | None = None,
    embedder: EmbeddingClient | None = None,
) -> list[SearchHit]:
    """Fuse both ranked lists by chunk ID using Reciprocal Rank Fusion."""
    query = _search_query(query, top_k)
    if not query:
        return []
    if candidate_k is None:
        candidate_k = 3 * top_k
    if candidate_k < 1 or rrf_k < 0:
        raise ValueError("candidate_k must be positive and rrf_k must be non-negative")

    session = get_session()
    client = session.qdrant
    sparse = _sparse_hits(query, session, candidate_k, tokenizer)
    dense = _dense_hits(query, client, candidate_k, embedder)
    scores: dict[str, float] = {}
    for hits in (dense, sparse):
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (rrf_k + rank)

    ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:top_k]
    payloads = {hit["chunk_id"]: hit["payload"] for hit in dense}
    results = [
        SearchHit(chunk_id=chunk_id, score=scores[chunk_id], payload=payloads.get(chunk_id))
        for chunk_id in ranked_ids
    ]
    _fill_payloads(client, results)
    return results
