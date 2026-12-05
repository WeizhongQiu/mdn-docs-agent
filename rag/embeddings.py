"""Batched requests to an OpenAI-compatible embeddings API."""

import json
import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv


@dataclass(frozen=True)
class EmbeddingClient:
    endpoint: str
    model: str
    api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_environment(cls) -> "EmbeddingClient":
        load_dotenv(Path(__file__).resolve(
        ).parents[1] / ".env", override=False)
        base_url = os.environ.get("EMBEDDING_BASE_URL", "").strip()
        model = os.environ.get("EMBEDDING_MODEL", "").strip()
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError(
                "Set EMBEDDING_BASE_URL to an HTTP or HTTPS embeddings API URL")
        if not model:
            raise ValueError(
                "Set EMBEDDING_MODEL to the model supported by the API")

        path = url.path.rstrip("/")
        if not path.endswith("/embeddings"):
            path = f"{path or '/v1'}/embeddings"
        endpoint = url._replace(path=path).geturl()
        api_key = os.environ.get("EMBEDDING_API_KEY", "").strip() or None
        return cls(endpoint, model, api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.endpoint,
            data=json.dumps(
                {"model": self.model, "input": texts}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=120) as response:
                body = json.load(response)
        except HTTPError as error:
            raise ValueError(
                f"Embedding API returned HTTP {error.code}") from error
        except URLError as error:
            raise ValueError(
                f"Could not reach the embedding API: {error.reason}") from error
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(
                "Embedding API response was not valid JSON") from error

        try:
            entries = sorted(body["data"], key=lambda entry: entry["index"])
            indices = [entry["index"] for entry in entries]
            vectors = [entry["embedding"] for entry in entries]
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Embedding API response must contain indexed vectors in data") from error
        if indices != list(range(len(texts))):
            raise ValueError(
                "Embedding API response did not include one vector per input")
        if not vectors or not isinstance(vectors[0], list) or not vectors[0]:
            raise ValueError("Embedding API returned an empty vector")
        size = len(vectors[0])
        for vector in vectors:
            if not isinstance(vector, list) or len(vector) != size or not all(
                type(value) in (int, float) and isfinite(value) for value in vector
            ):
                raise ValueError(
                    "Embedding API returned inconsistent or invalid vectors")
        return vectors
