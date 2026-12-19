"""Embedding similarity between lines and catalog items, from a local embedding model.

Finds synonyms that share no letters with the catalog, such as ``trash bags`` for
``garbage bags``. Any OpenAI-compatible ``/embeddings`` endpoint works, for example::

    llama-server -m an-embedding-model.gguf --embeddings --port 8081
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from docmatch.models import CatalogItem

DEFAULT_BASE_URL = "http://127.0.0.1:8081/v1"


class EmbeddingError(RuntimeError):
    """The embedding server could not be reached or gave an unusable reply."""


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class OpenAIEmbedder:
    """Embeddings over HTTP, in batches; one row per text."""

    def __init__(
        self,
        model: str = "local",
        base_url: str = DEFAULT_BASE_URL,
        *,
        api_key_env: str = "DOCMATCH_API_KEY",
        batch: int = 64,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.batch = batch
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            rows += self._request(list(texts[start : start + self.batch]))
        return np.array(rows, dtype=np.float32)

    def _request(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": texts}).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read())["data"]
            # The order of the reply isn't guaranteed; "index" says which text each row is.
            rows = [row["embedding"] for row in sorted(data, key=lambda row: row["index"])]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(f"no embeddings from {self.base_url}: {exc}") from None
        if len(rows) != len(texts):
            raise EmbeddingError(f"asked for {len(texts)} embeddings, got {len(rows)}")
        return rows


def _unit_length(rows: np.ndarray) -> np.ndarray:
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


class EmbeddingIndex:
    """Catalog names as vectors. ``query_prefix`` is for models that expect one."""

    def __init__(
        self, catalog: Sequence[CatalogItem], embedder: Embedder, *, query_prefix: str = ""
    ) -> None:
        self.embedder = embedder
        self.query_prefix = query_prefix
        self._items = _unit_length(embedder.embed([item.name for item in catalog]))

    def similarities(self, descriptions: Sequence[str]) -> np.ndarray:
        """Cosine similarity, one row per description and one column per catalog item."""
        queries = [self.query_prefix + text for text in descriptions]
        return _unit_length(self.embedder.embed(queries)) @ self._items.T
