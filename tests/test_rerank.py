from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import numpy as np
import pytest

from docmatch.embed import EmbeddingError, EmbeddingIndex, OpenAIEmbedder
from docmatch.extract import Reply
from docmatch.models import CatalogItem, LineItem
from docmatch.normalise import Normaliser
from docmatch.rerank import build_prompt, rerank, schema
from docmatch.retrieve import Candidate, CatalogIndex


def item(sku: str, name: str) -> CatalogItem:
    return CatalogItem(sku, name, "", "", "", {}, "each", 1, 1.0)


CATALOG = [item("A-1", "Garbage Bags Black"), item("A-2", "Ball Valve Brass")]
CANDIDATES = [Candidate(i, 1.0) for i in CATALOG]
LINE = LineItem("TRASH BGS BLK", 2, "EA", code="V-100")


class FakeModel:
    name = "fake"

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0

    def complete(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Reply:
        self.calls += 1
        return Reply(self.content, 100, 10, 0.5)


def answer(choice: Any, several: Any = False) -> FakeModel:
    return FakeModel(json.dumps({"choice": choice, "several_fit": several}))


def test_prompt_numbers_the_candidates_from_one() -> None:
    prompt = build_prompt(LINE, CANDIDATES)
    assert "TRASH BGS BLK" in prompt and "V-100" in prompt
    assert "1. Garbage Bags Black [A-1]" in prompt
    assert schema(2)["properties"]["choice"]["enum"] == [0, 1, 2]


def test_model_picks_or_rejects() -> None:
    picked = rerank(LINE, CANDIDATES, answer(2, True))
    assert picked.item is CATALOG[1] and picked.several_fit
    assert (picked.seconds, picked.input_tokens, picked.output_tokens) == (0.5, 100, 10)
    rejected = rerank(LINE, CANDIDATES, answer(0))
    assert rejected.item is None and rejected.error is None


@pytest.mark.parametrize(
    "model",
    [answer(3), answer(-1), answer("1"), answer(True), answer(1, "no"), FakeModel("1"),
     FakeModel("sure!"), FakeModel("{}")],
)  # fmt: skip
def test_unusable_replies_are_errors_not_guesses(model: FakeModel) -> None:
    choice = rerank(LINE, CANDIDATES, model)
    assert choice.item is None and choice.error


def test_no_candidates_needs_no_model() -> None:
    model = answer(1)
    assert rerank(LINE, [], model).item is None
    assert model.calls == 0


class SynonymEmbedder:
    """Puts anything about bags on one axis and everything else on the other."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        bags = [any(w in t.lower() for w in ("bag", "trash")) for t in texts]
        return np.array([[3.0, 0.0] if b else [0.0, 2.0] for b in bags], dtype=np.float32)


def test_embeddings_add_synonyms_to_the_search() -> None:
    index = CatalogIndex(CATALOG[::-1])
    embeddings = EmbeddingIndex(CATALOG[::-1], SynonymEmbedder())
    line = Normaliser(CATALOG).line(LineItem("trash", 1, "EA"))
    similarity = embeddings.similarities([line.description])
    assert similarity.tolist() == [[0.0, 1.0]]
    found = index.search(line, similarity=similarity[0])
    assert found[0].item.sku == "A-1"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        rows = [{"index": i, "embedding": [len(t), 1.0]} for i, t in enumerate(body["input"])]
        if body["model"] == "short":
            rows.pop()
        payload = json.dumps({"data": rows[::-1]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def test_embedder_batches_and_restores_the_order(server: str) -> None:
    rows = OpenAIEmbedder("m", server, batch=2).embed(["a", "bb", "ccc"])
    assert rows[:, 0].tolist() == [1, 2, 3]


def test_embedder_reports_problems(server: str) -> None:
    with pytest.raises(EmbeddingError, match="asked for 1 embeddings, got 0"):
        OpenAIEmbedder("short", server).embed(["a"])
    with pytest.raises(EmbeddingError, match="no embeddings from"):
        OpenAIEmbedder("m", "http://127.0.0.1:9/v1").embed(["a"])
