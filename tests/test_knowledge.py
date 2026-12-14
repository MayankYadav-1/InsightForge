import asyncio
import json
import os

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import assistant, config, embeddings, knowledge, storage
from app.main import app

SALES_CSV = (
    "date,region,product,revenue,units\n"
    "2026-01-03,north,tea,120,4\n2026-01-09,south,coffee,340,9\n"
    "2026-02-02,north,tea,80,3\n2026-02-11,south,coffee,360,10\n"
)
SUPPLIER_NOTE = (
    "Our tea supplier in the north missed two deliveries in February, so shelves were empty for about ten days.\n\n"
    "Coffee was not affected because it comes from a different distributor."
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    with TestClient(app) as c:
        yield c


def upload(client, csv=SALES_CSV, name="sales.csv"):
    response = client.post("/api/datasets", files={"file": (name, csv, "text/csv")})
    assert response.status_code == 200, response.text
    return response.json()["dataset"]["id"]


def test_split_text_keeps_paragraphs_together_and_splits_long_ones():
    assert knowledge.split_text("short one.\n\nshort two.") == ["short one.\n\nshort two."]
    long_paragraph = " ".join(f"Sentence number {i} talks about stock levels." for i in range(60))
    chunks = knowledge.split_text(long_paragraph, limit=300)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert "".join(chunks).replace(" ", "") == long_paragraph.replace(" ", "")


def test_split_text_cuts_a_single_oversized_sentence():
    chunks = knowledge.split_text("x" * 2000, limit=900)
    assert [len(c) for c in chunks] == [900, 900, 200]


def test_local_embeddings_are_unit_vectors_and_rank_shared_words_higher():
    vectors = embeddings.embed(["tea supplier delay", "tea supplier missed deliveries", "coffee price list"])
    assert vectors.shape == (3, config.EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]


def test_upload_indexes_profile_so_column_questions_find_columns(client):
    dataset_id = upload(client)
    results = client.get("/api/search", params={"q": "which column has units sold", "dataset_id": dataset_id}).json()["results"]
    assert results[0]["source_type"] == "column"
    assert results[0]["source_id"] == "units"


def test_note_lifecycle_and_search_across_datasets(client):
    sales_id = upload(client)
    other_id = upload(client, "city,visitors\npune,10\nagra,12\n", "visitors.csv")

    created = client.post(f"/api/datasets/{sales_id}/notes", json={"title": "February supplier problem", "text": SUPPLIER_NOTE})
    assert created.status_code == 201, created.text
    note_id = created.json()["id"]

    notes = client.get(f"/api/datasets/{sales_id}/notes").json()["notes"]
    assert [n["id"] for n in notes] == [note_id]
    assert "different distributor" in notes[0]["text"]
    assert client.get(f"/api/datasets/{other_id}/notes").json()["notes"] == []

    everywhere = client.get("/api/search", params={"q": "why did the tea supplier miss deliveries"}).json()["results"]
    assert everywhere[0]["source_type"] == "note"
    assert everywhere[0]["dataset_id"] == sales_id
    assert everywhere[0]["dataset_name"] == "sales.csv"

    assert client.delete(f"/api/datasets/{sales_id}/notes/{note_id}").status_code == 204
    assert client.delete(f"/api/datasets/{sales_id}/notes/{note_id}").status_code == 404
    assert client.get(f"/api/datasets/{sales_id}/notes").json()["notes"] == []


def test_note_validation_and_unknown_dataset(client):
    dataset_id = upload(client)
    assert client.post(f"/api/datasets/{dataset_id}/notes", json={"title": "", "text": "x"}).status_code == 422
    assert client.post(f"/api/datasets/{'a' * 32}/notes", json={"title": "t", "text": "x"}).status_code == 404


def test_ask_cites_the_matching_note_without_an_llm(client, monkeypatch):
    monkeypatch.setattr(assistant, "LLM_API_KEY", "")
    dataset_id = upload(client)
    client.post(f"/api/datasets/{dataset_id}/notes", json={"title": "February supplier problem", "text": SUPPLIER_NOTE})

    out = client.post(f"/api/datasets/{dataset_id}/ask", json={"question": "Why was tea low in February? Was it the supplier?"}).json()
    assert out["sources"], out
    note = next(s for s in out["sources"] if s["source_type"] == "note")
    assert note["title"] == "February supplier problem"
    assert f'[{note["ref"]}]' in out["answer"]


def test_reindex_rebuilds_profiles_for_datasets_without_chunks(client):
    dataset_id = upload(client)
    (storage.dataset_dir(dataset_id) / "knowledge.json").unlink()
    assert client.get("/api/search", params={"q": "revenue column", "dataset_id": dataset_id}).json()["results"] == []

    result = client.post("/api/knowledge/reindex").json()
    assert result["embedding_model"] == "local-hash"
    assert result["chunks"] == 6  # overview + 5 columns
    assert client.get("/api/search", params={"q": "revenue column", "dataset_id": dataset_id}).json()["results"]


def test_upload_still_succeeds_when_the_embedding_server_is_down(client, monkeypatch):
    def unreachable(*_args, **_kwargs):
        raise httpx.ConnectError("connection refused")
    monkeypatch.setattr(knowledge.embeddings, "embed", unreachable)
    response = client.post("/api/datasets", files={"file": ("sales.csv", SALES_CSV, "text/csv")})
    assert response.status_code == 200
    assert response.json()["search_indexed"] is False


def test_remote_embeddings_use_nomic_prefixes_and_check_dimensions(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["input"] = body["input"]
        size = 768 if body["model"] == "nomic-embed-text" else 384
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0] * size} for i in range(len(body["input"]))]})

    real_client = httpx.Client
    monkeypatch.setattr(embeddings.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(config, "EMBEDDING_BASE_URL", "http://ollama.test/v1")

    monkeypatch.setattr(config, "EMBEDDING_MODEL", "nomic-embed-text")
    vectors = embeddings.embed(["tea sales"], kind="query")
    assert seen["input"] == ["search_query: tea sales"]
    assert vectors.shape == (1, 768)
    assert np.isclose(np.linalg.norm(vectors[0]), 1.0)

    monkeypatch.setattr(config, "EMBEDDING_MODEL", "all-minilm")
    with pytest.raises(ValueError, match="384 dimensions"):
        embeddings.embed(["tea sales"])


def test_llm_prompt_includes_retrieved_context(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "Tea fell because of the supplier delay [S1]."}}]}

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

        async def post(self, _url, headers=None, json=None):
            captured["messages"] = json["messages"]
            return FakeResponse()

    async def fake_retrieve(_question, _dataset_id):
        return [{"ref": "S1", "title": "February supplier problem", "source_type": "note", "excerpt": SUPPLIER_NOTE, "score": 0.6}]

    monkeypatch.setattr(assistant, "LLM_API_KEY", "test")
    monkeypatch.setattr(assistant.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(assistant, "_retrieve", fake_retrieve)
    out = asyncio.run(assistant.answer("Why did tea drop?", pd.DataFrame({"region": ["north"], "product": ["tea"]}), "a" * 32))

    assert "[S1] (note) February supplier problem" in captured["messages"][1]["content"]
    assert out["sources"][0]["ref"] == "S1"
    assert "looks related" not in out["answer"]  # the model already used it


@pytest.mark.skipif(not os.getenv("INSIGHTFORGE_TEST_DATABASE_URL"), reason="set INSIGHTFORGE_TEST_DATABASE_URL to a PostgreSQL database with pgvector")
def test_pgvector_store_end_to_end(tmp_path, monkeypatch):
    url = os.environ["INSIGHTFORGE_TEST_DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr(storage, "DATABASE_URL", url)
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(assistant, "LLM_API_KEY", "")
    with TestClient(app) as c:
        dataset_id = upload(c)
        note_id = c.post(f"/api/datasets/{dataset_id}/notes", json={"title": "February supplier problem", "text": SUPPLIER_NOTE}).json()["id"]

        hits = c.get("/api/search", params={"q": "tea supplier missed deliveries"}).json()["results"]
        assert hits[0]["source_id"] == note_id
        assert hits[0]["dataset_name"] == "sales.csv"
        column_hits = c.get("/api/search", params={"q": "units column", "dataset_id": dataset_id}).json()["results"]
        assert column_hits[0]["source_id"] == "units"

        assert c.post("/api/knowledge/reindex").json()["chunks"] == 7
        assert c.delete(f"/api/datasets/{dataset_id}").status_code == 204
        with storage._connection() as conn:
            left = conn.execute("SELECT count(*) FROM insightforge_chunks WHERE dataset_id = %s", (dataset_id,)).fetchone()[0]
        assert left == 0  # removed by ON DELETE CASCADE
    storage.close()


def test_column_names_are_described_in_plain_words():
    docs = knowledge.profile_documents("sales.csv", pd.DataFrame({"discount_rate": [0.1], "storeVisits": [3]}))
    content = {d["source_id"]: d["content"] for d in docs if d["source_type"] == "column"}
    assert "(discount rate)" in content["discount_rate"]
    assert "(store visits)" in content["storeVisits"]
