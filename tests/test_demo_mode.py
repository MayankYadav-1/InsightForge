import pytest
from fastapi.testclient import TestClient

from app import main, storage


@pytest.fixture
def demo_client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "DEMO_MODE", True)
    with TestClient(main.app) as client:
        yield client


def test_demo_starts_with_one_sample_dataset_and_a_note(demo_client):
    datasets = demo_client.get("/api/datasets").json()["datasets"]
    assert [d["name"] for d in datasets] == ["sample_revenue.csv"]
    assert demo_client.get("/api/health").json()["demo"] is True
    notes = demo_client.get(f"/api/datasets/{datasets[0]['id']}/notes").json()["notes"]
    assert len(notes) == 1


def test_demo_does_not_seed_twice(demo_client):
    main.seed_demo_data()
    assert len(demo_client.get("/api/datasets").json()["datasets"]) == 1


def test_demo_refuses_every_change_but_still_analyses(demo_client):
    dataset_id = demo_client.get("/api/datasets").json()["datasets"][0]["id"]
    csv = {"file": ("mine.csv", "a,b\n1,2\n", "text/csv")}
    assert demo_client.post("/api/datasets", files=csv).status_code == 403
    assert demo_client.post(f"/api/datasets/{dataset_id}/clean", json={"drop_duplicates": True, "impute": "none"}).status_code == 403
    assert demo_client.post(f"/api/datasets/{dataset_id}/notes", json={"title": "x", "text": "y"}).status_code == 403
    assert demo_client.delete(f"/api/datasets/{dataset_id}").status_code == 403
    assert demo_client.post("/api/knowledge/reindex").status_code == 403
    assert len(demo_client.get("/api/datasets").json()["datasets"]) == 1
    assert demo_client.get(f"/api/datasets/{dataset_id}/profile").status_code == 200
    assert demo_client.get(f"/api/datasets/{dataset_id}/analysis").status_code == 200


def test_demo_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    with TestClient(main.app) as client:
        assert client.get("/api/health").json()["demo"] is False
        assert client.get("/api/datasets").json()["datasets"] == []
