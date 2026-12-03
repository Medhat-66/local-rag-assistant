from contextlib import asynccontextmanager

from fastapi.testclient import TestClient

from app.main import app


class FakeCollection:
    def count(self):
        return 3


@asynccontextmanager
async def mocked_lifespan(application):
    from app.core.config import get_settings

    application.state.settings = get_settings()
    application.state.logger = __import__("logging").getLogger("test")
    application.state.collection = FakeCollection()
    yield


def test_query_happy_path(monkeypatch):
    import app.api.routes.query as route

    monkeypatch.setattr(route, "retrieve", lambda *_: [{"citation": "notes.md (page n/a, chunk 0)", "text": "Training data"}])
    monkeypatch.setattr(route, "generate_answer", lambda *_: "Train on the training split. [notes.md (page n/a, chunk 0)]")
    app.router.lifespan_context = mocked_lifespan
    with TestClient(app) as client:
        response = client.post("/query", json={"question": "What is the training split?"})
    assert response.status_code == 200
    assert response.json()["answer"].startswith("Train on")
    assert response.json()["sources"] == ["notes.md (page n/a, chunk 0)"]


def test_query_rejects_blank_and_wrong_type():
    app.router.lifespan_context = mocked_lifespan
    with TestClient(app) as client:
        assert client.post("/query", json={"question": "  "}).status_code == 422
        assert client.post("/query", json={"question": 42}).status_code == 422


def test_health_reports_vector_store():
    app.router.lifespan_context = mocked_lifespan
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["vector_store"] == "ready"
