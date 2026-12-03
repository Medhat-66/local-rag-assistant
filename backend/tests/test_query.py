from contextlib import asynccontextmanager
import logging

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
    application.state.ollama_client = object()
    application.state.ollama_status = "ready"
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
    assert response.json()["generation"] == "ready"


def test_prepare_ollama_client_checks_configured_model(monkeypatch):
    from types import SimpleNamespace

    import app.services.generation as generation
    from app.core.config import Settings

    fake_client = SimpleNamespace(
        list=lambda: SimpleNamespace(
            models=[SimpleNamespace(model="llama3.2:3b")]
        )
    )
    monkeypatch.setattr(generation.ollama, "Client", lambda **_: fake_client)

    client, status = generation.prepare_ollama_client(
        Settings(ollama_model="llama3.2:3b"),
        logging.getLogger("test"),
    )

    assert client is fake_client
    assert status == "ready"


def test_prepare_ollama_client_reports_missing_model(monkeypatch):
    from types import SimpleNamespace

    import app.services.generation as generation
    from app.core.config import Settings

    fake_client = SimpleNamespace(list=lambda: SimpleNamespace(models=[]))
    monkeypatch.setattr(generation.ollama, "Client", lambda **_: fake_client)

    client, status = generation.prepare_ollama_client(
        Settings(ollama_model="llama3.2:3b"),
        logging.getLogger("test"),
    )

    assert client is fake_client
    assert status == "model_missing"


def test_prepare_ollama_client_keeps_api_available_when_offline(monkeypatch):
    import app.services.generation as generation
    from app.core.config import Settings

    class OfflineClient:
        def list(self):
            raise ConnectionError("Ollama is offline")

    fake_client = OfflineClient()
    monkeypatch.setattr(generation.ollama, "Client", lambda **_: fake_client)

    client, status = generation.prepare_ollama_client(
        Settings(ollama_model="llama3.2:3b"),
        logging.getLogger("test"),
    )

    assert client is fake_client
    assert status == "unavailable"
