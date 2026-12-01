import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from legal_copilot.api import main  # noqa: E402
from legal_copilot.pipeline import CopilotPipeline  # noqa: E402
from tests.conftest import FakeLLM  # noqa: E402


@pytest.fixture
def client(retriever, router, settings):
    main.state["pipeline"] = CopilotPipeline(
        retriever, router, FakeLLM("Death or life [BNS s.4]."), settings
    )
    with TestClient(main.app) as c:
        yield c
    main.state.clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] > 0


def test_ask(client):
    body = client.post("/ask", json={"question": "punishment for murder"}).json()
    assert body["status"] == "answered"
    assert body["citations"][0]["key"] == "BNS s.4"
    assert body["retrieved"] == []


def test_get_section(client):
    assert client.get("/sections/bns/4").json()["title"] == "Punishment for murder"
    assert client.get("/sections/BNS/999").status_code == 404


def test_feature_endpoints(client):
    assert client.post("/convert", json={"text": "u/s 302 IPC"}).json()["stats"]["mapped"] == 1
    assert client.get("/compare/IPC/302").status_code == 404  # IPC text not in this index
    assert client.get("/offences/999").status_code == 404


def test_validation(client):
    assert client.post("/ask", json={"question": "x"}).status_code == 422
