from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_returns_expected_shape():
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loading_status"] == "not_initialized"
    assert isinstance(body["available_inference_engines"], list)
    assert body["version"]


def test_root_links_health():
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["health"] == "/health"
