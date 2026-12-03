from fastapi import Request
from fastapi.testclient import TestClient

import pytest
from fastapi import HTTPException

from app.core.config import Settings
from app.core.security import validate_api_key
from app.main import app


def _request(host: str) -> Request:
    return Request({"type": "http", "method": "GET", "path": "/", "headers": [], "client": (host, 1234)})


def test_localhost_without_configured_secret_is_allowed():
    validate_api_key(None, Settings(api_keys=""), _request("127.0.0.1"))


def test_nonlocal_request_requires_configured_key():
    with pytest.raises(HTTPException) as exc:
        validate_api_key(None, Settings(api_keys=""), _request("192.0.2.10"))
    assert exc.value.status_code == 503


def test_configured_secret_is_checked():
    settings = Settings(api_keys="top-secret")
    with pytest.raises(HTTPException) as exc:
        validate_api_key("wrong", settings, _request("127.0.0.1"))
    assert exc.value.status_code == 401
    validate_api_key("top-secret", settings, _request("127.0.0.1"))


def test_invalid_runtime_configuration_is_rejected():
    with pytest.raises(ValueError):
        Settings(app_port=70000)


def test_validation_error_has_consistent_shape(api_client):
    response = api_client.post("/v1/analyze", data={"instruction": ""})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_invalid_api_key_is_rejected(api_client):
    response = api_client.get("/v1/models", headers={"X-API-Key": "wrong"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "authentication_failed"
