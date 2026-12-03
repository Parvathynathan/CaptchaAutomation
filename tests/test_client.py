from pathlib import Path

import httpx
import pytest

import client as api_client
from client import ClientError


def test_client_reports_connection_failure(monkeypatch, tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"png")

    def fail(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(api_client.httpx, "post", fail)
    with pytest.raises(ClientError, match="Could not connect"):
        api_client.analyze_image(image, "blue square", base_url="http://127.0.0.1:1")


def test_client_rejects_missing_image():
    with pytest.raises(ClientError, match="does not exist"):
        api_client.analyze_image(Path("missing-image.png"), "blue square")
