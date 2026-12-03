import ipaddress
import hmac

from fastapi import HTTPException, Request, status

from app.core.config import Settings


def validate_api_key(api_key: str | None, settings: Settings, request: Request) -> None:
    """Allow local development without a key; require keys for non-loopback clients."""
    configured_keys = settings.configured_api_keys
    client_host = request.client.host if request.client else ""
    try:
        is_loopback = ipaddress.ip_address(client_host).is_loopback
    except ValueError:
        is_loopback = False
    if not configured_keys and is_loopback:
        return
    if not configured_keys:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Remote access requires API_KEYS to be configured",
        )
    if api_key is None or not any(
        hmac.compare_digest(api_key, expected) for expected in configured_keys
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
        )

