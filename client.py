import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from pydantic import ValidationError

from app.schemas.responses import AnalysisResponse


class ClientError(RuntimeError):
    pass


def analyze_image(
    image_path: Path,
    instruction: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 30,
) -> AnalysisResponse:
    base_url = (base_url or os.environ.get("AI_API_BASE_URL", "http://127.0.0.1:8000")).rstrip("/")
    api_key = api_key if api_key is not None else os.environ.get("AI_API_KEY")
    if not image_path.is_file():
        raise ClientError(f"Image file does not exist: {image_path}")
    headers = {"X-API-Key": api_key} if api_key else {}
    try:
        with image_path.open("rb") as image_file:
            response = httpx.post(
                f"{base_url}/v1/analyze",
                data={"instruction": instruction},
                files={"image": (image_path.name, image_file, "application/octet-stream")},
                headers=headers,
                timeout=timeout,
            )
    except httpx.TimeoutException as exc:
        raise ClientError(f"Request timed out after {timeout} seconds") from exc
    except httpx.HTTPError as exc:
        raise ClientError(f"Could not connect to inference API: {exc}") from exc
    if response.is_error:
        try:
            detail = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            detail = response.text
        raise ClientError(f"API returned HTTP {response.status_code}: {detail}")
    try:
        return AnalysisResponse.model_validate(response.json())
    except (ValueError, ValidationError) as exc:
        raise ClientError("API returned an invalid analysis response") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Send a test image to the Visual Automation API")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--api-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    try:
        result = analyze_image(
            args.image,
            args.instruction,
            base_url=args.api_url,
            api_key=args.api_key,
            timeout=args.timeout,
        )
    except ClientError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
