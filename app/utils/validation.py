from fastapi import HTTPException, UploadFile, status

from app.core.config import Settings
from app.utils.image_utils import DecodedImage, InvalidImageError, decode_image


async def read_valid_image(upload: UploadFile, settings: Settings) -> tuple[bytes, DecodedImage]:
    content = await upload.read(settings.max_request_bytes + 1)
    if len(content) > settings.max_request_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded image exceeds the configured request limit",
        )
    try:
        decoded = decode_image(content, settings.max_image_pixels)
    except InvalidImageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return content, decoded
