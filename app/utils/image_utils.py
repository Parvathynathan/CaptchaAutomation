from dataclasses import dataclass
from io import BytesIO

from PIL import Image, UnidentifiedImageError


ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class InvalidImageError(ValueError):
    pass


@dataclass(frozen=True)
class DecodedImage:
    image: Image.Image
    width: int
    height: int
    format: str


def decode_image(data: bytes, max_pixels: int) -> DecodedImage:
    if not data:
        raise InvalidImageError("Image file is empty")
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format not in ALLOWED_FORMATS:
                raise InvalidImageError("Supported image formats are JPEG, PNG, and WebP")
            opened.verify()
        with Image.open(BytesIO(data)) as opened:
            width, height = opened.size
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise InvalidImageError("Image dimensions are empty or exceed the configured limit")
            image = opened.convert("RGB")
            image.load()
            return DecodedImage(image=image, width=width, height=height, format=opened.format or "")
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("Uploaded file is not a valid image") from exc

