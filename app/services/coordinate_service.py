import math
from dataclasses import dataclass


class CoordinateError(ValueError):
    pass


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float


def validate_box(box: Box, width: int, height: int) -> Box:
    if width <= 0 or height <= 0:
        raise CoordinateError("Image dimensions must be positive")
    values = (box.x1, box.y1, box.x2, box.y2)
    if not all(math.isfinite(value) for value in values):
        raise CoordinateError("Bounding box coordinates must be finite")
    if not (0 <= box.x1 < box.x2 <= width and 0 <= box.y1 < box.y2 <= height):
        raise CoordinateError("Bounding box is outside image bounds or has no area")
    return box


def clip_box(box: Box, width: int, height: int) -> Box | None:
    if width <= 0 or height <= 0:
        raise CoordinateError("Image dimensions must be positive")
    values = (box.x1, box.y1, box.x2, box.y2)
    if not all(math.isfinite(value) for value in values):
        raise CoordinateError("Bounding box coordinates must be finite")
    if box.x1 >= box.x2 or box.y1 >= box.y2:
        return None
    clipped = Box(
        max(0.0, min(float(width), box.x1)),
        max(0.0, min(float(height), box.y1)),
        max(0.0, min(float(width), box.x2)),
        max(0.0, min(float(height), box.y2)),
    )
    if clipped.x1 >= clipped.x2 or clipped.y1 >= clipped.y2:
        return None
    return clipped


def to_normalized(box: Box, width: int, height: int) -> Box:
    validate_box(box, width, height)
    return Box(box.x1 / width, box.y1 / height, box.x2 / width, box.y2 / height)


def from_crop(box: Box, crop_x: int, crop_y: int, image_width: int, image_height: int) -> Box:
    translated = Box(box.x1 + crop_x, box.y1 + crop_y, box.x2 + crop_x, box.y2 + crop_y)
    return validate_box(translated, image_width, image_height)


def to_viewport(
    box: Box,
    image_width: int,
    image_height: int,
    viewport_width: int,
    viewport_height: int,
    *,
    device_scale_factor: float = 1.0,
    viewport_offset_x: float = 0,
    viewport_offset_y: float = 0,
    scroll_x: float = 0,
    scroll_y: float = 0,
) -> Box:
    validate_box(box, image_width, image_height)
    if viewport_width <= 0 or viewport_height <= 0 or not math.isfinite(device_scale_factor) or device_scale_factor <= 0:
        raise CoordinateError("Viewport dimensions and device scale factor must be positive")
    scale_x = viewport_width / image_width / device_scale_factor
    scale_y = viewport_height / image_height / device_scale_factor
    return Box(
        box.x1 * scale_x + viewport_offset_x - scroll_x,
        box.y1 * scale_y + viewport_offset_y - scroll_y,
        box.x2 * scale_x + viewport_offset_x - scroll_x,
        box.y2 * scale_y + viewport_offset_y - scroll_y,
    )
