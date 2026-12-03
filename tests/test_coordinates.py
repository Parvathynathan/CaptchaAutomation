import pytest

from app.services.coordinate_service import (
    Box,
    CoordinateError,
    from_crop,
    to_normalized,
    to_viewport,
    validate_box,
)


def test_normalized_box_and_crop_offset():
    box = Box(10, 20, 50, 80)
    assert to_normalized(box, 100, 100) == Box(0.1, 0.2, 0.5, 0.8)
    assert from_crop(Box(1, 2, 11, 12), 10, 20, 100, 100) == Box(11, 22, 21, 32)


def test_rejects_nonfinite_and_out_of_bounds_boxes():
    with pytest.raises(CoordinateError):
        validate_box(Box(-1, 0, 5, 5), 10, 10)
    with pytest.raises(CoordinateError):
        validate_box(Box(0, 0, float("nan"), 5), 10, 10)
    with pytest.raises(CoordinateError):
        from_crop(Box(1, 1, 11, 11), 0, 0, 10, 10)


def test_viewport_conversion_accounts_for_scale_and_offsets():
    actual = to_viewport(
        Box(100, 50, 200, 150),
        400,
        200,
        800,
        400,
        device_scale_factor=2,
        viewport_offset_x=5,
        viewport_offset_y=7,
    )
    assert actual == Box(105, 57, 205, 157)
