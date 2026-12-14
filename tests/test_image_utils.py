"""Loading, decoding and the canvas geometry."""

from __future__ import annotations

from conftest import image_bytes

import pytest
from PIL import Image

from tryon.errors import TryOnError
from tryon.image_utils import decode_upload, encode_png_base64, letterbox


def test_letterbox_keeps_proportions_and_fills_the_canvas():
    wide = Image.new("RGB", (1200, 400), (255, 0, 0))
    out = letterbox(wide, (576, 864))
    assert out.size == (576, 864)
    # a 3:1 image fills the width and leaves white bands top and bottom
    assert out.getpixel((288, 5)) == (255, 255, 255)
    assert out.getpixel((288, 432)) == (255, 0, 0)


def test_letterbox_does_not_crop():
    tall = Image.new("RGB", (400, 1200), (0, 0, 255))
    out = letterbox(tall, (576, 864))
    assert out.size == (576, 864)
    assert out.getpixel((5, 432)) == (255, 255, 255)


def test_decode_upload_accepts_a_normal_photo(settings):
    image = decode_upload(image_bytes(size=(300, 400)), field="person", settings=settings)
    assert image.size == (300, 400)
    assert image.mode == "RGB"


def test_decode_upload_refuses_garbage(settings):
    with pytest.raises(TryOnError) as caught:
        decode_upload(b"\x00\x01\x02", field="garment", settings=settings)
    assert caught.value.code == "not_an_image"
    assert "garment" in caught.value.message


def test_decode_upload_refuses_empty(settings):
    with pytest.raises(TryOnError) as caught:
        decode_upload(b"", field="person", settings=settings)
    assert caught.value.code == "empty_upload"


def test_large_images_are_scaled_down(settings):
    small_limit = type(settings)(**{**settings.__dict__, "max_side_px": 500})
    image = decode_upload(image_bytes(size=(2000, 1000)), field="person", settings=small_limit)
    assert max(image.size) == 500


def test_base64_round_trip():
    import base64
    import io

    image = Image.new("RGB", (40, 60), (1, 2, 3))
    decoded = base64.b64decode(encode_png_base64(image))
    assert Image.open(io.BytesIO(decoded)).size == (40, 60)
