"""The body-preservation score."""

from __future__ import annotations

import numpy as np
from conftest import canvas_labels
from PIL import Image

from tryon.scoring import body_preservation, ssim_map

SIZE = (192, 288)


def person_photo() -> Image.Image:
    rng = np.random.default_rng(0)
    noise = rng.integers(90, 160, size=(SIZE[1], SIZE[0], 3), dtype=np.uint8)
    return Image.fromarray(noise)


def test_identical_images_score_one_hundred():
    person = person_photo()
    score = body_preservation(person, person.copy(), canvas_labels(SIZE), "tops")
    assert score["score"] == pytest_approx(100.0)
    assert score["verdict"] == "preserved"
    for region in score["regions"].values():
        if region["scored"]:
            assert region["score"] == pytest_approx(100.0)


def test_changing_only_the_garment_region_keeps_the_score_high():
    person = person_photo()
    result = np.array(person)
    labels = canvas_labels(SIZE)
    result[labels == 16] = (0, 0, 0)
    score = body_preservation(person, Image.fromarray(result), labels, "tops")
    assert score["score"] > 95
    assert score["verdict"] == "preserved"


def test_rewriting_the_face_shows_up_in_the_face_region():
    person = person_photo()
    result = np.array(person)
    labels = canvas_labels(SIZE)
    result[labels == 1] = (255, 255, 255)
    score = body_preservation(person, Image.fromarray(result), labels, "tops")
    assert score["regions"]["face_and_hair"]["score"] < 60
    assert score["score"] < 95


def test_a_region_that_is_not_in_frame_is_marked_unscored():
    person = person_photo()
    labels = canvas_labels(SIZE)
    labels[labels == 13] = 0  # no hands visible
    score = body_preservation(person, person.copy(), labels, "tops")
    assert score["regions"]["hands"]["scored"] is False
    assert score["regions"]["hands"]["score"] is None


def test_garment_coverage_is_reported():
    person = person_photo()
    score = body_preservation(person, person.copy(), canvas_labels(SIZE), "tops")
    assert 0.1 < score["garment_coverage"] < 0.9


def test_ssim_map_is_one_for_equal_arrays():
    a = np.random.default_rng(1).random((64, 64))
    assert float(ssim_map(a, a).min()) == pytest_approx(1.0, abs=1e-6)


def test_mismatched_sizes_are_a_programming_error():
    person = person_photo()
    other = Image.new("RGB", (100, 100))
    try:
        body_preservation(person, other, canvas_labels(SIZE), "tops")
    except ValueError as exc:
        assert "must match" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def pytest_approx(value, abs=1e-6):
    import pytest

    return pytest.approx(value, abs=abs)
