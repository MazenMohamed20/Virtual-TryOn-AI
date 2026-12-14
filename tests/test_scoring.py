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


# --- added detail -----------------------------------------------------------

from tryon.scoring import added_detail  # noqa: E402


def plain_shirt_result(anomaly: bool):
    """A person and a result that differ only over a flat dark shirt."""

    person = Image.new("RGB", (240, 360), (250, 250, 250))
    result = person.copy()
    shirt = (slice(90, 260), slice(60, 180))
    result.paste((20, 20, 20), (shirt[1].start, shirt[0].start, shirt[1].stop, shirt[0].stop))

    if anomaly:
        array = np.array(result)
        for step in range(0, 60):
            y = 110 + step
            x = 80 + step
            array[y : y + 2, x : x + 2] = (230, 230, 230)
        result = Image.fromarray(array)

    return person, result


def test_a_clean_result_adds_nothing():
    person, result = plain_shirt_result(anomaly=False)
    detail = added_detail(person, result)
    assert detail["flagged"] is False
    assert detail["score"] == pytest_approx(100.0)
    assert detail["anomaly_ratio"] == 0


def test_a_thin_bright_structure_is_flagged():
    person, result = plain_shirt_result(anomaly=True)
    detail = added_detail(person, result)
    assert detail["flagged"] is True
    assert detail["anomaly_ratio"] > 0
    assert detail["score"] < 50


def test_an_unchanged_image_has_nothing_to_judge():
    person, _ = plain_shirt_result(anomaly=False)
    detail = added_detail(person, person.copy())
    assert detail["scored"] is False
    assert detail["flagged"] is False
