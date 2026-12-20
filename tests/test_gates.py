"""The gates: the one function every request passes through."""

from __future__ import annotations

import pytest
from conftest import FakeCategoryGate, FakeNsfwGate, FakePersonGate, make_gates
from PIL import Image

from tryon.errors import TryOnError
from tryon.gates import PersonFinding, _feature_tensor, validate_request


def person_image() -> Image.Image:
    return Image.new("RGB", (400, 600), (200, 190, 180))


def garment_image() -> Image.Image:
    return Image.new("RGB", (400, 500), (20, 20, 20))


def test_accepts_a_person_and_a_garment(settings):
    gates = make_gates()
    result = validate_request(person_image(), garment_image(), gates=gates, settings=settings)
    assert result.category == "tops"
    assert result.category_confidence > 0
    # the fake person gate always finds someone, so a garment photo reads as worn
    assert result.garment_photo_type == "model"
    assert "person_gate" in result.timings_ms


def test_person_check_runs_first(settings):
    gates = make_gates(person=FakePersonGate(found=False))
    with pytest.raises(TryOnError) as caught:
        validate_request(person_image(), garment_image(), gates=gates, settings=settings)
    assert caught.value.code == "no_person"
    assert gates.nsfw.calls == 0
    assert gates.category.calls == 0


def test_content_check_runs_before_the_category_is_detected(settings):
    gates = make_gates(nsfw=FakeNsfwGate(score=0.91))
    with pytest.raises(TryOnError) as caught:
        validate_request(person_image(), garment_image(), gates=gates, settings=settings)
    assert caught.value.code == "unsafe_content"
    assert gates.category.calls == 0


def test_explicit_category_skips_detection(settings):
    gates = make_gates(category=FakeCategoryGate(category="bottoms"))
    result = validate_request(person_image(), garment_image(), category="one-pieces", gates=gates, settings=settings)
    assert result.category == "one-pieces"
    assert gates.category.calls == 0


def test_auto_category_uses_the_detector(settings):
    gates = make_gates(category=FakeCategoryGate(category="bottoms", confidence=0.71))
    result = validate_request(person_image(), garment_image(), category="auto", gates=gates, settings=settings)
    assert result.category == "bottoms"
    assert result.category_confidence == pytest.approx(0.71)


def test_a_worn_garment_is_detected_as_a_model_photo(settings):
    gates = make_gates(person=FakePersonGate(found=True))
    result = validate_request(person_image(), garment_image(), gates=gates, settings=settings)
    assert result.garment_photo_type == "model"
    assert result.garment_photo_type_source == "auto"


def test_a_product_shot_is_detected_as_flat_lay(settings):
    class NoPersonOnGarment(FakePersonGate):
        def __init__(self):
            super().__init__(found=True)
            self.seen = 0

        def check(self, image):
            self.seen += 1
            if self.seen == 1:
                return PersonFinding(found=True, score=0.95, height_ratio=0.8)
            return PersonFinding(found=False, score=0.1, height_ratio=0.0, reason="none")

    gates = make_gates(person=NoPersonOnGarment())
    result = validate_request(person_image(), garment_image(), gates=gates, settings=settings)
    assert result.garment_photo_type == "flat-lay"


def test_unknown_category_is_rejected(settings):
    with pytest.raises(TryOnError) as caught:
        validate_request(person_image(), garment_image(), category="hats", gates=make_gates(), settings=settings)
    assert caught.value.code == "unknown_category"


def test_error_payload_has_no_internals(settings):
    with pytest.raises(TryOnError) as caught:
        validate_request(person_image(), garment_image(), category="hats", gates=make_gates(), settings=settings)
    payload = caught.value.payload()
    assert set(payload) == {"error"}
    assert "Traceback" not in str(payload)


def test_clip_features_are_unwrapped_for_both_transformers_shapes():
    """transformers 5.x returns a model output object, 4.x a plain tensor."""

    class Tensorish:
        def norm(self, dim=-1, keepdim=True):
            return 1.0

    class Output:
        pooler_output = Tensorish()

    tensor = Tensorish()
    assert _feature_tensor(tensor) is tensor
    assert _feature_tensor(Output()) is Output.pooler_output
    assert _feature_tensor((tensor,)) is tensor
    with pytest.raises(TryOnError) as caught:
        _feature_tensor(object())
    assert caught.value.code == "clip_features_unavailable"
