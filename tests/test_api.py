"""The HTTP contract: what comes back, and what never reaches the model."""

from __future__ import annotations

from dataclasses import replace

from conftest import FakeCategoryGate, FakeNsfwGate, FakePersonGate, StubEngine, image_bytes, make_gates


def post_tryon(client, **overrides):
    files = {
        "person": ("person.png", overrides.pop("person", image_bytes()), "image/png"),
        "garment": ("garment.png", overrides.pop("garment", image_bytes(size=(300, 400), color=(10, 10, 10))), "image/png"),
    }
    data = {"category": "auto", "garment_photo_type": "auto"}
    data.update(overrides)
    return client.post("/tryon", files=files, data=data)


def test_health_reports_model_and_limits(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "FASHN VTON v1.5"
    assert body["output_size"] == [576, 864]
    assert body["limits"]["person_min_score"] > 0


def test_categories_lists_the_three_classes(client):
    body = client.get("/categories").json()
    assert body["categories"] == ["tops", "bottoms", "one-pieces"]
    assert body["auto_detect"] is True


def test_index_serves_the_interface(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Virtual Try-On" in response.text
    assert "before" in response.text


def test_tryon_returns_image_score_and_category(client):
    response = post_tryon(client)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["image"] and body["person"]
    assert body["size"] == {"width": 576, "height": 864}
    assert body["category"] == "tops"
    assert body["garment_photo_type"] in ("model", "flat-lay")
    assert 0 <= body["body_preservation"]["score"] <= 100
    assert body["body_preservation"]["method"]
    assert client.engine.calls == 3, "three candidates by default"


def test_engine_receives_the_resolved_category_and_photo_type(client):
    post_tryon(client, category="bottoms", garment_photo_type="flat-lay")
    assert client.engine.last_kwargs["category"] == "bottoms"
    assert client.engine.last_kwargs["garment_photo_type"] == "flat-lay"


def test_no_person_is_refused_before_the_model_runs(settings):
    from fastapi.testclient import TestClient

    from tryon.service import create_app

    engine = StubEngine()
    gates = make_gates(person=FakePersonGate(found=False, score=0.12))
    client = TestClient(create_app(settings=settings, engine=engine, gates=gates))

    response = post_tryon(client)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "no_person"
    assert "person" in error["message"].lower()
    assert error["hint"]
    assert engine.calls == 0, "a refused image must never reach the model"
    assert gates.nsfw.calls == 0, "the content check should not even run after a failed person check"


def test_nsfw_is_refused_before_the_model_runs(settings):
    from fastapi.testclient import TestClient

    from tryon.service import create_app

    engine = StubEngine()
    gates = make_gates(nsfw=FakeNsfwGate(score=0.97))
    client = TestClient(create_app(settings=settings, engine=engine, gates=gates))

    response = post_tryon(client)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsafe_content"
    assert engine.calls == 0


def test_unknown_category_is_refused(client):
    response = post_tryon(client, category="hats")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unknown_category"
    assert client.engine.calls == 0


def test_broken_image_is_refused_with_a_readable_reason(client):
    response = post_tryon(client, person=b"this is not an image")
    assert response.status_code == 422
    body = response.json()["error"]
    assert body["code"] == "not_an_image"
    assert body["message"].endswith("can read.")
    assert "Traceback" not in response.text


def test_empty_upload_is_refused(client):
    response = post_tryon(client, person=b"")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_upload"


def test_oversized_upload_is_refused(settings):
    from fastapi.testclient import TestClient

    from tryon.service import create_app

    tight = replace(settings, max_upload_mb=0)
    client = TestClient(create_app(settings=tight, engine=StubEngine(), gates=make_gates()))
    response = post_tryon(client)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "upload_too_large"


def test_tiny_image_is_refused(settings):
    from fastapi.testclient import TestClient

    from tryon.service import create_app

    client = TestClient(create_app(settings=settings, engine=StubEngine(), gates=make_gates()))
    response = post_tryon(client, person=image_bytes(size=(20, 20)))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "image_too_small"


def test_missing_field_returns_a_clean_422(client):
    response = client.post("/tryon", files={"person": ("p.png", image_bytes(), "image/png")})
    assert response.status_code == 422
    body = response.json()["error"]
    assert body["code"] == "invalid_request"
    assert body["details"]["fields"]


def test_bad_parameter_is_refused(client):
    response = post_tryon(client, num_timesteps="0")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_parameter"
    assert client.engine.calls == 0


def test_category_detector_is_skipped_when_the_category_is_given(settings):
    from fastapi.testclient import TestClient

    from tryon.service import create_app

    category = FakeCategoryGate()
    client = TestClient(create_app(settings=settings, engine=StubEngine(), gates=make_gates(category=category)))
    post_tryon(client, category="one-pieces")
    assert category.calls == 0


# --- best of N --------------------------------------------------------------


def _client_with_engine(settings, anomaly_seeds):
    from fastapi.testclient import TestClient

    from tryon.service import create_app

    engine = StubEngine(anomaly_seeds=anomaly_seeds)
    client = TestClient(create_app(settings=settings, engine=engine, gates=make_gates()))
    client.engine = engine
    return client


def test_three_candidates_are_generated_and_scored(settings):
    client = _client_with_engine(settings, anomaly_seeds=())
    body = post_tryon(client).json()
    assert body["checked_candidates"] == 3
    assert len(body["candidates"]) == 3
    assert [c["seed"] for c in body["candidates"]] == [42, 43, 44]
    assert body["all_candidates_flagged"] is False
    assert "added_detail" in body


def test_a_candidate_that_adds_something_is_not_chosen(settings):
    client = _client_with_engine(settings, anomaly_seeds=(42,))
    body = post_tryon(client).json()
    assert body["candidates"][0]["added_detail_flagged"] is True
    assert body["chosen"] != 0
    assert body["all_candidates_flagged"] is False


def test_when_every_candidate_adds_something_it_says_so(settings):
    client = _client_with_engine(settings, anomaly_seeds=(42, 43, 44))
    response = post_tryon(client)
    assert response.status_code == 200
    body = response.json()
    assert body["all_candidates_flagged"] is True
    assert body["chosen"] in (0, 1, 2)


# --- the shared secret ------------------------------------------------------

def test_no_token_means_no_friction(settings):
    client = _client_with_engine(settings, anomaly_seeds=())
    assert post_tryon(client).status_code == 200


def test_a_required_token_is_enforced(settings):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from tryon.service import create_app

    guarded = replace(settings, api_token="s3cret")
    client = TestClient(create_app(settings=guarded, engine=StubEngine(), gates=make_gates()))

    refused = post_tryon(client)
    assert refused.status_code == 401
    assert refused.json()["error"]["code"] == "unauthorized"
    assert "X-API-Token" in refused.json()["error"]["hint"]

    files = {
        "person": ("p.png", image_bytes(), "image/png"),
        "garment": ("g.png", image_bytes(size=(300, 400), color=(9, 9, 9)), "image/png"),
    }
    allowed = client.post("/tryon", files=files, data={"category": "tops"}, headers={"X-API-Token": "s3cret"})
    assert allowed.status_code == 200


def test_health_reports_whether_a_token_is_required(settings):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from tryon.service import create_app

    open_client = TestClient(create_app(settings=settings, engine=StubEngine(), gates=make_gates()))
    assert open_client.get("/health").json()["auth"]["token_required"] is False

    guarded = replace(settings, api_token="s3cret")
    closed = TestClient(create_app(settings=guarded, engine=StubEngine(), gates=make_gates()))
    assert closed.get("/health").json()["auth"]["token_required"] is True
