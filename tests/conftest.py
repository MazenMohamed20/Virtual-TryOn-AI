"""Shared fakes so the API can be tested without a GPU or a model."""

from __future__ import annotations

import io
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tryon.config import Settings, default_settings  # noqa: E402
from tryon.engine import EngineResult  # noqa: E402
from tryon.gates import CategoryFinding, Gates, NsfwFinding, PersonFinding  # noqa: E402


class FakePersonGate:
    def __init__(self, found: bool = True, score: float = 0.9, height_ratio: float = 0.8) -> None:
        self.found = found
        self.score = score
        self.height_ratio = height_ratio
        self.calls = 0

    def check(self, image: Image.Image) -> PersonFinding:
        self.calls += 1
        return PersonFinding(found=self.found, score=self.score, height_ratio=self.height_ratio, reason="fake")


class FakeNsfwGate:
    def __init__(self, score: float = 0.01) -> None:
        self.score = score
        self.calls = 0

    def check(self, image: Image.Image) -> NsfwFinding:
        self.calls += 1
        return NsfwFinding(score=self.score, label="nsfw")


class FakeCategoryGate:
    def __init__(self, category: str = "tops", confidence: float = 0.88) -> None:
        self.category = category
        self.confidence = confidence
        self.calls = 0

    def detect(self, garment: Image.Image) -> CategoryFinding:
        self.calls += 1
        return CategoryFinding(
            category=self.category,
            confidence=self.confidence,
            scores={self.category: self.confidence},
        )


def make_gates(**kwargs) -> Gates:
    return Gates(
        person=kwargs.get("person", FakePersonGate()),
        nsfw=kwargs.get("nsfw", FakeNsfwGate()),
        category=kwargs.get("category", FakeCategoryGate()),
    )


def canvas_labels(size: tuple[int, int]) -> np.ndarray:
    """A plausible label map: background, a face band, a torso band, hands."""

    width, height = size
    labels = np.zeros((height, width), dtype=np.uint8)
    labels[int(height * 0.05) : int(height * 0.22), int(width * 0.35) : int(width * 0.65)] = 1  # face
    labels[int(height * 0.25) : int(height * 0.62), int(width * 0.25) : int(width * 0.75)] = 16  # torso
    labels[int(height * 0.62) : int(height * 0.95), int(width * 0.30) : int(width * 0.70)] = 6  # pants
    labels[int(height * 0.55) : int(height * 0.62), int(width * 0.18) : int(width * 0.25)] = 13  # hand
    return labels


class StubEngine:
    """Stands in for FASHN: paints a garment block over the torso.

    It mirrors the real engine's contract: the result comes back on the model
    canvas, so the score compares like for like.
    """

    def __init__(self, output_size: tuple[int, int] = (576, 864), anomaly_seeds: tuple[int, ...] = ()) -> None:
        self.calls = 0
        self.last_kwargs: dict = {}
        self.output_size = output_size
        # seeds whose candidate gets a thin bright line drawn across the shirt,
        # which is what the added-detail check exists to catch
        self.anomaly_seeds = anomaly_seeds
        self.seeds_seen: list[int] = []

    def run_many(self, person, garment, *, category, garment_photo_type, seeds, num_timesteps=30, guidance_scale=1.5):
        return [
            self.run(
                person,
                garment,
                category=category,
                garment_photo_type=garment_photo_type,
                seed=seed,
                num_timesteps=num_timesteps,
                guidance_scale=guidance_scale,
            )
            for seed in seeds
        ]

    def run(self, person, garment, *, category, garment_photo_type, seed, num_timesteps, guidance_scale):
        self.calls += 1
        self.seeds_seen.append(seed)
        self.last_kwargs = {
            "category": category,
            "garment_photo_type": garment_photo_type,
            "seed": seed,
            "num_timesteps": num_timesteps,
            "guidance_scale": guidance_scale,
        }
        from tryon.image_utils import letterbox

        output = letterbox(person, self.output_size)
        labels = canvas_labels(output.size)
        torso = labels == 16
        array = np.array(output)
        array[torso] = (17, 17, 17)
        if seed in self.anomaly_seeds:
            rows = np.where(torso.any(axis=1))[0]
            cols = np.where(torso.any(axis=0))[0]
            top, bottom = rows[0], rows[-1]
            left, right = cols[0], cols[-1]
            for step in range(0, min(bottom - top, right - left) - 40):
                y = top + 20 + step
                x = left + 30 + step
                array[y : y + 2, x : x + 2] = (235, 235, 235)
        output = Image.fromarray(array)
        return EngineResult(
            image=output,
            labels=labels,
            seconds=0.42,
            device="cpu",
            dtype="float32",
            vram_peak_mb=None,
        )


def image_bytes(size=(300, 400), color=(120, 140, 160), fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def settings() -> Settings:
    return replace(default_settings(), weights_dir=Path("/nonexistent"), device="cpu")


@pytest.fixture
def client(settings):
    from fastapi.testclient import TestClient

    from tryon.service import create_app

    engine = StubEngine()
    gates = make_gates()
    app = create_app(settings=settings, engine=engine, gates=gates)
    test_client = TestClient(app)
    test_client.engine = engine
    test_client.gates = gates
    return test_client
