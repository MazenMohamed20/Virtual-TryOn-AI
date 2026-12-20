"""What the service refuses, before any inference runs.

Three small local models do the checking, so it stays free and offline:

* ``PersonGate``   - torchvision Faster R-CNN (MobileNetV3, COCO) finds people.
* ``NsfwGate``     - Falconsai/nsfw_image_detection (ViT) flags explicit content.
* ``CategoryGate`` - CLIP zero-shot reads tops / bottoms / one-pieces off the
  garment photo.

``validate_request`` is the single place the rule lives. The API handler and
the CLI both call it, and neither of them talks to a model directly.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .errors import TryOnError

CATEGORIES = ("tops", "bottoms", "one-pieces")

# Zero-shot prompts for the garment category. Several per class, because a
# single prompt is brittle on flat-lay product shots.
CATEGORY_PROMPTS: dict[str, tuple[str, ...]] = {
    "tops": (
        "a photo of a t-shirt",
        "a photo of a shirt",
        "a photo of a sweater or hoodie",
        "a photo of a jacket",
        "a photo of a blouse or top",
    ),
    "bottoms": (
        "a photo of a pair of trousers",
        "a photo of jeans",
        "a photo of shorts",
        "a photo of a skirt",
        "a photo of pants",
    ),
    "one-pieces": (
        "a photo of a dress",
        "a photo of a jumpsuit",
        "a photo of a one-piece outfit",
        "a photo of a gown",
    ),
}


def _feature_tensor(output: Any) -> Any:
    """The embedding out of a CLIP feature call, whichever transformers returns.

    transformers 4.x hands back a plain tensor. transformers 5.x hands back the
    text/vision model's output object, with the projected embedding already in
    ``pooler_output``. The numbers are the same, so unwrap the object instead of
    pinning a version.
    """

    if isinstance(output, (tuple, list)):
        output = output[0]
    pooled = getattr(output, "pooler_output", None)
    if pooled is not None:
        return pooled
    if hasattr(output, "norm"):
        return output
    raise TryOnError(
        "clip_features_unavailable",
        "The category check could not read the garment categories out of CLIP.",
        status_code=503,
        hint="Check the installed transformers version: pip show transformers",
        details={"returned": type(output).__name__},
    )


@dataclass
class PersonFinding:
    found: bool
    score: float = 0.0
    height_ratio: float = 0.0
    reason: str = ""


@dataclass
class NsfwFinding:
    score: float
    label: str


@dataclass
class CategoryFinding:
    category: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class GateResult:
    """Everything the model needs, plus what the checks learned on the way."""

    person: Image.Image
    garment: Image.Image
    category: str
    category_confidence: float
    category_scores: dict[str, float]
    garment_photo_type: str
    garment_photo_type_source: str
    timings_ms: dict[str, float]


class _LazyModel:
    """Loads a model on first use, once, from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False

    def ensure(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if not self._loaded:
                try:
                    self._load()
                except ImportError as exc:
                    raise TryOnError(
                        "gate_not_installed",
                        "One of the input checks is not installed in this environment.",
                        status_code=503,
                        hint="Run: pip install -r requirements.txt",
                        details={"missing": str(exc)},
                    ) from exc
                self._loaded = True

    def _load(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def release(self) -> None:  # pragma: no cover - overridden
        self._loaded = False


class PersonGate(_LazyModel):
    """Answers one question: is there a person in this photo, and how big."""

    def __init__(self, device: str = "cpu", min_score: float = 0.60, min_height_ratio: float = 0.25) -> None:
        super().__init__()
        self.device_name = device
        self.min_score = min_score
        self.min_height_ratio = min_height_ratio
        self._model = None
        self._weights = None

    def _load(self) -> None:
        import torch
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
        )

        self._weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=self._weights)
        self._torch = torch
        self._model = model.eval().to(self.device_name)

    def check(self, image: Image.Image) -> PersonFinding:
        self.ensure()
        tensor = self._weights.transforms()(image)
        with self._torch.inference_mode():
            prediction = self._model([tensor.to(self.device_name)])[0]

        best = PersonFinding(found=False)
        labels = prediction.get("labels")
        if labels is None:
            return best

        height = float(image.height)
        for box, score, label in zip(prediction["boxes"].tolist(), prediction["scores"].tolist(), labels.tolist()):
            if int(label) != 1:  # COCO class 1 is person
                continue
            ratio = (box[3] - box[1]) / height if height else 0.0
            if score > best.score:
                best = PersonFinding(found=False, score=float(score), height_ratio=float(ratio))
            if score >= self.min_score and ratio >= self.min_height_ratio:
                return PersonFinding(found=True, score=float(score), height_ratio=float(ratio))

        if best.score < self.min_score:
            best.reason = f"no person detected (best person score {best.score:.2f})"
        else:
            best.reason = (
                f"a person was detected but only {best.height_ratio:.0%} of the frame height, "
                f"below the {self.min_height_ratio:.0%} minimum"
            )
        return best

    def release(self) -> None:
        self._model = None
        super().release()


class NsfwGate(_LazyModel):
    """Flags sexual or explicit content in an upload."""

    MODEL_ID = "Falconsai/nsfw_image_detection"

    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.device_name = device
        self._processor = None
        self._model = None
        self._nsfw_index: int | None = None

    def _load(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self._torch = torch
        self._processor = AutoImageProcessor.from_pretrained(self.MODEL_ID)
        self._model = AutoModelForImageClassification.from_pretrained(self.MODEL_ID).eval().to(self.device_name)
        id2label = self._model.config.id2label
        self._nsfw_index = next(
            (int(i) for i, name in id2label.items() if "nsfw" in str(name).lower()),
            None,
        )
        if self._nsfw_index is None:
            raise RuntimeError(f"{self.MODEL_ID} has no nsfw label: {id2label}")

    def check(self, image: Image.Image) -> NsfwFinding:
        self.ensure()
        inputs = self._processor(images=image, return_tensors="pt").to(self.device_name)
        with self._torch.inference_mode():
            logits = self._model(**inputs).logits
            probabilities = logits.softmax(dim=-1)[0]
        score = float(probabilities[self._nsfw_index])
        label = str(self._model.config.id2label[self._nsfw_index])
        return NsfwFinding(score=score, label=label)

    def release(self) -> None:
        self._model = None
        self._processor = None
        super().release()


class CategoryGate(_LazyModel):
    """Reads the garment category off the garment photo with CLIP."""

    MODEL_ID = "openai/clip-vit-base-patch32"

    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.device_name = device
        self._processor = None
        self._model = None
        self._text_embeddings: dict[str, Any] = {}

    def _load(self) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self._processor = CLIPProcessor.from_pretrained(self.MODEL_ID)
        self._model = CLIPModel.from_pretrained(self.MODEL_ID).eval().to(self.device_name)

        with torch.inference_mode():
            for category, prompts in CATEGORY_PROMPTS.items():
                inputs = self._processor(text=list(prompts), return_tensors="pt", padding=True).to(self.device_name)
                text_features = _feature_tensor(self._model.get_text_features(**inputs))
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                self._text_embeddings[category] = text_features.mean(dim=0)

    def detect(self, garment: Image.Image) -> CategoryFinding:
        self.ensure()
        inputs = self._processor(images=garment, return_tensors="pt").to(self.device_name)
        with self._torch.inference_mode():
            image_features = _feature_tensor(self._model.get_image_features(**inputs))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        logits: dict[str, float] = {}
        for category, text_feature in self._text_embeddings.items():
            similarity = float((image_features @ text_feature).item())
            logits[category] = similarity

        # CLIP similarities sit in a narrow band, so scale them before softmax.
        scale = 100.0
        top = max(logits.values())
        exp = {name: pow(2.718281828, (value - top) * scale) for name, value in logits.items()}
        total = sum(exp.values())
        scores = {name: value / total for name, value in exp.items()}
        best = max(scores, key=scores.get)
        return CategoryFinding(category=best, confidence=scores[best], scores=scores)

    def release(self) -> None:
        self._model = None
        self._processor = None
        self._text_embeddings = {}
        super().release()


@dataclass
class Gates:
    """The three checks, bundled so they can be swapped out in tests."""

    person: PersonGate
    nsfw: NsfwGate
    category: CategoryGate


def build_gates(settings) -> Gates:
    return Gates(
        person=PersonGate(
            device=settings.gate_device,
            min_score=settings.person_min_score,
            min_height_ratio=settings.person_min_height_ratio,
        ),
        nsfw=NsfwGate(device=settings.gate_device),
        category=CategoryGate(device=settings.gate_device),
    )


def validate_request(
    person: Image.Image,
    garment: Image.Image,
    *,
    category: str = "auto",
    garment_photo_type: str = "auto",
    gates: Gates,
    settings,
) -> GateResult:
    """The one gate every request passes through.

    Refuses anything that is not a usable photo of a person in normal
    clothing, before the try-on model is loaded or called. Raises
    ``TryOnError`` with a reason the user can act on; never returns a
    rejected image.
    """

    timings: dict[str, float] = {}

    if category not in ("auto", *CATEGORIES):
        raise TryOnError(
            "unknown_category",
            f"'{category}' is not a category this service knows.",
            hint="Use one of: tops, bottoms, one-pieces, or auto.",
            details={"allowed": ["auto", *CATEGORIES]},
        )

    if garment_photo_type not in ("auto", "model", "flat-lay"):
        raise TryOnError(
            "unknown_garment_photo_type",
            f"'{garment_photo_type}' is not a garment photo type this service knows.",
            hint="Use one of: model, flat-lay, or auto.",
            details={"allowed": ["auto", "model", "flat-lay"]},
        )

    started = time.perf_counter()
    person_finding = gates.person.check(person)
    timings["person_gate"] = (time.perf_counter() - started) * 1000

    if not person_finding.found:
        raise TryOnError(
            "no_person",
            "No person was found in the person photo, so there is nothing to dress.",
            hint=(
                "Use a photo of a person standing or sitting, showing at least "
                "the upper body. Product shots, landscapes and objects are refused."
            ),
            details={"person_score": round(person_finding.score, 3), "reason": person_finding.reason},
        )

    started = time.perf_counter()
    person_nsfw = gates.nsfw.check(person)
    timings["person_nsfw"] = (time.perf_counter() - started) * 1000
    if person_nsfw.score >= settings.nsfw_reject_at:
        raise TryOnError(
            "unsafe_content",
            "The person photo was refused by the content check.",
            hint="Use a normal, fully clothed photo of a person.",
            details={"nsfw_score": round(person_nsfw.score, 3)},
        )

    started = time.perf_counter()
    garment_nsfw = gates.nsfw.check(garment)
    timings["garment_nsfw"] = (time.perf_counter() - started) * 1000
    if garment_nsfw.score >= settings.nsfw_reject_at:
        raise TryOnError(
            "unsafe_content",
            "The garment photo was refused by the content check.",
            hint="Use a normal product photo or a photo of the garment being worn.",
            details={"nsfw_score": round(garment_nsfw.score, 3)},
        )

    if category == "auto":
        started = time.perf_counter()
        finding = gates.category.detect(garment)
        timings["category"] = (time.perf_counter() - started) * 1000
        resolved_category = finding.category
        category_confidence = finding.confidence
        category_scores = finding.scores
    else:
        resolved_category = category
        category_confidence = 1.0
        category_scores = {category: 1.0}

    if garment_photo_type == "auto":
        started = time.perf_counter()
        garment_finding = gates.person.check(garment)
        timings["garment_photo_type"] = (time.perf_counter() - started) * 1000
        # A garment photographed on a person is a "model" shot; a product
        # shot on its own is "flat-lay". The model wants to know which.
        resolved_type = "model" if garment_finding.found else "flat-lay"
        type_source = "auto"
    else:
        resolved_type = garment_photo_type
        type_source = "request"

    return GateResult(
        person=person,
        garment=garment,
        category=resolved_category,
        category_confidence=round(category_confidence, 4),
        category_scores={name: round(value, 4) for name, value in category_scores.items()},
        garment_photo_type=resolved_type,
        garment_photo_type_source=type_source,
        timings_ms={name: round(value, 1) for name, value in timings.items()},
    )
