"""How much of the person survived the try-on, measured rather than asserted.

The idea is simple: the garment region is allowed to change, everything else
is not. So we take the human-parsing labels of the person photo, build a mask
of every pixel that is *not* the garment, and compare the person photo with
the result over exactly those pixels with SSIM.

The person photo and the result share pixel geometry (both go through
``image_utils.letterbox`` onto the model canvas), so the comparison is a
straight pixel comparison with no alignment guessing.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

# Label ids from fashn-human-parser:
# 0 background, 1 face, 2 hair, 3 top, 4 dress, 5 skirt, 6 pants, 7 belt,
# 8 bag, 9 hat, 10 scarf, 11 glasses, 12 arms, 13 hands, 14 legs, 15 feet,
# 16 torso, 17 jewelry.
GARMENT_LABELS: dict[str, tuple[int, ...]] = {
    "tops": (3, 16),
    "bottoms": (5, 6),
    "one-pieces": (4,),
}

REGION_LABELS: dict[str, tuple[int, ...]] = {
    "face_and_hair": (1, 2),
    "hands": (13,),
    "arms": (12,),
    "legs_and_feet": (14, 15),
    "background": (0,),
}

# A region smaller than this share of the frame is not worth scoring.
MIN_REGION_COVERAGE = 0.002


def _box_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean over a window x window box, same shape as the input."""

    pad = window // 2
    padded = np.pad(values, pad, mode="reflect")
    integral = padded.cumsum(0).cumsum(1)
    integral = np.pad(integral, ((1, 0), (1, 0)))
    total = (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )
    return total / float(window * window)


def ssim_map(a: np.ndarray, b: np.ndarray, window: int = 7) -> np.ndarray:
    """Structural similarity between two float arrays in [0, 1]."""

    c1 = 0.01**2
    c2 = 0.03**2
    mu_a = _box_mean(a, window)
    mu_b = _box_mean(b, window)
    var_a = _box_mean(a * a, window) - mu_a * mu_a
    var_b = _box_mean(b * b, window) - mu_b * mu_b
    cov = _box_mean(a * b, window) - mu_a * mu_b

    numerator = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return numerator / np.maximum(denominator, 1e-12)


def _masked_ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    values = ssim_map(a, b)[mask]
    return float(np.clip(values.mean(), -1.0, 1.0))


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    return _box_mean(mask.astype(np.float64), radius * 2 + 1) > 0.0


def _labels_for(image_size: tuple[int, int], labels: np.ndarray) -> np.ndarray:
    """Resample the parser labels onto the model canvas, nearest neighbour."""

    if labels.shape == (image_size[1], image_size[0]):
        return labels
    label_image = Image.fromarray(labels.astype(np.uint8), mode="L")
    resized = label_image.resize(image_size, Image.Resampling.NEAREST)
    return np.array(resized)


def _to_gray(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
    return array


def _verdict(score: float) -> str:
    if score >= 0.95:
        return "preserved"
    if score >= 0.88:
        return "minor drift"
    return "changed"


def body_preservation(
    person: Image.Image,
    result: Image.Image,
    labels: np.ndarray,
    category: str,
    *,
    dilate_px: int = 10,
) -> dict:
    """Score the result against the person photo outside the garment region.

    Returns a 0-100 score plus a per-region breakdown. The score is SSIM on
    the untouched pixels, so 100 means the model left them alone and a low
    number means it rewrote parts of the person it should not have.
    """

    if person.size != result.size:
        raise ValueError(f"person {person.size} and result {result.size} must match")

    if category not in GARMENT_LABELS:
        raise ValueError(f"unknown category: {category}")

    width, height = result.size
    label_map = _labels_for((width, height), labels)

    person_gray = _to_gray(person)
    result_gray = _to_gray(result)

    garment_mask = np.isin(label_map, GARMENT_LABELS[category])
    garment_mask = _dilate(garment_mask, dilate_px)
    keep_mask = ~garment_mask

    overall = _masked_ssim(person_gray, result_gray, keep_mask)

    regions: dict[str, dict[str, float]] = {}
    for name, ids in REGION_LABELS.items():
        region_mask = np.isin(label_map, ids) & keep_mask
        coverage = float(region_mask.sum()) / float(width * height)
        if coverage < MIN_REGION_COVERAGE:
            regions[name] = {"score": None, "coverage": round(coverage, 4), "scored": False}
            continue
        score = _masked_ssim(person_gray, result_gray, region_mask)
        regions[name] = {
            "score": round(score * 100, 1),
            "coverage": round(coverage, 4),
            "scored": True,
        }

    garment_coverage = float(garment_mask.sum()) / float(width * height)

    return {
        "score": round(overall * 100, 1),
        "verdict": _verdict(overall),
        "method": (
            "SSIM between the person photo and the result over every pixel outside "
            "the garment region (human parsing labels, garment area dilated 10 px)"
        ),
        "regions": regions,
        "garment_coverage": round(garment_coverage, 4),
    }
