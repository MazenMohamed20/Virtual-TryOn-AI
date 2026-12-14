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


# --- added detail -----------------------------------------------------------
#
# The body score asks "did the person change". This asks the other half of the
# same question: "did something appear that was in neither photo". A necklace,
# a watch, a printed logo that is not on the garment, a strap. Those are thin,
# high-contrast structures sitting on top of a smooth garment, so they stand
# out sharply from their own neighbourhood while the garment around them does
# not. That is what this measures, and it needs no labels: the region of
# interest is simply the area the model rewrote.

ADDED_DETAIL_WINDOW = 7
ADDED_DETAIL_MIN_DELTA = 0.10
ADDED_DETAIL_MAD_MULTIPLIER = 3.0
ADDED_DETAIL_ERODE_PX = 8
ADDED_DETAIL_STD_CAP = 0.25
# Tuned against real output, not guessed: on the same person and garment pair,
# the candidate with the invented necklace measures 0.0014, a clean FASHN
# candidate 0.00009, an IDM-VTON run 0.00002, and a synthetic thin line drawn
# across a shirt 0.0149. The threshold sits in the gap. That is one pair and one
# synthetic case, not a validation set, so treat it as a starting point.
ADDED_DETAIL_FLAG_RATIO = 0.0005


def _changed_region(person_gray: np.ndarray, result_gray: np.ndarray, threshold: float = 0.06) -> np.ndarray:
    return np.abs(result_gray - person_gray) > threshold


def _thin_structure_ratio(
    gray: np.ndarray,
    region: np.ndarray,
    *,
    window: int,
    min_delta: float,
    mad_multiplier: float,
    std_cap: float,
) -> float:
    local_mean = _box_mean(gray, window)
    local_std = np.sqrt(np.maximum(_box_mean(gray * gray, window) - local_mean * local_mean, 0.0))
    deviation = np.abs(gray - local_mean)
    # Cap the adaptive term: a structure can inflate the local spread enough to
    # hide inside its own threshold, which is exactly how a necklace slips past.
    threshold = np.maximum(min_delta, np.minimum(mad_multiplier * local_std, std_cap))
    anomalous = (deviation > threshold) & region
    total = float(region.sum())
    return float(anomalous.sum()) / total if total else 0.0


def added_detail(
    person: Image.Image,
    result: Image.Image,
    garment: Image.Image | None = None,
    *,
    window: int = ADDED_DETAIL_WINDOW,
    min_delta: float = ADDED_DETAIL_MIN_DELTA,
    mad_multiplier: float = ADDED_DETAIL_MAD_MULTIPLIER,
    std_cap: float = ADDED_DETAIL_STD_CAP,
    flag_ratio: float = ADDED_DETAIL_FLAG_RATIO,
    erode_px: int = ADDED_DETAIL_ERODE_PX,
) -> dict:
    """Look for thin structures the result invented inside the rewritten area.

    Returns a 0-100 score where 100 means nothing was added, plus the raw
    ratios so the number can be argued with. When the garment photo is given,
    its own amount of thin detail (a print, a texture) raises the allowance, so
    a patterned shirt is not accused of inventing its own pattern.
    """

    if person.size != result.size:
        raise ValueError(f"person {person.size} and result {result.size} must match")

    person_gray = _to_gray(person)
    result_gray = _to_gray(result)

    region = _changed_region(person_gray, result_gray)
    if erode_px:
        # stay away from the seams where the garment meets skin, hair or the
        # background: legitimate hard edges live there
        region = _box_mean(region.astype(np.float64), erode_px * 2 + 1) >= 0.999

    coverage = float(region.sum()) / float(result.width * result.height)
    if coverage < 0.005:
        return {
            "score": None,
            "flagged": False,
            "anomaly_ratio": 0.0,
            "garment_detail_ratio": 0.0,
            "region_coverage": round(coverage, 4),
            "scored": False,
            "method": "no rewritten area large enough to judge",
        }

    anomaly_ratio = _thin_structure_ratio(
        result_gray, region, window=window, min_delta=min_delta, mad_multiplier=mad_multiplier, std_cap=std_cap
    )

    garment_ratio = 0.0
    if garment is not None:
        garment_gray = _to_gray(garment)
        garment_ratio = _thin_structure_ratio(
            garment_gray,
            np.ones_like(garment_gray, dtype=bool),
            window=window,
            min_delta=min_delta,
            mad_multiplier=mad_multiplier,
            std_cap=std_cap,
        )

    # The garment's own thin detail is a noise floor to subtract, not a licence
    # to double: a plain tee leaves the strict threshold in place, a busy print
    # raises it by roughly what the print itself contributes.
    allowance = max(flag_ratio, garment_ratio - flag_ratio)
    flagged = anomaly_ratio > allowance
    score = max(0.0, 100.0 * (1.0 - anomaly_ratio / (2.0 * allowance))) if allowance else 100.0

    return {
        "score": round(score, 1),
        "flagged": bool(flagged),
        "anomaly_ratio": round(anomaly_ratio, 6),
        "garment_detail_ratio": round(garment_ratio, 6),
        "allowance": round(allowance, 6),
        "region_coverage": round(coverage, 4),
        "scored": True,
        "method": (
            "share of the rewritten area whose pixels stand out from their own "
            f"{window}x{window} neighbourhood by more than max({min_delta}, "
            f"min({mad_multiplier} sigma, {std_cap})); seams excluded by eroding "
            f"{erode_px} px; allowance raised by the garment photo's own thin detail"
        ),
    }


def choose_candidate(candidates: list[dict]) -> dict:
    """Pick the winner from a batch: nothing added beats a better body score.

    A candidate that invented something is out unless every candidate did, in
    which case the least-bad one comes back and the caller is told.
    """

    def body_of(candidate: dict) -> float:
        value = candidate["body"]["score"]
        return 0.0 if value is None else float(value)

    def detail_of(candidate: dict) -> float:
        value = candidate["detail"]["score"]
        return 100.0 if value is None else float(value)

    clean = [candidate for candidate in candidates if not candidate["detail"]["flagged"]]
    pool = clean or candidates
    return max(pool, key=lambda candidate: (body_of(candidate), detail_of(candidate)))
