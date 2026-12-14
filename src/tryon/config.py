"""Runtime settings, read once from the environment.

Every value has a working default, so ``python app.py`` runs with no
configuration at all. The only thing that usually needs setting is
``TRYON_WEIGHTS_DIR`` if the weights live somewhere other than ./weights.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

OUTPUT_WIDTH = 576
OUTPUT_HEIGHT = 864


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw in (None, "") else int(raw)


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw in (None, "") else float(raw)


def _str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw in (None, "") else raw


@dataclass(frozen=True)
class Settings:
    """Everything the service needs to know about its environment."""

    weights_dir: Path = field(default_factory=lambda: Path(_str("TRYON_WEIGHTS_DIR", "weights")))
    # "auto" picks CUDA when torch reports it, otherwise CPU.
    device: str = field(default_factory=lambda: _str("TRYON_DEVICE", "auto"))
    # The input gates are small and run on the CPU by default, so they never
    # compete with the try-on model for VRAM.
    gate_device: str = field(default_factory=lambda: _str("TRYON_GATE_DEVICE", "cpu"))

    max_upload_mb: int = field(default_factory=lambda: _int("TRYON_MAX_UPLOAD_MB", 20))
    min_side_px: int = field(default_factory=lambda: _int("TRYON_MIN_SIDE_PX", 64))
    max_side_px: int = field(default_factory=lambda: _int("TRYON_MAX_SIDE_PX", 6000))

    # Person gate: a COCO person box has to reach both thresholds.
    person_min_score: float = field(default_factory=lambda: _float("TRYON_PERSON_MIN_SCORE", 0.60))
    person_min_height_ratio: float = field(default_factory=lambda: _float("TRYON_PERSON_MIN_HEIGHT_RATIO", 0.25))
    # Content gate: reject at or above this probability.
    nsfw_reject_at: float = field(default_factory=lambda: _float("TRYON_NSFW_REJECT_AT", 0.60))

    max_queue_wait_s: float = field(default_factory=lambda: _float("TRYON_MAX_QUEUE_WAIT_S", 120.0))
    # How many candidates one request generates. Each candidate is a separate
    # pass, so time and VRAM stay flat as this grows, and the winner is chosen
    # by code, never by eye.
    candidates: int = field(default_factory=lambda: _int("TRYON_CANDIDATES", 3))
    # Empty means no token: the service stays open, which is what you want on
    # your own machine. Set it before anyone else can reach the port.
    api_token: str = field(default_factory=lambda: _str("TRYON_API_TOKEN", ""))
    preload: bool = field(default_factory=lambda: os.environ.get("TRYON_PRELOAD", "") not in ("", "0", "false"))

    @property
    def output_size(self) -> tuple[int, int]:
        """(width, height) the try-on model works in."""
        return OUTPUT_WIDTH, OUTPUT_HEIGHT


def default_settings() -> Settings:
    return Settings()
