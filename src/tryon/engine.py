"""The try-on model, wrapped so the service layer stays dumb.

One class does the real work: ``FashnEngine``. It owns the FASHN VTON v1.5
pipeline and the human parser, puts the person photo on the model canvas,
runs one try-on, and hands back the result plus the parsing labels that the
body-preservation score needs.

Anything that cannot run (missing weights, no torch) raises ``TryOnError``
with a reason, never a traceback.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from .errors import TryOnError
from .image_utils import letterbox


@dataclass
class EngineResult:
    image: Image.Image
    labels: np.ndarray
    seconds: float
    device: str
    dtype: str
    vram_peak_mb: float | None


class TryOnEngine(Protocol):
    def run_many(
        self,
        person: Image.Image,
        garment: Image.Image,
        *,
        category: str,
        garment_photo_type: str,
        seeds: list[int],
        num_timesteps: int = 30,
        guidance_scale: float = 1.5,
    ) -> list[EngineResult]: ...

    def run(
        self,
        person: Image.Image,
        garment: Image.Image,
        *,
        category: str,
        garment_photo_type: str,
        seed: int,
        num_timesteps: int,
        guidance_scale: float,
    ) -> EngineResult: ...


class FashnEngine:
    """FASHN VTON v1.5 on the local GPU."""

    def __init__(self, settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._pipeline = None
        self._parser = None
        self._device = "unknown"
        self._dtype = "unknown"

    def _resolve_device(self) -> str:
        import torch

        if self.settings.device != "auto":
            return self.settings.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        """Load the models once. Safe to call from several threads."""

        if self._pipeline is not None:
            return

        with self._lock:
            if self._pipeline is not None:
                return

            try:
                import torch  # noqa: F401
                from fashn_human_parser import FashnHumanParser
                from fashn_vton import TryOnPipeline
            except ImportError as exc:  # pragma: no cover - environment problem
                raise TryOnError(
                    "model_not_installed",
                    "The try-on model is not installed in this environment.",
                    status_code=503,
                    hint="Run: pip install -r requirements.txt",
                    details={"missing": str(exc)},
                ) from exc

            weights_dir = self.settings.weights_dir
            if not weights_dir.exists():
                raise TryOnError(
                    "weights_missing",
                    f"The model weights are not in {weights_dir}.",
                    status_code=503,
                    hint="Run: python scripts/download_weights.py --weights-dir ./weights",
                )

            device = self._resolve_device()
            try:
                pipeline = TryOnPipeline(weights_dir=str(weights_dir), device=device)
            except FileNotFoundError as exc:
                raise TryOnError(
                    "weights_incomplete",
                    "The model weights folder exists but some files are missing.",
                    status_code=503,
                    hint="Re-run: python scripts/download_weights.py --weights-dir ./weights",
                    details={"missing": str(exc)},
                ) from exc

            self._parser = FashnHumanParser(device=device)
            self._pipeline = pipeline
            self._device = device
            self._dtype = "bfloat16" if getattr(pipeline, "inference_dtype", None) is not None and "bfloat16" in str(pipeline.inference_dtype) else "float32"

    def warmup(self) -> None:
        self.load()

    def run_many(
        self,
        person: Image.Image,
        garment: Image.Image,
        *,
        category: str,
        garment_photo_type: str,
        seeds: list[int],
        num_timesteps: int = 30,
        guidance_scale: float = 1.5,
    ) -> list[EngineResult]:
        """One pass per seed, on the same loaded pipeline.

        Sequential rather than batched on purpose: a batch of four at 576x864
        with classifier-free guidance is what pushes a 12 GB card over the
        edge, while one at a time stays flat.
        """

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

    def run(
        self,
        person: Image.Image,
        garment: Image.Image,
        *,
        category: str,
        garment_photo_type: str,
        seed: int = 42,
        num_timesteps: int = 30,
        guidance_scale: float = 1.5,
    ) -> EngineResult:
        self.load()
        import torch

        canvas = letterbox(person, self.settings.output_size)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        try:
            output = self._pipeline(
                person_image=canvas,
                garment_image=garment,
                category=category,
                garment_photo_type=garment_photo_type,
                num_samples=1,
                num_timesteps=num_timesteps,
                guidance_scale=guidance_scale,
                seed=seed,
                segmentation_free=True,
            )
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise TryOnError(
                "out_of_memory",
                "The GPU ran out of memory on this photo.",
                status_code=503,
                hint="Close other GPU apps, or lower TRYON_MAX_SIDE_PX.",
            ) from exc
        seconds = time.perf_counter() - started

        result_image = output.images[0].convert("RGB")
        labels = np.asarray(self._parser.predict(canvas))

        vram_peak_mb = None
        if torch.cuda.is_available():
            vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

        return EngineResult(
            image=result_image,
            labels=labels,
            seconds=round(seconds, 2),
            device=self._device,
            dtype=self._dtype,
            vram_peak_mb=vram_peak_mb,
        )
