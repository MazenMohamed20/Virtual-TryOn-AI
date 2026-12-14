"""The HTTP layer: four endpoints and one refusal path.

``POST /tryon`` is the only one that does work. It decodes both uploads,
runs them through ``gates.validate_request`` (the single place the rules
live), then hands the accepted pair to the engine, scores the result and
returns it. A refused request never reaches the model.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from .config import Settings, default_settings
from .engine import FashnEngine, TryOnEngine
from .errors import TryOnError
from .gates import CATEGORIES, Gates, build_gates, validate_request
from .image_utils import decode_upload, encode_png_base64, letterbox
from .scoring import added_detail, body_preservation, choose_candidate

logger = logging.getLogger("tryon")

STATIC_DIR = Path(__file__).parent / "static"

MODEL_NAME = "FASHN VTON v1.5"


def _device_report(settings: Settings) -> dict:
    try:
        import torch
    except ImportError:
        return {"device": "unavailable", "torch": None, "gpu": None}

    if settings.device != "auto":
        device = settings.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    gpu = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu = {
            "name": properties.name,
            "vram_mb": round(properties.total_memory / (1024 * 1024)),
            "bf16": bool(torch.cuda.is_bf16_supported()),
        }
    return {"device": device, "torch": torch.__version__, "gpu": gpu}


def create_app(
    settings: Settings | None = None,
    engine: TryOnEngine | None = None,
    gates: Gates | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    settings = settings or default_settings()
    gates = gates or build_gates(settings)
    engine = engine or FashnEngine(settings)
    static_dir = static_dir or STATIC_DIR

    app = FastAPI(
        title="Virtual Try-On API",
        version="1.0.0",
        description=(
            "Put a garment on a person without touching the person. Every request "
            "passes a person check and a content check before the model runs, and "
            "every result carries a body-preservation score."
        ),
    )
    app.state.settings = settings
    app.state.gates = gates
    app.state.engine = engine

    gpu_lock = threading.Lock()

    @app.exception_handler(TryOnError)
    async def _handle_tryon_error(request, exc: TryOnError):  # noqa: ANN001
        return JSONResponse(status_code=exc.status_code, content=exc.payload())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(request, exc: RequestValidationError):  # noqa: ANN001
        fields = [
            {"field": ".".join(str(part) for part in error.get("loc", [])), "problem": error.get("msg", "")}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "invalid_request",
                    "message": "The request is missing a required field or has a value the API cannot read.",
                    "hint": "Send multipart form data with a 'person' file and a 'garment' file.",
                    "details": {"fields": fields},
                }
            },
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request, exc: Exception):  # noqa: ANN001
        logger.exception("unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "The service hit an unexpected error and stopped before returning a result.",
                }
            },
        )

    def _work(
        person_bytes: bytes,
        garment_bytes: bytes,
        category: str,
        garment_photo_type: str,
        seed: int,
        num_timesteps: int,
        guidance_scale: float,
    ) -> dict:
        timings: dict[str, float] = {}

        started = time.perf_counter()
        person = decode_upload(person_bytes, field="person", settings=settings)
        garment = decode_upload(garment_bytes, field="garment", settings=settings)
        timings["decode"] = round((time.perf_counter() - started) * 1000, 1)

        checked = validate_request(
            person,
            garment,
            category=category,
            garment_photo_type=garment_photo_type,
            gates=gates,
            settings=settings,
        )

        canvas = letterbox(checked.person, settings.output_size)

        # Best of N. Each candidate is its own pass with its own seed, and the
        # winner is picked by code: the body must be intact, and nothing may
        # appear that was in neither photo.
        count = max(1, settings.candidates)
        seeds = [seed + offset for offset in range(count)]

        started = time.perf_counter()
        results = engine.run_many(
            checked.person,
            checked.garment,
            category=checked.category,
            garment_photo_type=checked.garment_photo_type,
            seeds=seeds,
            num_timesteps=num_timesteps,
            guidance_scale=guidance_scale,
        )
        timings["inference"] = round((time.perf_counter() - started) * 1000, 1)

        started = time.perf_counter()
        candidates = []
        for index, (result, candidate_seed) in enumerate(zip(results, seeds)):
            candidates.append(
                {
                    "index": index,
                    "seed": candidate_seed,
                    "result": result,
                    "body": body_preservation(canvas, result.image, result.labels, checked.category),
                    "detail": added_detail(canvas, result.image, checked.garment),
                }
            )
        timings["scoring"] = round((time.perf_counter() - started) * 1000, 1)

        chosen = choose_candidate(candidates)
        result = chosen["result"]
        all_flagged = all(candidate["detail"]["flagged"] for candidate in candidates)

        return {
            "image": encode_png_base64(result.image),
            "person": encode_png_base64(canvas),
            "mime": "image/png",
            "size": {"width": result.image.width, "height": result.image.height},
            "category": checked.category,
            "category_confidence": checked.category_confidence,
            "category_scores": checked.category_scores,
            "garment_photo_type": checked.garment_photo_type,
            "garment_photo_type_source": checked.garment_photo_type_source,
            "body_preservation": chosen["body"],
            "added_detail": chosen["detail"],
            "candidates": [
                {
                    "index": candidate["index"],
                    "seed": candidate["seed"],
                    "body_score": candidate["body"]["score"],
                    "added_detail_score": candidate["detail"]["score"],
                    "added_detail_flagged": candidate["detail"]["flagged"],
                    "anomaly_ratio": candidate["detail"]["anomaly_ratio"],
                    "seconds": candidate["result"].seconds,
                }
                for candidate in candidates
            ],
            "chosen": chosen["index"],
            "checked_candidates": len(candidates),
            "all_candidates_flagged": all_flagged,
            "model": MODEL_NAME,
            "device": result.device,
            "dtype": result.dtype,
            "vram_peak_mb": result.vram_peak_mb,
            "timings_ms": {
                **timings,
                **checked.timings_ms,
            },
        }

    def _check_token(provided: str | None) -> None:
        if not settings.api_token:
            return
        if provided != settings.api_token:
            raise TryOnError(
                "unauthorized",
                "This service requires an API token.",
                status_code=401,
                hint="Send it in the X-API-Token header.",
            )

    @app.get("/", include_in_schema=False)
    async def index():
        page = static_dir / "index.html"
        if not page.exists():  # pragma: no cover - only if packaged without static
            raise TryOnError("ui_missing", "The web interface is not in this install.", status_code=404)
        return FileResponse(page)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "model": MODEL_NAME,
            "weights_dir": str(settings.weights_dir),
            "output_size": list(settings.output_size),
            **_device_report(settings),
            "auth": {"token_required": bool(settings.api_token)},
            "limits": {
                "max_upload_mb": settings.max_upload_mb,
                "min_side_px": settings.min_side_px,
                "person_min_score": settings.person_min_score,
                "person_min_height_ratio": settings.person_min_height_ratio,
                "nsfw_reject_at": settings.nsfw_reject_at,
            },
        }

    @app.get("/categories")
    async def categories():
        return {
            "categories": list(CATEGORIES),
            "auto_detect": True,
            "garment_photo_types": ["model", "flat-lay"],
        }

    @app.post("/tryon")
    async def tryon(
        person: UploadFile = File(..., description="Photo of the person to dress"),
        garment: UploadFile = File(..., description="Photo of the garment"),
        category: str = Form("auto", description="tops, bottoms, one-pieces, or auto"),
        garment_photo_type: str = Form("auto", description="model, flat-lay, or auto"),
        seed: int = Form(42),
        num_timesteps: int = Form(30, description="20 fast, 30 balanced, 50 quality"),
        guidance_scale: float = Form(1.5),
        x_api_token: str | None = Header(default=None, alias="X-API-Token"),
    ):
        _check_token(x_api_token)

        if not 0 <= seed < 2**31:
            raise TryOnError("invalid_parameter", "seed must be between 0 and 2147483647.")
        if not 1 <= num_timesteps <= 100:
            raise TryOnError("invalid_parameter", "num_timesteps must be between 1 and 100.")
        if not 1.0 <= guidance_scale <= 10.0:
            raise TryOnError("invalid_parameter", "guidance_scale must be between 1.0 and 10.0.")

        person_bytes = await person.read()
        garment_bytes = await garment.read()

        acquired = gpu_lock.acquire(blocking=False)
        if not acquired:
            acquired = await run_in_threadpool(gpu_lock.acquire, True, settings.max_queue_wait_s)
        if not acquired:
            raise TryOnError(
                "busy",
                "Another try-on is running and the queue is full.",
                status_code=503,
                hint="Try again in a few seconds.",
            )

        try:
            payload = await run_in_threadpool(
                _work,
                person_bytes,
                garment_bytes,
                category,
                garment_photo_type,
                seed,
                num_timesteps,
                guidance_scale,
            )
        finally:
            gpu_lock.release()

        return JSONResponse(payload)

    return app
