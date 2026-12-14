"""Image loading, validation and geometry for the try-on service.

Everything that touches pixels on the way in or out lives here, so the
service layer only deals in PIL images and small value objects.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import TryOnError

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIZE_MB = 20


def load_image(image_path: str | Path) -> Image.Image:
    """Load and validate an image from disk."""

    path = Path(image_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported image format: {path.suffix}")

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_IMAGE_SIZE_MB:
        raise ValueError(f"Image exceeds {MAX_IMAGE_SIZE_MB} MB.")

    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            image.load()
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not read image: {path}") from exc


def prepare_image(image_path: str | Path, target_size: tuple[int, int] | None = None) -> Image.Image:
    """Prepare an RGB image without distorting its proportions."""

    image = load_image(image_path)
    if target_size is not None:
        image.thumbnail(target_size, Image.Resampling.LANCZOS)
    return image


def save_image(image: Image.Image, output_path: str | Path) -> Path:
    """Save a processed image as JPEG or PNG."""

    path = Path(output_path)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Output must be JPG, JPEG, or PNG.")

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".png":
        image.save(path, format="PNG")
    else:
        image.save(path, format="JPEG", quality=95)
    return path


def decode_upload(data: bytes, *, field: str, settings) -> Image.Image:
    """Turn an uploaded file into a validated RGB image, or refuse it.

    The reason for a refusal is always one a person can act on: wrong type,
    too big, too small, corrupt.
    """

    if not data:
        raise TryOnError(
            "empty_upload",
            f"The {field} image is empty.",
            hint="Pick a photo and upload it again.",
        )

    limit = settings.max_upload_mb * 1024 * 1024
    if len(data) > limit:
        raise TryOnError(
            "upload_too_large",
            f"The {field} image is {len(data) / (1024 * 1024):.1f} MB, over the {settings.max_upload_mb} MB limit.",
            hint="Send a smaller file, or resize the photo before uploading.",
            details={"bytes": len(data), "limit_mb": settings.max_upload_mb},
        )

    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise TryOnError(
            "not_an_image",
            f"The {field} file is not an image this service can read.",
            hint="Use a JPEG, PNG or WebP photo.",
        ) from exc

    width, height = image.size
    if min(width, height) < settings.min_side_px:
        raise TryOnError(
            "image_too_small",
            f"The {field} image is {width}x{height}, smaller than the {settings.min_side_px} px minimum side.",
            hint="Use a larger photo.",
            details={"width": width, "height": height},
        )

    if max(width, height) > settings.max_side_px:
        image.thumbnail((settings.max_side_px, settings.max_side_px), Image.Resampling.LANCZOS)

    return image


def letterbox(image: Image.Image, size: tuple[int, int], fill: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Fit an image into ``size`` without distortion, padding the rest.

    The try-on model works on a fixed canvas, so the person photo is placed
    on that canvas here. Doing it in one place means the person photo and
    the result share pixel geometry, which is what makes the
    body-preservation score comparable pixel for pixel.
    """

    target_w, target_h = size
    scale = min(target_w / image.width, target_h / image.height)
    new_w = max(1, round(image.width * scale))
    new_h = max(1, round(image.height * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_w, target_h), fill)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def encode_png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
