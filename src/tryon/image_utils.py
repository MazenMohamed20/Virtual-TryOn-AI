
from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIZE_MB = 20


def load_image(image_path: str | Path) -> Image.Image:
    """Load and validate an image for the virtual try-on pipeline."""

    path = Path(image_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format: {path.suffix}"
        )

    size_mb = path.stat().st_size / (1024 * 1024)

    if size_mb > MAX_IMAGE_SIZE_MB:
        raise ValueError(
            f"Image exceeds {MAX_IMAGE_SIZE_MB} MB."
        )

    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            image.load()
            return image.convert("RGB")

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            f"Could not read image: {path}"
        ) from exc


def prepare_image(
    image_path: str | Path,
    target_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Prepare an RGB image without distorting its proportions."""

    image = load_image(image_path)

    if target_size is not None:
        image.thumbnail(
            target_size,
            Image.Resampling.LANCZOS,
        )

    return image


def save_image(
    image: Image.Image,
    output_path: str | Path,
) -> Path:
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
