"""Command line: one try-on from two files, no server.

    python -m tryon.inference --person data/human/person.webp \
        --garment data/garments/shirt.jpg --out out.png

It runs exactly what the API runs: the same gates, the same model, the same
score. Useful for checking the install before starting the server.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from .config import default_settings
from .engine import FashnEngine
from .errors import TryOnError
from .gates import build_gates, validate_request
from .image_utils import letterbox, load_image, save_image
from .scoring import body_preservation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one virtual try-on.")
    parser.add_argument("--person", required=True, help="photo of the person")
    parser.add_argument("--garment", required=True, help="photo of the garment")
    parser.add_argument("--out", default="out.png", help="where to write the result")
    parser.add_argument("--category", default="auto", choices=["auto", "tops", "bottoms", "one-pieces"])
    parser.add_argument("--garment-photo-type", default="auto", choices=["auto", "model", "flat-lay"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30, help="20 fast, 30 balanced, 50 quality")
    parser.add_argument("--guidance", type=float, default=1.5)
    parser.add_argument("--weights-dir", default=None, help="defaults to TRYON_WEIGHTS_DIR or ./weights")
    args = parser.parse_args(argv)

    settings = default_settings()
    if args.weights_dir:
        settings = type(settings)(**{**settings.__dict__, "weights_dir": Path(args.weights_dir)})

    try:
        person = load_image(args.person)
        garment = load_image(args.garment)

        checked = validate_request(
            person,
            garment,
            category=args.category,
            garment_photo_type=args.garment_photo_type,
            gates=build_gates(settings),
            settings=settings,
        )
        print(f"category: {checked.category} ({checked.category_confidence:.0%} confident)")
        print(f"garment photo: {checked.garment_photo_type}")

        engine = FashnEngine(settings)
        result = engine.run(
            checked.person,
            checked.garment,
            category=checked.category,
            garment_photo_type=checked.garment_photo_type,
            seed=args.seed,
            num_timesteps=args.steps,
            guidance_scale=args.guidance,
        )

        canvas = letterbox(checked.person, settings.output_size)
        score = body_preservation(canvas, result.image, result.labels, checked.category)

        save_image(result.image, args.out)
        save_image(canvas, str(Path(args.out).with_name("before_" + Path(args.out).name)))

        print(f"inference: {result.seconds:.1f} s on {result.device} ({result.dtype})")
        if result.vram_peak_mb:
            print(f"peak VRAM: {result.vram_peak_mb:.0f} MB")
        print(f"body preservation: {score['score']}/100 ({score['verdict']})")
        print(json.dumps(score["regions"], indent=2))
        print(f"wrote {args.out} and before_{Path(args.out).name}")
        return 0

    except TryOnError as exc:
        print(f"refused: {exc.message}", file=sys.stderr)
        if exc.hint:
            print(f"hint: {exc.hint}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
