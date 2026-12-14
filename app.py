"""Entry point.

    python app.py                              # http://127.0.0.1:8000, just you
    python app.py --host 0.0.0.0               # reachable from your network
    uvicorn app:app --port 8000                # same thing, with uvicorn's options

The FastAPI application itself is built in src/tryon/service.py; this file only
parses the two flags, puts src/ on the path and runs it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tryon.service import create_app  # noqa: E402

app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the virtual try-on service.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="127.0.0.1 keeps it on this machine; 0.0.0.0 lets your network reach it",
    )
    parser.add_argument("--port", type=int, default=8000, help="default 8000")
    parser.add_argument("--reload", action="store_true", help="restart on file changes, for development")
    args = parser.parse_args(argv)

    if args.host == "0.0.0.0":
        print("Listening on every interface. Anyone who can reach this port can use it.")
        print("Set TRYON_API_TOKEN before exposing it beyond a network you trust.")

    import uvicorn

    uvicorn.run("app:app" if args.reload else app, host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
