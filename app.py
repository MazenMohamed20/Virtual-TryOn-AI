"""Entry point.

    python app.py                      # http://127.0.0.1:8000
    uvicorn app:app --port 8000        # same thing, with uvicorn's options

The FastAPI application itself is built in src/tryon/service.py; this file
only puts src/ on the path and runs it.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tryon.service import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
