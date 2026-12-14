"""The one exception type the service raises for a request it refuses."""

from __future__ import annotations

from typing import Any


class TryOnError(Exception):
    """A request the service refuses, carrying a reason a person can read.

    ``code`` is stable and machine readable; ``message`` is what the user
    sees. Nothing in the API ever turns one of these into a stack trace.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 422,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.hint = hint
        self.details = details or {}

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            body["hint"] = self.hint
        if self.details:
            body["details"] = self.details
        return {"error": body}

    def __str__(self) -> str:  # keeps logs readable
        return f"{self.code}: {self.message}"
