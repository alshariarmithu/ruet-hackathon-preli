"""Uvicorn server entrypoint for Night Watch."""

from __future__ import annotations

import os

import uvicorn

from night_watch.app import app


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    # Single worker is intentional so per-session in-memory state is never split across processes.
    uvicorn.run(app, host=host, port=port, workers=1)


if __name__ == "__main__":
    main()
