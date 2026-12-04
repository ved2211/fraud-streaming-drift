"""Dependency-free WSGI entrypoint for Vercel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def app(environ: dict, start_response: Callable) -> Iterable[bytes]:
    path = environ.get("PATH_INFO", "/")

    if path == "/health":
        body = json.dumps({"status": "ok"}).encode("utf-8")
        status = "200 OK"
        content_type = "application/json"
    elif path == "/api/artifacts":
        available = []
        for directory in (
            PROJECT_ROOT / "data" / "logs",
            PROJECT_ROOT / "data" / "processed",
        ):
            if directory.is_dir():
                available.extend(
                    str(path.relative_to(PROJECT_ROOT))
                    for path in directory.rglob("*")
                    if path.is_file()
                )
        body = json.dumps({"artifacts": sorted(available)}).encode("utf-8")
        status = "200 OK"
        content_type = "application/json"
    else:
        body = b"""
        <!doctype html>
        <html lang="en">
          <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Fraud Streaming Drift</title>
          </head>
          <body>
            <h1>Fraud Streaming Drift</h1>
            <p>The Streamlit dashboard is available through its standalone server process.</p>
            <p><a href="/health">Health</a> | <a href="/api/artifacts">Artifacts</a></p>
          </body>
        </html>
        """
        status = "200 OK"
        content_type = "text/html; charset=utf-8"

    start_response(status, [("Content-Type", content_type), ("Content-Length", str(len(body)))])
    return [body]
