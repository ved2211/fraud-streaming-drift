"""Vercel serverless entrypoint for project status and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI(title="Fraud Streaming Drift")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@app.get("/", response_class=HTMLResponse)
def dashboard_status() -> str:
    return """
    <!doctype html>
    <html lang="en">
      <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Fraud Streaming Drift</title>
        <style>
          body { font-family: sans-serif; max-width: 760px; margin: 48px auto; padding: 0 20px; }
          code { background: #f1f1f1; padding: 2px 5px; }
        </style>
      </head>
      <body>
        <h1>Fraud Streaming Drift</h1>
        <p>The Streamlit dashboard is available through its standalone server process.</p>
        <pre><code>make dashboard</code></pre>
        <p><a href="/health">Health</a> | <a href="/api/artifacts">Artifacts</a></p>
      </body>
    </html>
    """


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/artifacts")
def artifacts() -> dict[str, object]:
    log_dir = PROJECT_ROOT / "data" / "logs"
    processed_dir = PROJECT_ROOT / "data" / "processed"

    available = []
    for directory in (log_dir, processed_dir):
        if directory.is_dir():
            available.extend(str(path.relative_to(PROJECT_ROOT)) for path in directory.rglob("*") if path.is_file())

    return {"artifacts": sorted(available)}
