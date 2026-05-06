"""
Backend server launcher.

Starts the FastAPI backend with optional Gemini integration.

Usage:
    # Basic (no GenAI)
    python -m src.backend.server

    # With Gemini
    GEMINI_API_KEY=your-key python -m src.backend.server

    # Custom port
    python -m src.backend.server --port 8080
"""

from __future__ import annotations

import argparse
import logging
import os

import uvicorn

from src.backend.app import create_app
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DMS Backend Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(level=args.log_level)

    # ── GenAI Provider ─────────────────────────────────────
    genai_provider = None
    api_key = os.environ.get("GEMINI_API_KEY")

    if api_key:
        try:
            from src.backend.summarizer.gemini_provider import GeminiProvider

            genai_provider = GeminiProvider(api_key=api_key)
            logger.info("[Server] Gemini GenAI provider enabled")
        except Exception as e:
            logger.warning(f"[Server] Gemini init failed: {e}")
    else:
        logger.info(
            "[Server] No GEMINI_API_KEY set. "
            "GenAI endpoint will return placeholder responses."
        )

    # ── Create App ─────────────────────────────────────────
    app = create_app(genai_provider=genai_provider)

    # ── Serve Dashboard ────────────────────────────────────
    from fastapi.staticfiles import StaticFiles

    app.mount(
        "/dashboard",
        StaticFiles(directory="dashboard", html=True),
        name="dashboard",
    )
    logger.info(
        f"[Server] Dashboard at http://localhost:{args.port}/dashboard"
    )

    # ── Run ────────────────────────────────────────────────
    logger.info(f"[Server] Starting on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
