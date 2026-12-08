"""Punto de entrada CLI para levantar el servidor FastAPI con Uvicorn."""

from __future__ import annotations

import logging

import uvicorn

from panchobot.config import get_settings


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:     %(name)s - %(message)s",
    )
    settings = get_settings()
    uvicorn.run(
        "panchobot.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
