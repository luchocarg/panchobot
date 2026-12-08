"""Helpers reutilizables para renderizado nativo de stickers .webp (estáticos y animados)."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path


def webp_to_data_uri(path: Path) -> str | None:
    """Convierte un archivo .webp local a data URI base64 preservando animaciones."""
    if not path.exists() or not path.is_file():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/webp;base64,{encoded}"


def render_sticker_html(path: Path, alt_text: str = "sticker", size_px: int = 160) -> str:
    """Devuelve HTML <img> listo para st.markdown(..., unsafe_allow_html=True)."""
    uri = webp_to_data_uri(path)
    if uri is None:
        return f"<em>[Sticker no encontrado: {escape(path.name)}]</em>"
    safe_alt = escape(alt_text)
    return (
        f'<img src="{uri}" alt="{safe_alt}" '
        f'style="max-width:{size_px}px;max-height:{size_px}px;'
        f'border-radius:12px;display:block;margin-top:6px;" />'
    )
