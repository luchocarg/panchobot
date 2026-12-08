"""Utilidades deterministas de grupo a 0 tokens (!sorteo, !elegir, cuentas regresivas)."""

from __future__ import annotations

import random
import re
from datetime import datetime


def parse_options(raw_args: str) -> list[str]:
    """Separa opciones por '|', ';' o ',' (o espacios si no hay separadores)."""
    text = raw_args.strip()
    if not text:
        return []
    if "|" in text:
        parts = text.split("|")
    elif ";" in text:
        parts = text.split(";")
    elif "," in text:
        parts = text.split(",")
    else:
        parts = re.split(r"\s+", text)
    return [p.strip() for p in parts if p.strip()]


def pick_random_option(raw_args: str, rng: random.Random | None = None) -> tuple[str, list[str]]:
    """Elige una opción al azar entre al menos 2 candidatos."""
    options = parse_options(raw_args)
    if len(options) < 2:
        raise ValueError(
            "Pasá al menos 2 opciones separadas por '|' o ',' (ej. !elegir pizza | sushi)."
        )
    chooser = rng or random.Random()
    return chooser.choice(options), options


def format_countdown(target_dt: datetime, now: datetime) -> str:
    """Formatea cuánto falta para un evento/recordatorio en español natural."""
    delta_sec = int((target_dt - now).total_seconds())
    if delta_sec <= 0:
        return "ahora mismo"
    days, rem = divmod(delta_sec, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = max(1, rem // 60)

    parts: list[str] = []
    if days > 0:
        parts.append(f"{days} día{'s' if days != 1 else ''}")
    if hours > 0:
        parts.append(f"{hours} hora{'s' if hours != 1 else ''}")
    if days == 0 and minutes > 0:
        parts.append(f"{minutes} min")
    return " y ".join(parts[:2]) if parts else "menos de 1 min"
