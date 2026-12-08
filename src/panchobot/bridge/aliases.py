"""Mapeo local seguro de JIDs de WhatsApp a alias anonimizados (fuera de Git)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from panchobot.ingestion.anonymizer import (
    EMAIL_RE,
    LONG_NUMERIC_ID_RE,
    PHONE_RE,
    URL_RE,
    WHATSAPP_NUM_MENTION_RE,
)


class JidAliasMapper:
    """Asigna alias estables (Persona_WA_001...) a JIDs reales sin enviarlos a LLMs externos."""

    def __init__(self, map_path: Path) -> None:
        self.map_path = map_path
        self._jid_to_alias: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self.map_path.exists():
            data = json.loads(self.map_path.read_text(encoding="utf-8"))
            self._jid_to_alias = {str(k): str(v) for k, v in data.items()}

    def _save(self) -> None:
        self.map_path.parent.mkdir(parents=True, exist_ok=True)
        self.map_path.write_text(
            json.dumps(self._jid_to_alias, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def get_alias(self, jid: str) -> str:
        clean = jid.strip().lower()
        if not clean:
            return "Persona_WA_000"
        if clean in self._jid_to_alias:
            return self._jid_to_alias[clean]
        next_num = len(self._jid_to_alias) + 1
        alias = f"Persona_WA_{next_num:03d}"
        self._jid_to_alias[clean] = alias
        self._save()
        return alias

    @staticmethod
    def sanitize_incoming_text(text: str) -> str:
        """Limpia PII (teléfonos, emails, @números, CBU) antes de enviar texto al LLM."""
        if not text:
            return ""
        # Preservar URLs únicamente si el mensaje es un comando !musica
        stripped = text.strip()
        if stripped.lower().startswith(("!musica ", "!música ")):
            return stripped

        out = URL_RE.sub("[URL]", stripped)
        out = EMAIL_RE.sub("[EMAIL]", out)
        out = WHATSAPP_NUM_MENTION_RE.sub("@Persona", out)
        out = LONG_NUMERIC_ID_RE.sub("[DATO_SENSIBLE]", out)
        out = PHONE_RE.sub(
            lambda m: "[TELEFONO]" if len(re.sub(r"\D", "", m.group(0))) >= 8 else m.group(0),
            out,
        )
        return out
