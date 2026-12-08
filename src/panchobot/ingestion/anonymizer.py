"""Anonimizador determinista local para eliminar nombres de terceros y PII antes de usar APIs."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from panchobot.ingestion.models import ChatMessage

TARGET_CANONICAL_ALIAS = "Target"

# Regex de PII en el cuerpo de los mensajes
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b(?:wa\.me|chat\.whatsapp\.com|t\.me|meet\.google\.com|docs\.google\.com|drive\.google\.com)/\S+)",
    re.IGNORECASE,
)
# Teléfonos internacionales o locales con separadores (mínimo 8 dígitos reales)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{4}(?!\w)"
)
# Menciones numéricas de WhatsApp tipo @5491155550199
WHATSAPP_NUM_MENTION_RE = re.compile(r"@\d{7,16}\b")
# Secuencias largas numéricas tipo CBU/CVU/tarjetas (16 a 22 dígitos)
LONG_NUMERIC_ID_RE = re.compile(r"\b\d{16,22}\b")


def _index_to_letters(index: int) -> str:
    """Convierte 0 -> A, 25 -> Z, 26 -> AA, etc."""
    result: list[str] = []
    n = index
    while True:
        n, rem = divmod(n, 26)
        result.append(chr(ord("A") + rem))
        if n == 0:
            break
        n -= 1
    return "".join(reversed(result))


class ChatAnonymizer:
    """Reemplaza nombres de terceros por Persona_A, Persona_B... y limpia PII en texto."""

    def __init__(
        self,
        target_names: Sequence[str],
        existing_alias_map: dict[str, str] | None = None,
        target_alias: str = TARGET_CANONICAL_ALIAS,
    ) -> None:
        self.target_alias = target_alias
        self._target_keys = {name.strip().casefold() for name in target_names if name.strip()}
        self._alias_map: dict[str, str] = {}
        self._next_index = 0

        if existing_alias_map:
            for orig, alias in existing_alias_map.items():
                self._alias_map[orig] = alias
                if alias.startswith("Persona_"):
                    self._next_index += 1

        self._name_replacer: re.Pattern[str] | None = None
        self._lookup_ci: dict[str, str] = {}

    @property
    def alias_map(self) -> dict[str, str]:
        return dict(self._alias_map)

    def get_or_create_alias(self, sender: str) -> str:
        """Devuelve el alias determinista para un remitente."""
        clean_sender = sender.strip()
        if clean_sender.casefold() in self._target_keys:
            return self.target_alias

        if clean_sender in self._alias_map:
            return self._alias_map[clean_sender]

        # Buscar coincidencia case-insensitive ya registrada
        for existing_name, existing_alias in self._alias_map.items():
            if existing_name.casefold() == clean_sender.casefold():
                self._alias_map[clean_sender] = existing_alias
                return existing_alias

        # Asignar siguiente Persona_X disponible
        used = set(self._alias_map.values())
        while True:
            candidate = f"Persona_{_index_to_letters(self._next_index)}"
            self._next_index += 1
            if candidate not in used:
                self._alias_map[clean_sender] = candidate
                self._name_replacer = None
                return candidate

    def register_senders(self, senders: Iterable[str]) -> None:
        """Registra remitentes en orden determinista para construir el reemplazador de texto."""
        for sender in sorted({s.strip() for s in senders if s.strip()}, key=str.casefold):
            self.get_or_create_alias(sender)
        self._rebuild_name_replacer()

    def _rebuild_name_replacer(self) -> None:
        """Compila regex para reemplazar nombres de terceros y @menciones dentro de mensajes."""
        tokens: dict[str, str] = {}
        for orig_name, alias in self._alias_map.items():
            stripped = orig_name.strip()
            # Evitar reemplazar teléfonos aquí (lo hace PHONE_RE) o strings muy cortos (<3 chars)
            if len(stripped) >= 3 and not re.fullmatch(r"[\d\s+\-().]+", stripped):
                tokens[stripped.casefold()] = alias
                # También detectar primer nombre si tiene >=4 letras alfabéticas y no es ambiguo
                first_word = stripped.split()[0]
                if (
                    len(first_word) >= 4
                    and first_word.isalpha()
                    and first_word.casefold() not in self._target_keys
                    and first_word.casefold() not in tokens
                ):
                    tokens[first_word.casefold()] = alias

        if not tokens:
            self._name_replacer = None
            self._lookup_ci = {}
            return

        # Ordenar de más largo a más corto para que coincida el nombre completo antes del parcial
        escaped = [re.escape(tok) for tok in sorted(tokens.keys(), key=len, reverse=True)]
        self._lookup_ci = tokens
        self._name_replacer = re.compile(
            r"(?<!\w)@?(?:" + "|".join(escaped) + r")(?!\w)",
            re.IGNORECASE,
        )

    def sanitize_text(self, text: str) -> str:
        """Limpia URLs, emails, teléfonos, IDs largos y menciones de terceros."""
        if not text:
            return ""

        sanitized = URL_RE.sub("[URL]", text)
        sanitized = EMAIL_RE.sub("[EMAIL]", sanitized)
        sanitized = WHATSAPP_NUM_MENTION_RE.sub("@Persona", sanitized)
        sanitized = LONG_NUMERIC_ID_RE.sub("[DATO_SENSIBLE]", sanitized)
        sanitized = PHONE_RE.sub(self._replace_phone_if_valid, sanitized)

        if self._name_replacer is not None:
            sanitized = self._name_replacer.sub(self._replace_name_match, sanitized)

        return sanitized

    @staticmethod
    def _replace_phone_if_valid(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        # Evitar falsos positivos con años o números cortos (exigir >= 8 dígitos)
        if len(digits) >= 8:
            return "[TELEFONO]"
        return raw

    def _replace_name_match(self, match: re.Match[str]) -> str:
        token = match.group(0)
        prefix = "@" if token.startswith("@") else ""
        key = token.lstrip("@").casefold()
        alias = self._lookup_ci.get(key)
        if alias:
            return f"{prefix}{alias}"
        return token

    def anonymize_messages(self, messages: Sequence[ChatMessage]) -> list[ChatMessage]:
        """Anonimiza una secuencia de ChatMessage sin mutar los originales."""
        self.register_senders(msg.sender for msg in messages)
        result: list[ChatMessage] = []
        for msg in messages:
            alias = self.get_or_create_alias(msg.sender)
            is_target = alias == self.target_alias
            result.append(
                msg.model_copy(
                    update={
                        "sender": alias,
                        "is_target": is_target,
                        "text": self.sanitize_text(msg.text),
                    }
                )
            )
        return result

    def save_alias_map(self, path: Path) -> None:
        """Guarda el mapeo privado local (siempre dentro de data/, ignorado por Git)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self._alias_map, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load_alias_map(cls, path: Path) -> dict[str, str]:
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()}
