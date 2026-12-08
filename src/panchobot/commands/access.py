"""Control de acceso (RBAC de 3 contextos), sincronización de admins y rate-limiting."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from panchobot.config import Settings

ChatType = Literal["private", "admin_group", "general_group"]


@dataclass(frozen=True)
class AccessDecision:
    """Resultado de evaluar permisos y rate-limiting antes de invocar cualquier LLM."""

    allowed: bool
    reason: str
    is_admin: bool
    notify_phrase_category: Literal["permission_denied", "cooldown_active"] | None = None


class AccessController:
    """Centraliza permisos por contexto, admins sincronizados, silencio y cooldowns."""

    def __init__(
        self,
        settings: Settings,
        db_path: Path | None = None,
        clock: callable = time.monotonic,
    ) -> None:
        self.settings = settings
        self.db_path = db_path or (settings.store_dir / "memory.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._cooldowns: dict[tuple[str, str], float] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS synced_admins (
                    jid TEXT PRIMARY KEY,
                    synced_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _norm_jid(jid: str) -> str:
        return jid.strip().lower()

    def sync_admin_members(self, member_jids: Iterable[str]) -> tuple[int, int]:
        """Reemplaza la lista cacheada de miembros del Grupo Admin en SQLite."""
        cleaned = sorted({self._norm_jid(j) for j in member_jids if j.strip()})
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM synced_admins")
            conn.executemany(
                "INSERT INTO synced_admins (jid, synced_at) VALUES (?, ?)",
                [(jid, now_iso) for jid in cleaned],
            )
        return len(cleaned), len(self.list_all_admins())

    def list_synced_admins(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT jid FROM synced_admins ORDER BY jid ASC").fetchall()
        return [str(r["jid"]) for r in rows]

    def list_all_admins(self) -> set[str]:
        admins = set(self.list_synced_admins())
        owner = self._norm_jid(self.settings.owner_jid)
        if owner:
            admins.add(owner)
        return admins

    def is_admin(self, sender_jid: str = "", explicit_is_admin: bool = False) -> bool:
        if explicit_is_admin:
            return True
        norm = self._norm_jid(sender_jid)
        if not norm:
            return False
        return norm in self.list_all_admins()

    def is_general_silenced(self) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM bot_state WHERE key = 'general_silenced'"
            ).fetchone()
        return bool(row and str(row["value"]) == "1")

    def set_general_silenced(self, silenced: bool) -> bool:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bot_state (key, value) VALUES ('general_silenced', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                ("1" if silenced else "0",),
            )
        return silenced

    def resolve_chat_type(self, chat_id: str, declared: ChatType) -> ChatType:
        """Respeta los IDs de Grupo Admin / Grupo General configurados en Settings si coinciden."""
        cid = self._norm_jid(chat_id)
        if self.settings.admin_group_id and cid == self._norm_jid(self.settings.admin_group_id):
            return "admin_group"
        if self.settings.general_group_id and cid == self._norm_jid(
            self.settings.general_group_id
        ):
            return "general_group"
        return declared

    def check_cooldown(self, chat_id: str, sender_key: str) -> bool:
        """Devuelve True si el usuario puede hablar (actualizando timestamp); False en cooldown."""
        cd = self.settings.non_admin_cooldown_seconds
        if cd <= 0:
            return True
        key = (chat_id, sender_key)
        now = float(self._clock())
        last = self._cooldowns.get(key)
        if last is not None and (now - last) < cd:
            return False
        self._cooldowns[key] = now
        return True

    def check_chat_reply_allowed(
        self,
        *,
        chat_id: str,
        chat_type: ChatType,
        sender_jid: str = "",
        sender_alias: str = "",
        is_mentioned: bool = True,
        explicit_is_admin: bool = False,
    ) -> AccessDecision:
        """Aplica la política de 3 contextos antes de gastar tokens en el agente."""
        resolved_type = self.resolve_chat_type(chat_id, chat_type)
        admin = self.is_admin(sender_jid=sender_jid, explicit_is_admin=explicit_is_admin)

        # 1. Chat privado (1 a 1): SOLO administradores (0 tokens para el resto)
        if resolved_type == "private":
            if not admin:
                return AccessDecision(
                    allowed=False,
                    reason="private_non_admin_ignored",
                    is_admin=False,
                    notify_phrase_category=None,
                )
            return AccessDecision(allowed=True, reason="ok", is_admin=True)

        # 2. Grupo de administradores: acceso total (opcionalmente requiere mención en chat)
        if resolved_type == "admin_group":
            if self.settings.group_require_mention and not is_mentioned:
                return AccessDecision(
                    allowed=False,
                    reason="not_mentioned",
                    is_admin=True,
                    notify_phrase_category=None,
                )
            return AccessDecision(allowed=True, reason="ok", is_admin=True)

        # 3. Grupo general
        if self.is_general_silenced() and not admin:
            return AccessDecision(
                allowed=False,
                reason="general_silenced",
                is_admin=False,
                notify_phrase_category=None,
            )

        if admin:
            if self.settings.group_require_mention and not is_mentioned:
                return AccessDecision(
                    allowed=False,
                    reason="not_mentioned",
                    is_admin=True,
                    notify_phrase_category=None,
                )
            return AccessDecision(allowed=True, reason="ok", is_admin=True)

        # No-admin en grupo general: solo con mención/respuesta + rate-limit
        if not is_mentioned:
            return AccessDecision(
                allowed=False,
                reason="not_mentioned",
                is_admin=False,
                notify_phrase_category=None,
            )

        rate_key = self._norm_jid(sender_jid) or sender_alias.strip().lower() or "anon"
        if not self.check_cooldown(chat_id, rate_key):
            return AccessDecision(
                allowed=False,
                reason="cooldown",
                is_admin=False,
                notify_phrase_category="cooldown_active",
            )

        return AccessDecision(allowed=True, reason="ok", is_admin=False)
