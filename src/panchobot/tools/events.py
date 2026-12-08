"""Almacén SQLite de eventos, recordatorios y bandeja de salida (outbox) proactiva."""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

ScheduledKind = Literal["event", "reminder"]

RELATIVE_TIME_RE = re.compile(
    r"^en\s+(\d+)\s*(m|min|mins|minutos?|h|hs|horas?|d|d[ií]as?)\b\s*(.*)$",
    re.IGNORECASE,
)
ABSOLUTE_DT_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})(?:[T\s]+(\d{1,2}:\d{2}))?\s+(.+)$"
)
DMY_DT_RE = re.compile(
    r"^(\d{1,2}/\d{1,2}(?:/\d{2,4})?)(?:\s+(\d{1,2}:\d{2}))?\s+(.+)$"
)


class ScheduledItem(BaseModel):
    """Evento o recordatorio persistido en SQLite."""

    item_id: int
    kind: ScheduledKind
    target_chat_id: str
    created_by_jid: str
    title: str
    scheduled_at: datetime
    status: Literal["pending", "fired", "cancelled"] = "pending"
    created_at: datetime


class OutboxMessage(BaseModel):
    """Mensaje proactivo listo para ser entregado por el puente de WhatsApp."""

    outbox_id: int
    target_chat_id: str
    kind: str
    text: str | None = None
    sticker_id: str | None = None
    sticker_url: str | None = None
    created_at: datetime
    delivered: bool = False


def parse_schedule_expression(
    raw_args: str,
    now: datetime | None = None,
) -> tuple[datetime, str]:
    """Parsea 'en 30m texto', 'en 2h texto', 'YYYY-MM-DD HH:MM texto' o 'DD/MM HH:MM texto'."""
    ref = now or datetime.now(UTC)
    text = raw_args.strip()

    m_rel = RELATIVE_TIME_RE.match(text)
    if m_rel:
        amount = int(m_rel.group(1))
        unit = m_rel.group(2).lower()
        title = m_rel.group(3).strip()
        if not title:
            raise ValueError("Falta el texto del recordatorio/evento.")
        if unit.startswith("m"):
            target = ref + timedelta(minutes=amount)
        elif unit.startswith("h"):
            target = ref + timedelta(hours=amount)
        else:
            target = ref + timedelta(days=amount)
        return target, title

    m_abs = ABSOLUTE_DT_RE.match(text)
    if m_abs:
        date_part = m_abs.group(1)
        time_part = m_abs.group(2) or "09:00"
        title = m_abs.group(3).strip()
        dt = datetime.fromisoformat(f"{date_part}T{time_part}:00")
        if ref.tzinfo is not None:
            dt = dt.replace(tzinfo=ref.tzinfo)
        return dt, title

    m_dmy = DMY_DT_RE.match(text)
    if m_dmy:
        date_part = m_dmy.group(1)
        time_part = m_dmy.group(2) or "09:00"
        title = m_dmy.group(3).strip()
        parts = [int(x) for x in date_part.split("/")]
        day, month = parts[0], parts[1]
        year = parts[2] if len(parts) == 3 else ref.year
        if year < 100:
            year += 2000
        hour, minute = (int(x) for x in time_part.split(":"))
        dt = datetime(year, month, day, hour, minute, tzinfo=ref.tzinfo)
        return dt, title

    raise ValueError(
        "Formato inválido. Usá 'en 30m <texto>', 'en 2h <texto>' o 'YYYY-MM-DD HH:MM <texto>'."
    )


class EventReminderStore:
    """Persiste eventos, recordatorios y mensajes salientes proactivos en SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scheduled_items (
                    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    target_chat_id TEXT NOT NULL,
                    created_by_jid TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    scheduled_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_scheduled_status_time
                    ON scheduled_items (status, scheduled_at);

                CREATE TABLE IF NOT EXISTS outbound_outbox (
                    outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_chat_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT,
                    sticker_id TEXT,
                    sticker_url TEXT,
                    created_at TEXT NOT NULL,
                    delivered INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_outbox_delivered
                    ON outbound_outbox (delivered, outbox_id);
                """
            )

    def create_item(
        self,
        *,
        kind: ScheduledKind,
        target_chat_id: str,
        title: str,
        scheduled_at: datetime,
        created_by_jid: str = "",
        now: datetime | None = None,
    ) -> ScheduledItem:
        created = now or datetime.now(UTC)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scheduled_items (
                    kind, target_chat_id, created_by_jid, title, scheduled_at, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    kind,
                    target_chat_id,
                    created_by_jid,
                    title.strip(),
                    scheduled_at.isoformat(),
                    created.isoformat(),
                ),
            )
            item_id = int(cur.lastrowid or 0)
        return ScheduledItem(
            item_id=item_id,
            kind=kind,
            target_chat_id=target_chat_id,
            created_by_jid=created_by_jid,
            title=title.strip(),
            scheduled_at=scheduled_at,
            status="pending",
            created_at=created,
        )

    def list_upcoming(
        self,
        target_chat_id: str | None = None,
        kind: ScheduledKind | None = None,
        limit: int = 20,
    ) -> list[ScheduledItem]:
        clauses = ["status = 'pending'"]
        params: list[object] = []
        if target_chat_id:
            clauses.append("target_chat_id = ?")
            params.append(target_chat_id)
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        params.append(limit)
        sql = (
            "SELECT * FROM scheduled_items WHERE "
            + " AND ".join(clauses)
            + " ORDER BY scheduled_at ASC LIMIT ?"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_item(r) for r in rows]

    def cancel_item(self, item_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE scheduled_items SET status = 'cancelled' "
                "WHERE item_id = ? AND status = 'pending'",
                (item_id,),
            )
            return cur.rowcount > 0

    def pop_due_items(self, now: datetime | None = None) -> list[ScheduledItem]:
        ref = now or datetime.now(UTC)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM scheduled_items
                WHERE status = 'pending' AND scheduled_at <= ?
                ORDER BY scheduled_at ASC
                """,
                (ref.isoformat(),),
            ).fetchall()
            items = [self._row_to_item(r) for r in rows]
            if items:
                conn.executemany(
                    "UPDATE scheduled_items SET status = 'fired' WHERE item_id = ?",
                    [(it.item_id,) for it in items],
                )
        return items

    def enqueue_outbox(
        self,
        *,
        target_chat_id: str,
        kind: str,
        text: str | None = None,
        sticker_id: str | None = None,
        sticker_url: str | None = None,
        now: datetime | None = None,
    ) -> OutboxMessage:
        ts = now or datetime.now(UTC)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO outbound_outbox (
                    target_chat_id, kind, text, sticker_id, sticker_url, created_at, delivered
                )
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (target_chat_id, kind, text, sticker_id, sticker_url, ts.isoformat()),
            )
            oid = int(cur.lastrowid or 0)
        return OutboxMessage(
            outbox_id=oid,
            target_chat_id=target_chat_id,
            kind=kind,
            text=text,
            sticker_id=sticker_id,
            sticker_url=sticker_url,
            created_at=ts,
            delivered=False,
        )

    def list_pending_outbox(self, limit: int = 50) -> list[OutboxMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM outbound_outbox
                WHERE delivered = 0
                ORDER BY outbox_id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            OutboxMessage(
                outbox_id=int(r["outbox_id"]),
                target_chat_id=str(r["target_chat_id"]),
                kind=str(r["kind"]),
                text=r["text"],
                sticker_id=r["sticker_id"],
                sticker_url=r["sticker_url"],
                created_at=datetime.fromisoformat(str(r["created_at"])),
                delivered=bool(r["delivered"]),
            )
            for r in rows
        ]

    def ack_outbox(self, outbox_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE outbound_outbox SET delivered = 1 WHERE outbox_id = ?",
                (outbox_id,),
            )
            return cur.rowcount > 0

    @staticmethod
    def _row_to_item(r: sqlite3.Row) -> ScheduledItem:
        return ScheduledItem(
            item_id=int(r["item_id"]),
            kind=r["kind"],
            target_chat_id=str(r["target_chat_id"]),
            created_by_jid=str(r["created_by_jid"]),
            title=str(r["title"]),
            scheduled_at=datetime.fromisoformat(str(r["scheduled_at"])),
            status=r["status"],
            created_at=datetime.fromisoformat(str(r["created_at"])),
        )
