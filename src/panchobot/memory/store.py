"""Almacén local persistente en SQLite para historial, hechos a largo plazo y tokens."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from panchobot.memory.models import HistoryMessage, MemoryFact, UsageStats

TOKEN_RE = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9]{3,}")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _serialize_vector(vec: Sequence[float] | np.ndarray | None) -> bytes | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.tobytes()


def _deserialize_vector(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def _keyword_overlap(query: str, target: str) -> float:
    q_tokens = {t.lower() for t in TOKEN_RE.findall(query)}
    if not q_tokens:
        return 0.0
    t_tokens = {t.lower() for t in TOKEN_RE.findall(target)}
    if not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


class MemoryStore:
    """Gestiona historial conversacional, memoria persistente y consumo en SQLite."""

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
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    sender_alias TEXT NOT NULL,
                    is_bot INTEGER NOT NULL DEFAULT 0,
                    text TEXT NOT NULL DEFAULT '',
                    sticker_id TEXT,
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_messages_chat_ts
                    ON chat_messages (chat_id, id DESC);

                CREATE TABLE IF NOT EXISTS memory_facts (
                    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    subject_alias TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL,
                    content_norm TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 1.0,
                    embedding BLOB,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_facts_unique
                    ON memory_facts (chat_id, content_norm);

                CREATE TABLE IF NOT EXISTS token_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    timestamp TEXT NOT NULL
                );
                """
            )

    def add_message(
        self,
        chat_id: str,
        sender_alias: str,
        text: str = "",
        sticker_id: str | None = None,
        is_bot: bool = False,
        timestamp: datetime | None = None,
    ) -> HistoryMessage:
        ts = timestamp or _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    chat_id, sender_alias, is_bot, text, sticker_id, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chat_id, sender_alias, int(is_bot), text, sticker_id, ts.isoformat()),
            )
            row_id = int(cur.lastrowid or 0)
        return HistoryMessage(
            id=row_id,
            chat_id=chat_id,
            sender_alias=sender_alias,
            is_bot=is_bot,
            text=text,
            sticker_id=sticker_id,
            timestamp=ts,
        )

    def get_recent_messages(self, chat_id: str, limit: int = 12) -> list[HistoryMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, chat_id, sender_alias, is_bot, text, sticker_id, timestamp
                FROM chat_messages
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (chat_id, limit),
            ).fetchall()

        messages = [
            HistoryMessage(
                id=int(r["id"]),
                chat_id=str(r["chat_id"]),
                sender_alias=str(r["sender_alias"]),
                is_bot=bool(r["is_bot"]),
                text=str(r["text"]),
                sticker_id=r["sticker_id"],
                timestamp=datetime.fromisoformat(str(r["timestamp"])),
            )
            for r in reversed(rows)
        ]
        return messages

    def clear_chat_history(self, chat_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))
            return int(cur.rowcount)

    def add_fact(
        self,
        chat_id: str,
        content: str,
        subject_alias: str = "general",
        importance: float = 1.0,
        embedding: Sequence[float] | np.ndarray | None = None,
        now: datetime | None = None,
    ) -> MemoryFact | None:
        cleaned = " ".join(content.strip().split())
        if not cleaned:
            return None
        norm_key = cleaned.casefold()
        ts = now or _utc_now()
        blob = _serialize_vector(embedding)

        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT fact_id, created_at FROM memory_facts
                WHERE chat_id = ? AND content_norm = ?
                """,
                (chat_id, norm_key),
            ).fetchone()
            if existing is not None:
                fact_id = int(existing["fact_id"])
                conn.execute(
                    """
                    UPDATE memory_facts
                    SET last_used_at = ?,
                        importance = MAX(importance, ?),
                        embedding = COALESCE(?, embedding)
                    WHERE fact_id = ?
                    """,
                    (ts.isoformat(), importance, blob, fact_id),
                )
                created_at = datetime.fromisoformat(str(existing["created_at"]))
            else:
                cur = conn.execute(
                    """
                    INSERT INTO memory_facts (
                        chat_id, subject_alias, content, content_norm,
                        importance, embedding, created_at, last_used_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chat_id,
                        subject_alias,
                        cleaned,
                        norm_key,
                        importance,
                        blob,
                        ts.isoformat(),
                        ts.isoformat(),
                    ),
                )
                fact_id = int(cur.lastrowid or 0)
                created_at = ts

        return MemoryFact(
            fact_id=fact_id,
            chat_id=chat_id,
            subject_alias=subject_alias,
            content=cleaned,
            importance=importance,
            created_at=created_at,
            last_used_at=ts,
        )

    def list_facts(self, chat_id: str, limit: int = 50) -> list[MemoryFact]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT fact_id, chat_id, subject_alias, content, importance,
                       created_at, last_used_at
                FROM memory_facts
                WHERE chat_id = ?
                ORDER BY last_used_at DESC, fact_id DESC
                LIMIT ?
                """,
                (chat_id, limit),
            ).fetchall()

        return [
            MemoryFact(
                fact_id=int(r["fact_id"]),
                chat_id=str(r["chat_id"]),
                subject_alias=str(r["subject_alias"]),
                content=str(r["content"]),
                importance=float(r["importance"]),
                created_at=datetime.fromisoformat(str(r["created_at"])),
                last_used_at=datetime.fromisoformat(str(r["last_used_at"])),
            )
            for r in rows
        ]

    def search_facts(
        self,
        chat_id: str,
        query_text: str = "",
        query_embedding: Sequence[float] | np.ndarray | None = None,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[MemoryFact]:
        """Recupera hechos relevantes combinando similitud coseno, keywords y recencia."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT fact_id, chat_id, subject_alias, content, importance,
                       embedding, created_at, last_used_at
                FROM memory_facts
                WHERE chat_id = ?
                ORDER BY last_used_at DESC
                LIMIT 200
                """,
                (chat_id,),
            ).fetchall()

        if not rows:
            return []

        q_vec: np.ndarray | None = None
        if query_embedding is not None:
            q_arr = np.asarray(query_embedding, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_arr))
            if q_arr.size > 0 and q_norm > 0:
                q_vec = q_arr / q_norm

        scored: list[tuple[float, MemoryFact]] = []
        total_rows = len(rows)
        for rank, r in enumerate(rows):
            content = str(r["content"])
            subject = str(r["subject_alias"])
            importance = float(r["importance"])
            recency_bonus = 0.05 * (1.0 - rank / max(1, total_rows))

            vec_sim = 0.0
            f_vec = _deserialize_vector(r["embedding"])
            if q_vec is not None and f_vec is not None and f_vec.shape == q_vec.shape:
                vec_sim = float(np.dot(q_vec, f_vec))

            kw_sim = _keyword_overlap(query_text, f"{subject} {content}") if query_text else 0.0
            score = (0.7 * vec_sim + 0.3 * kw_sim) if q_vec is not None else kw_sim
            final_score = score + recency_bonus + 0.02 * importance

            fact = MemoryFact(
                fact_id=int(r["fact_id"]),
                chat_id=str(r["chat_id"]),
                subject_alias=subject,
                content=content,
                importance=importance,
                score=round(final_score, 4),
                created_at=datetime.fromisoformat(str(r["created_at"])),
                last_used_at=datetime.fromisoformat(str(r["last_used_at"])),
            )
            if final_score >= min_score:
                scored.append((final_score, fact))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_facts = [f for _, f in scored[:top_k]]

        # Actualizar last_used_at de los hechos recuperados
        if top_facts:
            now_iso = _utc_now().isoformat()
            with self._connect() as conn:
                conn.executemany(
                    "UPDATE memory_facts SET last_used_at = ? WHERE fact_id = ?",
                    [(now_iso, f.fact_id) for f in top_facts if f.fact_id is not None],
                )
        return top_facts

    def log_token_usage(
        self,
        chat_id: str,
        model: str,
        operation: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        timestamp: datetime | None = None,
    ) -> None:
        ts = timestamp or _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO token_usage (
                    chat_id, model, operation, input_tokens, output_tokens, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chat_id, model, operation, input_tokens, output_tokens, ts.isoformat()),
            )

    def get_usage_stats(self) -> UsageStats:
        with self._connect() as conn:
            totals = conn.execute(
                """
                SELECT COUNT(*) AS calls,
                       COALESCE(SUM(input_tokens), 0) AS in_toks,
                       COALESCE(SUM(output_tokens), 0) AS out_toks
                FROM token_usage
                """
            ).fetchone()
            op_rows = conn.execute(
                "SELECT operation, COUNT(*) AS cnt FROM token_usage GROUP BY operation"
            ).fetchall()

        return UsageStats(
            total_calls=int(totals["calls"]) if totals else 0,
            total_input_tokens=int(totals["in_toks"]) if totals else 0,
            total_output_tokens=int(totals["out_toks"]) if totals else 0,
            by_operation={str(r["operation"]): int(r["cnt"]) for r in op_rows},
        )
