"""Modelos Pydantic para memoria persistente (SQLite) y recuperación RAG de estilo."""

from datetime import datetime

from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    """Mensaje persistido en el historial reciente por chat."""

    id: int | None = None
    chat_id: str
    sender_alias: str
    is_bot: bool = False
    text: str = ""
    sticker_id: str | None = None
    timestamp: datetime


class MemoryFact(BaseModel):
    """Hecho persistente a largo plazo recordado por chat/interlocutor."""

    fact_id: int | None = None
    chat_id: str
    subject_alias: str = "general"
    content: str
    importance: float = 1.0
    score: float = 0.0
    created_at: datetime
    last_used_at: datetime


class RetrievedExample(BaseModel):
    """Ejemplo real pasado recuperado por RAG para guiar el estilo del turno."""

    turn_id: str
    chat_id: str
    is_group: bool
    timestamp: datetime
    context_text: str
    target_text: str
    sticker_id: str | None = None
    score: float = 0.0


class UsageStats(BaseModel):
    """Métricas agregadas de consumo de tokens/llamadas registradas en SQLite."""

    total_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    by_operation: dict[str, int] = Field(default_factory=dict)
