"""Modelos Pydantic para el pipeline de ingesta, anonimización y dataset JSONL."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Un mensaje individual parseado desde una exportación de WhatsApp."""

    chat_id: str
    is_group: bool
    timestamp: datetime
    sender: str
    is_target: bool = False
    text: str = ""
    sticker_file: str | None = None
    has_omitted_media: bool = False
    is_deleted: bool = False


class ContextMessage(BaseModel):
    """Mensaje de contexto previo dentro de un turno conversacional."""

    sender: str
    text: str = ""
    sticker_file: str | None = None


class ConversationTurn(BaseModel):
    """Turno limpio (contexto previo -> respuesta de la persona objetivo) para RAG / fine-tuning."""

    turn_id: str
    chat_id: str
    is_group: bool
    timestamp: datetime
    context: list[ContextMessage] = Field(default_factory=list)
    target_text: str = ""
    target_stickers: list[str] = Field(default_factory=list)
    primary_sticker: str | None = None
    split: Literal["train", "val"] = "train"


class ChatIngestionStats(BaseModel):
    """Estadísticas agregadas por chat (sin PII)."""

    chat_id: str
    is_group: bool
    total_messages: int
    unique_senders: int
    target_messages: int
    target_stickers: int
    turns_train: int
    turns_val: int
    first_timestamp: datetime | None = None
    last_timestamp: datetime | None = None


class IngestionSummary(BaseModel):
    """Resumen global del pipeline de ingesta."""

    total_chats: int
    total_messages: int
    total_target_messages: int
    total_target_stickers: int
    total_turns_train: int
    total_turns_val: int
    chats: list[ChatIngestionStats] = Field(default_factory=list)
