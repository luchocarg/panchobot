"""Esquemas Pydantic de entrada y salida para la API HTTP FastAPI (Hito 1.5)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from panchobot.commands.access import ChatType
from panchobot.memory.models import HistoryMessage, MemoryFact


class ReplyRequest(BaseModel):
    """Solicitud entrante desde el puente de WhatsApp (o cliente de pruebas) para responder."""

    chat_id: str = Field(min_length=1)
    chat_type: ChatType = "general_group"
    sender_alias: str = Field(min_length=1)
    sender_jid: str = ""
    is_admin: bool = False
    is_mentioned: bool = True
    message: str = Field(min_length=1)
    timestamp: datetime | None = None
    extract_memory: bool = True


class ReplyResponse(BaseModel):
    """Respuesta estructurada de /v1/reply (respeta 1 texto + sticker/media opcional)."""

    should_reply: bool
    reason: str = "ok"
    text: str | None = None
    sticker_id: str | None = None
    sticker_path: str | None = None
    sticker_url: str | None = None
    media_url: str | None = None
    media_type: str | None = None
    is_admin: bool = False
    enqueued_outbox_id: int | None = None


class AnnounceRequest(BaseModel):
    """Solicitud para redactar un aviso proactivo o respuesta de comando en personaje."""

    target_chat_id: str = Field(min_length=1)
    kind: Literal["reminder", "event", "broadcast", "tool_result"] = "tool_result"
    phrase_category: (
        Literal[
            "sticker_done",
            "permission_denied",
            "cooldown_active",
            "generic_error",
            "sorteo_intro",
            "bot_silenced",
            "bot_activated",
        ]
        | None
    ) = None
    payload: dict[str, Any] = Field(default_factory=dict)


class AnnounceResponse(BaseModel):
    """Resultado redactado por la capa híbrida (pool 0-token o modelo liviano)."""

    target_chat_id: str
    text: str | None = None
    sticker_id: str | None = None
    sticker_path: str | None = None
    sticker_url: str | None = None


class AdminSyncRequest(BaseModel):
    """Lista actualizada de miembros del Grupo Admin enviada por el puente WhatsApp."""

    admin_group_id: str = ""
    member_jids: list[str] = Field(default_factory=list)


class AdminSyncResponse(BaseModel):
    """Resultado de sincronización de administradores."""

    synced_count: int
    total_admins: int
    owner_included: bool


class SilenceRequest(BaseModel):
    """Activa o desactiva el modo silencio en el Grupo General."""

    silenced: bool


class SilenceResponse(BaseModel):
    """Estado de silencio del Grupo General + frase 0-token de confirmación."""

    general_silenced: bool
    confirmation_text: str | None = None


class HealthResponse(BaseModel):
    """Estado operativo del servicio FastAPI."""

    status: Literal["ok"] = "ok"
    version: str
    llm_provider: str
    active_chat_model: str
    target_person_name: str
    stickers_cataloged: int
    rag_turns: int
    general_silenced: bool
    synced_admins: int


class ChatMemoryResponse(BaseModel):
    """Estado de memoria reciente y hechos persistentes de un chat."""

    chat_id: str
    recent_messages: list[HistoryMessage] = Field(default_factory=list)
    facts: list[MemoryFact] = Field(default_factory=list)
