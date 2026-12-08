"""Modelos Pydantic para el perfil de estilo, pool 0-token, agente y anuncios."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from panchobot.memory.models import MemoryFact, RetrievedExample
from panchobot.stickers.models import StickerSearchResult


class StyleStats(BaseModel):
    """Estadísticas cuantitativas extraídas localmente del corpus anonimizado."""

    total_messages: int
    text_messages: int
    sticker_messages: int
    sticker_rate_pct: float
    avg_chars: float
    median_chars: float
    avg_words: float
    lowercase_start_pct: float
    ends_with_period_pct: float
    question_mark_pct: float
    inv_question_pct: float = 0.0
    exclamation_pct: float
    emoji_rate_pct: float = 0.0
    laugh_rate_pct: float
    dominant_laugh: str = "jaja"
    top_words: list[tuple[str, int]] = Field(default_factory=list)
    top_bigrams: list[tuple[str, int]] = Field(default_factory=list)
    top_sticker_labels: list[str] = Field(default_factory=list)
    recent_window_days: int | None = None
    recent_sample_messages: list[str] = Field(default_factory=list)


class StyleNotesResponse(BaseModel):
    """Resumen cualitativo de modismos actuales extraído por un LLM desde mensajes recientes."""

    modismos_y_muletillas: list[str] = Field(
        default_factory=list,
        description="Lista de 6 a 12 modismos, muletillas o formas típicas actuales.",
    )
    reglas_de_tono: list[str] = Field(
        default_factory=list,
        description="Lista de 4 a 6 reglas concretas de tono, humor, puntuación y ritmo.",
    )
    evitar: list[str] = Field(
        default_factory=list,
        description="Lista de 3 a 5 expresiones que esta persona NUNCA usaría.",
    )


class PersonaPhrasePool(BaseModel):
    """Banco de frases pre-generadas (0 tokens) para respuestas repetitivas de comandos."""

    sticker_done: list[str] = Field(default_factory=list)
    permission_denied: list[str] = Field(default_factory=list)
    cooldown_active: list[str] = Field(default_factory=list)
    generic_error: list[str] = Field(default_factory=list)
    sorteo_intro: list[str] = Field(default_factory=list)
    bot_silenced: list[str] = Field(default_factory=list)
    bot_activated: list[str] = Field(default_factory=list)


class AgentResponse(BaseModel):
    """Respuesta estructurada por turno: 1 mensaje de texto y opcionalmente 1 sticker."""

    text: str | None = Field(
        default=None,
        description="Un único mensaje de texto natural con la forma de hablar de la persona.",
    )
    sticker_id: str | None = Field(
        default=None,
        description=(
            "ID exacto de un sticker candidato (ej. stk_0001) SOLO si realmente encaja, "
            "o null en la mayoría de los turnos."
        ),
    )
    reasoning: str | None = Field(
        default=None,
        description="Breve justificación interna del tono/sticker elegido (no se envía al chat).",
    )


class ExtractedFactItem(BaseModel):
    """Un hecho duradero extraído de una conversación para memoria a largo plazo."""

    subject_alias: str = Field(
        default="general",
        description="Alias del interlocutor (ej. Persona_A) o 'general' para temas del grupo.",
    )
    content: str = Field(description="Hecho breve y útil para recordar en futuras sesiones.")
    importance: float = Field(default=1.0, ge=0.1, le=5.0)


class ExtractedFactsResponse(BaseModel):
    """Lista de hechos nuevos dignos de guardarse en memoria persistente."""

    facts: list[ExtractedFactItem] = Field(default_factory=list)


class AgentTurnResult(BaseModel):
    """Resultado completo de un turno del agente, incluyendo metadatos para depuración."""

    response: AgentResponse
    sticker_path: str | None = None
    retrieved_examples: list[RetrievedExample] = Field(default_factory=list)
    retrieved_facts: list[MemoryFact] = Field(default_factory=list)
    candidate_stickers: list[StickerSearchResult] = Field(default_factory=list)
    extracted_facts: list[str] = Field(default_factory=list)
    used_model: str = ""


class AnnouncementRequest(BaseModel):
    """Solicitud para redactar un aviso proactivo o resultado de comando en personaje."""

    chat_id: str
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
