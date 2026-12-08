"""Modelos Pydantic para evaluación offline comparando respuestas reales vs. generadas."""

from pydantic import BaseModel, Field


class JudgeScore(BaseModel):
    """Rúbrica opcional LLM-as-a-judge (1 a 5) para evaluar fidelidad de estilo."""

    tone_match: int = Field(ge=1, le=5, description="Qué tan fiel es el tono y vocabulario (1-5).")
    naturalness: int = Field(
        ge=1,
        le=5,
        description="Qué tan natural suena para WhatsApp sin parecer IA (1-5).",
    )
    sticker_fit: int = Field(
        ge=1,
        le=5,
        description="Pertinencia de mandar o no mandar sticker en este turno (1-5).",
    )
    notes: str = Field(default="", description="Comentario breve en español.")


class EvalCaseResult(BaseModel):
    """Resultado individual de comparar un turno real de validación vs. el agente."""

    turn_id: str
    chat_id: str
    is_group: bool
    context_preview: str
    real_text: str
    real_sticker_id: str | None = None
    generated_text: str
    generated_sticker_id: str | None = None
    real_chars: int
    generated_chars: int
    token_overlap: float
    judge: JudgeScore | None = None


class EvalReport(BaseModel):
    """Reporte agregado de la evaluación offline sobre val.jsonl."""

    total_evaluated: int
    real_avg_chars: float
    generated_avg_chars: float
    length_ratio: float
    real_sticker_rate_pct: float
    generated_sticker_rate_pct: float
    avg_token_overlap: float
    avg_judge_tone: float | None = None
    avg_judge_naturalness: float | None = None
    avg_judge_sticker_fit: float | None = None
    cases: list[EvalCaseResult] = Field(default_factory=list)
