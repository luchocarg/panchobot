"""Modelos Pydantic para el catálogo inteligente e índice vectorial de stickers."""

from datetime import datetime

from pydantic import BaseModel, Field


class StickerUsageSample(BaseModel):
    """Muestra anonimizada del contexto real en el que la persona envió el sticker."""

    chat_id: str
    timestamp: datetime
    context_lines: list[str] = Field(default_factory=list)
    companion_text: str = ""


class StickerVisionAnalysis(BaseModel):
    """Ficha estructurada generada por Gemini Vision + contexto real de uso."""

    short_label: str = Field(
        description="Etiqueta corta en español (3 a 6 palabras) que identifica el sticker."
    )
    visual_description: str = Field(
        description="Descripción clara y breve de lo que se ve en la imagen o animación."
    )
    embedded_text: str = Field(
        default="",
        description="Texto visible dentro del sticker (vacío si no tiene texto).",
    )
    emotions: list[str] = Field(
        default_factory=list,
        description="2 a 5 emociones, tonos o actitudes en español (ej. burla, risa, indignación).",
    )
    usage_triggers: list[str] = Field(
        default_factory=list,
        description="2 a 4 situaciones concretas en que la persona suele enviar este sticker.",
    )


class StickerBatchItem(BaseModel):
    """Resultado individual dentro de una respuesta por lote de Gemini Vision."""

    sticker_id: str = Field(description="ID exacto del sticker analizado (ej. stk_0016).")
    analysis: StickerVisionAnalysis


class StickerVisionBatchResponse(BaseModel):
    """Respuesta estructurada para analizar múltiples stickers en una sola llamada."""

    items: list[StickerBatchItem] = Field(default_factory=list)


class StickerEntry(BaseModel):
    """Entrada canónica de un sticker único deduplicado."""

    sticker_id: str
    sha256: str
    phash: str
    canonical_path: str
    source_files: list[str] = Field(default_factory=list)
    is_animated: bool = False
    n_frames: int = 1
    width: int = 0
    height: int = 0
    use_count: int = 1
    chats_used: dict[str, int] = Field(default_factory=dict)
    usage_samples: list[StickerUsageSample] = Field(default_factory=list)
    analysis: StickerVisionAnalysis | None = None
    search_text: str = ""


class StickerCatalog(BaseModel):
    """Catálogo completo de stickers únicos enviados por la persona objetivo."""

    total_sends: int
    unique_stickers: int
    analyzed_count: int = 0
    stickers: list[StickerEntry] = Field(default_factory=list)


class StickerSearchResult(BaseModel):
    """Resultado de búsqueda semántica en el catálogo de stickers."""

    sticker_id: str
    score: float
    use_count: int
    short_label: str
    canonical_path: str
