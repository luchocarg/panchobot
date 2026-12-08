"""Configuración tipada de panchobot cargada desde variables de entorno."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Parámetros de configuración del proyecto sin secretos hardcodeados."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # === Proveedor LLM activo: 'gemini' u 'openai_compat' (Groq, GitHub Models, Ollama) ===
    llm_provider: str = Field(
        default="gemini",
        description="Proveedor LLM principal: 'gemini' u 'openai_compat'.",
    )
    llm_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        description="URL base para proveedores OpenAI-compatible (Groq, GitHub Models, Ollama).",
    )
    llm_api_key: str = Field(
        default="",
        description="API key/token para llm_provider='openai_compat'.",
    )
    llm_chat_model: str = Field(
        default="",
        description="Modelo principal de chat (si está vacío, usa gemini_chat_model).",
    )
    llm_lite_model: str = Field(
        default="",
        description="Modelo liviano para avisos/memoria/juez (fallback: gemini_lite_model).",
    )
    llm_vision_model: str = Field(
        default="",
        description="Modelo multimodal para stickers (si está vacío, usa active_chat_model).",
    )

    gemini_api_key: str = Field(default="", description="API key de Google Gemini.")
    target_person_name: str = Field(
        default="Pancho",
        description="Nombre principal de la persona objetivo en los exports de WhatsApp.",
    )
    target_person_aliases: str = Field(
        default="",
        description=(
            "Lista separada por comas de nombres exactos adicionales de la persona objetivo "
            "en los exports (ej. cuentas o teléfonos viejos)."
        ),
    )
    data_dir: Path = Field(
        default=Path("data"),
        description="Directorio raíz local (gitignored) para datos crudos, procesados y DBs.",
    )

    gemini_chat_model: str = Field(default="gemini-3.5-flash")
    gemini_lite_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")

    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)

    # Fase 2: Control de acceso, límites y puente Evolution API
    admin_group_id: str = Field(default="")
    general_group_id: str = Field(default="")
    owner_jid: str = Field(default="")
    bot_jid: str = Field(default="")
    group_require_mention: bool = Field(
        default=True,
        description=(
            "Si es True, en todos los grupos (Admin y General) el chat natural solo responde "
            "cuando mencionan, nombran o responden un mensaje del bot (comandos ! siguen libres)."
        ),
    )
    bot_trigger_names: str = Field(
        default="panchobot",
        description=(
            "Palabras/apodos adicionales separados por coma que disparan respuesta en grupos "
            "además de TARGET_PERSON_NAME (ej. 'panchobot,bancho')."
        ),
    )
    non_admin_cooldown_seconds: int = Field(default=30, ge=0)
    max_audio_seconds: int = Field(default=600, gt=0)
    max_sticker_video_seconds: int = Field(default=10, gt=0)
    evolution_api_url: str = Field(default="http://127.0.0.1:8080")
    evolution_api_key: str = Field(default="")
    evolution_instance: str = Field(default="panchobot")
    evolution_webhook_secret: str = Field(default="")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def store_dir(self) -> Path:
        return self.data_dir / "store"

    @property
    def active_chat_model(self) -> str:
        return self.llm_chat_model.strip() or self.gemini_chat_model

    @property
    def active_lite_model(self) -> str:
        return self.llm_lite_model.strip() or self.gemini_lite_model

    @property
    def active_vision_model(self) -> str:
        return self.llm_vision_model.strip() or self.active_chat_model

    @property
    def all_target_names(self) -> list[str]:
        """Devuelve todos los nombres/alias configurados para la persona objetivo."""
        names = [self.target_person_name.strip()]
        if self.target_person_aliases.strip():
            names.extend(
                alias.strip()
                for alias in self.target_person_aliases.split(",")
                if alias.strip()
            )
        seen: set[str] = set()
        unique: list[str] = []
        for name in names:
            key = name.casefold()
            if name and key not in seen:
                seen.add(key)
                unique.append(name)
        return unique

    @property
    def all_bot_trigger_names(self) -> list[str]:
        """Nombres/apodos que activan al bot cuando alguien lo nombra en un grupo."""
        candidates = [self.target_person_name.strip()]
        if self.bot_trigger_names.strip():
            candidates.extend(
                alias.strip() for alias in self.bot_trigger_names.split(",") if alias.strip()
            )
        seen: set[str] = set()
        unique: list[str] = []
        for name in candidates:
            key = name.casefold()
            if name and key not in seen:
                seen.add(key)
                unique.append(name)
        return unique


def get_settings() -> Settings:
    """Devuelve una nueva instancia de Settings leyendo el entorno actual."""
    return Settings()
