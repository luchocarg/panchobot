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

    gemini_api_key: str = Field(default="", description="API key de Google Gemini.")
    target_person_name: str = Field(
        default="Pancho",
        description="Nombre de la persona objetivo tal como aparece en los exports de WhatsApp.",
    )
    data_dir: Path = Field(
        default=Path("data"),
        description="Directorio raíz local (gitignored) para datos crudos, procesados y DBs.",
    )

    gemini_chat_model: str = Field(default="gemini-2.5-flash")
    gemini_lite_model: str = Field(default="gemini-2.5-flash-lite")
    gemini_embedding_model: str = Field(default="text-embedding-004")

    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)

    # Fase 2: Control de acceso y límites
    admin_group_id: str = Field(default="")
    general_group_id: str = Field(default="")
    owner_jid: str = Field(default="")
    non_admin_cooldown_seconds: int = Field(default=30, ge=0)
    max_audio_seconds: int = Field(default=600, gt=0)
    max_sticker_video_seconds: int = Field(default=10, gt=0)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def store_dir(self) -> Path:
        return self.data_dir / "store"


def get_settings() -> Settings:
    """Devuelve una nueva instancia de Settings leyendo el entorno actual."""
    return Settings()
