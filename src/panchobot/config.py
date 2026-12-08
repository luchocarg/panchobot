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

    gemini_chat_model: str = Field(default="gemini-2.5-flash")
    gemini_lite_model: str = Field(default="gemini-2.5-flash-lite")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")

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


def get_settings() -> Settings:
    """Devuelve una nueva instancia de Settings leyendo el entorno actual."""
    return Settings()
