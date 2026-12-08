"""Tests iniciales de configuración y estructura del paquete."""

from pathlib import Path

import panchobot
from panchobot.config import Settings, get_settings


def test_package_version() -> None:
    assert panchobot.__version__ == "0.1.0"


def test_settings_defaults_and_paths(monkeypatch) -> None:
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("TARGET_PERSON_NAME", raising=False)

    settings = Settings(_env_file=None)
    assert settings.target_person_name == "Pancho"
    assert settings.data_dir == Path("data")
    assert settings.raw_dir == Path("data/raw")
    assert settings.processed_dir == Path("data/processed")
    assert settings.store_dir == Path("data/store")


def test_settings_env_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TARGET_PERSON_NAME", "PersonaObjetivo")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "custom_data"))
    monkeypatch.setenv("NON_ADMIN_COOLDOWN_SECONDS", "45")

    settings = get_settings()
    assert settings.target_person_name == "PersonaObjetivo"
    assert settings.data_dir == tmp_path / "custom_data"
    assert settings.raw_dir == tmp_path / "custom_data" / "raw"
    assert settings.non_admin_cooldown_seconds == 45
