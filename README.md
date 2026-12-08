# panchobot

Agente conversacional entrenado con la forma de hablar y los stickers (`.webp`) de una persona específica a partir de exportaciones históricas de WhatsApp (**Fase 1**), preparado para integrarse como bot de WhatsApp con control de acceso por roles y utilidades en personaje (**Fase 2**).

Consulta [PLAN.md](./PLAN.md) para ver la hoja de ruta completa y [AGENTS.md](./AGENTS.md) para las reglas de arquitectura y privacidad.

## Inicio rápido (Fase 1)

```bash
# 1. Crear entorno e instalar dependencias (incluye dev y ui)
uv sync --extra dev --extra ui

# 2. Configurar variables de entorno locales (no se sube a Git)
cp .env.example .env

# 3. Colocar tus exportaciones de WhatsApp (.txt + .webp) en data/raw/
mkdir -p data/raw data/processed data/store

# 4. Ejecutar tests y linter
uv run pytest
uv run ruff check .
```

## Privacidad
- Toda la carpeta `data/` y el archivo `.env` están excluidos en `.gitignore`.
- Los nombres de terceros y PII se anonimizan localmente antes de enviar cualquier contenido a la API de Gemini.
