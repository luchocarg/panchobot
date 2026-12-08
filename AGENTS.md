# AGENTS.md

Instrucciones permanentes para trabajar en **panchobot**. Para ver la hoja de ruta detallada y el estado de las tareas, consultar [PLAN.md](./PLAN.md).

## 1. Objetivo del proyecto
Construir un bot de WhatsApp que imite la forma de hablar y el uso de stickers de una persona específica a partir de exportaciones históricas de WhatsApp.
- **Fase 1 (prioridad actual):** pipeline de datos, catálogo inteligente de stickers, agente conversacional con RAG + memoria persistente, motor de estilo reutilizable (para respuestas reactivas y avisos proactivos), evaluación offline, UI web local de pruebas y API HTTP desacoplada.
- **Fase 2 (posterior):** conector liviano de WhatsApp (número personal/secundario vía Baileys o Evolution API) que delega toda la lógica al backend Python, con control de acceso por roles (Grupo Admin, Grupo General, Privado solo admins), comandos explícitos (`!...`) y utilidades expresadas con la misma personalidad.

## 2. Reglas críticas de privacidad y seguridad
- **NUNCA** commitear datos reales de chats, stickers originales, bases de datos locales, tablas de mapeo de nombres ni archivos `.env`. Todo lo sensible vive dentro de `data/` (ignorado por Git).
- **Anonimización obligatoria antes de llamar a cualquier API externa:** todo texto extraído de WhatsApp debe pasar primero por el sanitizador local que reemplaza nombres de terceros por alias genéricos (`Persona_A`, `Persona_B`, ...) y limpia PII (teléfonos, emails, enlaces privados).
- **NUNCA** hardcodear API keys (`GEMINI_API_KEY`, etc.); leerlas siempre desde variables de entorno (`.env` local + `.env.example` sin secretos en Git).
- **Tests con datos sintéticos:** los tests automatizados deben usar únicamente fixtures ficticias en `tests/fixtures/`, nunca chats reales.

## 3. Decisiones de arquitectura y stack
- **Fase 1 (Python 3.11+):**
  - Proveedor de IA: **Google Gemini API** (`google-genai`) para generación de texto, embeddings y análisis visual de stickers `.webp`.
  - Enfoque de estilo: progresivo — **Perfil de personalidad + RAG** sobre historial real + catálogo de stickers, generando además datasets limpios en **JSONL** para habilitar fine-tuning futuro.
  - Respuesta estructurada por turno: **1 mensaje de texto y opcionalmente 1 sticker** (`{ text, sticker_id }`, sin ráfagas multi-mensaje).
  - Separación **voz/personalidad vs. funcionalidades**:
    - Las herramientas se disparan mediante **comandos explícitos (`!...`)** y se ejecutan de forma determinista en el backend Python (sin gastar tokens de LLM para decidir qué herramienta llamar).
    - **Capa de voz híbrida:** pool de frases pre-generadas con el estilo de la persona (**0 tokens**) para respuestas repetitivas (`!sticker`, errores de permisos/cooldown) + **Gemini liviano (`Flash-Lite`)** para respuestas/avisos con contexto (`!musica`, recordatorios, eventos, anuncios).
  - **Control de acceso y tokens (Fase 2, centralizado en el backend Python):**
    - **Administradores sincronizados automáticamente:** los miembros actuales del `ADMIN_GROUP_ID` (más `OWNER_JID` de respaldo en `.env`) tienen rol admin en todos los contextos.
    - **Chat privado (1 a 1):** responde **solo a administradores** (ignora por completo al resto -> 0 tokens).
    - **Grupo Admin:** acceso total a chat, utilidades, eventos/recordatorios y administración del bot (`!anunciar`, `!silenciar`/`!activar`, `!stats`).
    - **Grupo General:** admins tienen acceso total; no-admins solo pueden hablar si mencionan/responden al bot (con *rate-limit*) y usar utilidades de costo cero (`!sticker`, `!musica`, `!sorteo`, `!elegir`, consulta de eventos/cuenta regresiva). Comandos con más costo o privilegios (`!evento`, `!recordar`, `!resumen`, `!transcribir` y admin) quedan **bloqueados** para no-admins.
  - Memoria: **persistente a largo plazo** por `chat_id` / `user_id` en base de datos local (SQLite + búsqueda vectorial) para recordar hechos nuevos entre sesiones.
  - Interfaz de pruebas: chat web local (Streamlit o Gradio) que renderice los `.webp` reales + script de evaluación offline contra un split de validación.
  - Exposición para Fase 2: API HTTP con **FastAPI** que centraliza agente, permisos, *rate-limiting*, utilidades deterministas (`Pillow`/`FFmpeg`/`yt-dlp`), *scheduler* y tracking de tokens.
- **Fase 2 (conector WhatsApp):** cliente ultra-liviano en Node/Docker (Baileys o Evolution API) en `whatsapp-bridge/` que solo transporta mensajes, archivos y sincronización de miembros del Grupo Admin hacia/desde la API FastAPI.

## 4. Estructura prevista del repositorio
```text
panchobot/
├── AGENTS.md               # Reglas del proyecto para el agente
├── PLAN.md                 # Hoja de ruta y estado por fases
├── .env.example            # Plantilla de variables de entorno
├── pyproject.toml          # Dependencias y configuración de Python
├── data/                   # (GITIGNORED) Exports crudos, procesados, stickers, DBs
│   ├── raw/                # Exportaciones de WhatsApp (.txt + .webp)
│   ├── processed/          # Chats anonimizados, JSONL, catálogo de stickers
│   └── store/              # Índices vectoriales y SQLite de memoria
├── src/panchobot/
│   ├── ingestion/          # Parser WhatsApp (grupos y 1:1) y anonimizador
│   ├── stickers/           # Deduplicación hash, keyframes .webp y Gemini Vision
│   ├── memory/             # Memoria a largo plazo y vector store (RAG)
│   ├── agent/              # Prompts, recuperación, respuesta estructurada y capa de estilo (pool + Flash-Lite)
│   ├── commands/           # Router de comandos explícitos (!...), RBAC/permisos y rate-limiting
│   ├── tools/              # Utilidades deterministas y con IA (!sticker, !musica, !evento, !recordar, !resumen, !transcribir, !sorteo)
│   ├── eval/               # Evaluación offline (real vs. generado)
│   ├── api/                # Endpoints FastAPI para Fase 2
│   └── ui/                 # Chat web local con renderizado de stickers .webp
└── tests/
    └── fixtures/           # Exportaciones y stickers sintéticos para tests
```

## 5. Convenciones de desarrollo
- Mantener tipado estático en Python (`pydantic` / type hints) y formateo/lint consistentes (`ruff`).
- Escribir tests unitarios con `pytest` para todo parser, anonimizador, deduplicador de stickers, gestor de memoria y contrato de API.
- Mantener los prompts y esquemas de salida versionados y desacoplados del código de transporte (UI/API).
- Actualizar los checkboxes de `PLAN.md` a medida que se completen hitos.
