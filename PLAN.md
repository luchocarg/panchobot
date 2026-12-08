# PLAN.md — Panchobot

Hoja de ruta técnica para construir **panchobot**: un agente conversacional entrenado con el estilo y stickers de una persona específica a partir de exportaciones de WhatsApp (Fase 1), y su posterior integración con WhatsApp (Fase 2).

---

## Arquitectura general

```text
Exportaciones WhatsApp (.txt + .webp)
        │
        ▼
[1. Ingesta y Anonimización local]  ──►  Dataset limpio (JSONL para RAG y fine-tuning futuro)
        │                                 + Tabla local privada de alias (fuera de Git)
        ▼
[2. Catálogo inteligente de Stickers] ──► Deduplicación hash + keyframes .webp + Gemini Vision
        │                                 + contexto real de uso y frecuencia
        ▼
[3. Agente Conversacional (Gemini API)]
   ├── Perfil de estilo (system prompt derivado del corpus) + Pool de frases 0-token
   ├── RAG de respuestas reales pasadas + búsqueda de stickers
   ├── Memoria persistente por chat/usuario (SQLite + embeddings)
   └── Salida estructurada por turno: { text, sticker_id | null }
        │
        ├──► [4. Evaluación offline + Chat Web Local (Streamlit/Gradio)]   (Fin Fase 1)
        └──► [5. Backend FastAPI: Router !comandos + RBAC + Tools + Scheduler]
                    ▲
                    │ HTTP (mensajes, archivos y sync de miembros del Grupo Admin)
                    ▼
             [Conector liviano WhatsApp (Baileys / Evolution API)]         (Fase 2)
```

---

## Fase 1: Entrenamiento, Stickers y Agente Conversacional (Python)

### Hito 1.0 — Base del proyecto
- [x] Inicializar `pyproject.toml` (Python 3.11+, `google-genai`, `pydantic`, `fastapi`, `uvicorn`, `pillow`, `imagehash`, `pytest`, `ruff`).
- [x] Crear `.env.example` (`GEMINI_API_KEY`, `TARGET_PERSON_NAME`, rutas de `data/`, modelos configurables).
- [x] Definir estructura de paquetes en `src/panchobot/` y fixtures sintéticas en `tests/fixtures/`.

### Hito 1.1 — Ingesta de WhatsApp y anonimización estricta
- [x] Parser robusto de exportaciones estándar de WhatsApp `.txt` (Android/iOS, formatos de fecha 12h/24h, mensajes multilínea, menciones de adjuntos `STK-*.webp`, audios/imágenes omitidas).
- [x] Soporte para múltiples archivos mezclando chats **1 a 1** y **grupales**, preservando metadatos (`chat_id`, `is_group`, `timestamp`, `sender`).
- [x] **Anonimizador determinista local:** reemplazar nombres de terceros por `Persona_A`, `Persona_B`, etc. (manteniendo consistencia por chat/corpus) y sanitizar teléfonos, emails y URLs privadas **antes** de persistir en `data/processed/` o llamar a Gemini.
- [x] Segmentación de turnos: agrupar mensajes consecutivos de la persona objetivo dentro de una ventana temporal corta y emparejarlos con la ventana de contexto previo.
- [x] Exportar dataset limpio en **JSONL** (`train` / `val` split temporal para evitar fugas de datos) listo tanto para indexación RAG como para fine-tuning futuro.
- [x] Tests unitarios con exports sintéticos (grupos, 1 a 1, multilínea, adjuntos y verificación de que no se filtra ningún nombre original).

### Hito 1.2 — Catálogo inteligente de stickers (`.webp`)
- [x] Escanear todos los `.webp` referenciados en los chats y filtrar los enviados por la persona objetivo.
- [x] **Deduplicación automática:** agrupar duplicados exactos (SHA-256) y visualmente idénticos (perceptual hash) en un único `sticker_id`, contabilizando frecuencia de uso.
- [x] Soporte para stickers estáticos y **animados** (extraer 1–3 *keyframes* representativos con Pillow para enviar a Gemini Vision).
- [x] Generación automática de ficha por sticker combinando:
  - Descripción visual y texto embebido (Gemini Vision).
  - Muestras anonimizadas del contexto real en que la persona lo envió.
  - Emoción, intención, disparadores de uso y frecuencia.
- [x] Indexar embeddings del catálogo de stickers para recuperación semántica rápida.

### Hito 1.3 — Perfil de estilo, RAG y memoria persistente
- [x] **Extracción de perfil de estilo:** script que analiza estadísticas del corpus (longitud media, muletillas, signos de puntuación, risa típica, uso de mayúsculas, frecuencia de stickers) y genera una guía de personalidad editable (`data/processed/persona_profile.md`).
- [x] **Índice RAG de estilo:** embeddings de pares `(contexto previo -> respuesta real + sticker)` para inyectar ejemplos *few-shot* relevantes en cada turno.
- [x] **Memoria persistente a largo plazo (SQLite + embeddings):**
  - Historial reciente por `chat_id`.
  - Extractor de hechos nuevos sobre interlocutores/temas al finalizar o avanzar conversaciones.
  - Recuperación de recuerdos relevantes en futuras sesiones (días/semanas después).
- [x] **Motor del agente (`src/panchobot/agent/`):**
  - Usa Gemini API con salida estructurada (`AgentResponse(text: str | None, sticker_id: str | None, reasoning: str | None)`).
  - Respeta la regla de respuesta simple por turno (1 mensaje de texto y opcionalmente 1 sticker, o solo sticker si encaja mejor).
  - Política de calibración de stickers para que su frecuencia coincida con la tasa real de la persona.
  - **Diseño desacoplado "personalidad vs. capacidades" (control de tokens):**
    - **Pool de frases pre-generadas (`data/processed/persona_phrases.json`):** banco generado desde el corpus con su forma de hablar para respuestas repetitivas a **0 tokens** (confirmación de `!sticker`, rechazo por permisos, *cooldown*, errores genéricos).
    - **Motor de redacción contextual (Gemini `Flash-Lite`):** recibe el resultado estructurado de una herramienta o aviso programado (`!musica`, recordatorios, eventos, anuncios) y devuelve cómo lo diría la persona + sticker opcional con consumo mínimo de tokens.

### Hito 1.4 — Evaluación offline y Chat Web Local
- [x] **Script de evaluación offline (`src/panchobot/eval/`):**
  - Correr el agente sobre el split de validación (`val.jsonl`).
  - Reporte comparando respuestas reales vs. generadas (tono, longitud, tasa de uso de stickers, pertinencia del sticker elegido; opcionalmente LLM-as-a-judge con rúbrica de estilo).
- [x] **Chat web local (`src/panchobot/ui/`):**
  - Interfaz en Streamlit o Gradio para conversar con el agente simulando chats 1 a 1 o grupales.
  - Renderizado real de los stickers `.webp` (estáticos y animados) que elige el bot.
  - Panel lateral de depuración: ver ejemplos RAG recuperados, memoria guardada/recuperada y stickers candidatos.

### Hito 1.5 — API HTTP desacoplada (puente hacia Fase 2)
- [x] Exponer el backend vía **FastAPI** (`src/panchobot/api/`):
  - `POST /v1/reply`: recibe `{ chat_id, chat_type, sender_alias, is_admin, is_mentioned, message, timestamp }` y devuelve `{ text, sticker_id, sticker_path }` (aplicando reglas de permisos y tracking de tokens).
  - `POST /v1/announce`: recibe una intención o aviso proactivo estructurado (ej. `{ target_chat_id, kind: "reminder" | "event" | "broadcast" | "tool_result", payload }`) y devuelve `{ text, sticker_id, sticker_path }` redactado con la capa de voz híbrida (pool 0-token o `Flash-Lite`).
  - `POST /v1/admin/sync`: recibe la lista actualizada de miembros del Grupo Admin enviada por el puente de WhatsApp para mantener la caché de permisos al día.
  - `GET /v1/stickers/{sticker_id}`: sirve el archivo `.webp` listo para enviar.
  - `GET /health` y gestión básica de memoria/estadísticas por `chat_id`.

---

## Fase 2: Integración con WhatsApp, Permisos y Utilidades en Personaje

### Hito 2.1 — Conector WhatsApp liviano y Control de Acceso (RBAC)
- [ ] Implementar el conector ultra-liviano en `whatsapp-bridge/` (**Baileys** en Node/TypeScript o **Evolution API** en Docker) vinculado a un número personal/secundario; solo transporta mensajes, adjuntos y eventos de grupo hacia/desde FastAPI.
- [ ] **Modelo de 3 contextos y sincronización de administradores (en backend Python):**
  - Configurar en local (`ADMIN_GROUP_ID`, `GENERAL_GROUP_ID`, `OWNER_JID` de respaldo).
  - Sincronizar automáticamente la lista de admins a partir de los miembros actuales del **Grupo Admin** (al iniciar y ante eventos de altas/bajas del grupo).
  - **Chat privado (1 a 1):** responder **solo a administradores**; ignorar completamente al resto (0 tokens).
  - **Grupo Admin:** acceso total a chat, comandos, utilidades y administración.
  - **Grupo General:** admins con acceso total; no-admins solo pueden conversar al mencionar/responder al bot (con *rate-limit*) y ejecutar utilidades de costo cero (`!sticker`, `!musica`, `!sorteo`, `!elegir`, consulta de eventos/cuenta regresiva).
- [ ] Mapeo local seguro de JIDs/nombres de WhatsApp a alias internos antes de invocar cualquier API externa.
- [ ] Envío real de texto, stickers `.webp`, audios y mensajes proactivos disparados por el backend (*typing indicator* y lista blanca de chats).

### Hito 2.2 — Router de Comandos Explícitos (`!...`) y Utilidades Deterministas
- [ ] **Router determinista (`src/panchobot/commands/`):** parseo de comandos explícitos (`!...`) y validación de permisos/*cooldown* **antes** de tocar cualquier modelo de IA (0 tokens en routing y rechazos).
- [ ] **Utilidades de media (centralizadas en Python con límites seguros y borrado automático de temporales):**
  - `!sticker`: convierte imagen, GIF o video corto adjunto/citado a `.webp` listo para WhatsApp (`Pillow` + `FFmpeg`, límite de duración/peso) y responde con frase del pool 0-token.
  - `!musica <url>`: descarga y convierte audio usando `yt-dlp` + `FFmpeg` (con límite de duración/tamaño) y lo entrega acompañado de comentario en personaje vía `Flash-Lite`.
- [ ] **Utilidades rápidas de grupo (0 tokens, abiertas con cooldown):**
  - `!sorteo` / `!elegir <opción1 | opción2 ...>`: selección aleatoria comentada con el pool de frases en personaje.
  - `!eventos` / `!falta`: consulta de próximos eventos y cuenta regresiva.

### Hito 2.3 — Utilidades con IA, Eventos/Recordatorios y Administración (Exclusivo Admins)
- [ ] **Utilidades con IA (exclusivas de admins en Grupo General, Grupo Admin y Privado Admin):**
  - `!transcribir`: transcribe/resume notas de voz citadas o enviadas usando Gemini multimodal (con límite de duración de audio).
  - `!resumen [N]`: resume los últimos `N` mensajes del grupo (usando historial anonimizado local) contado con la forma de hablar de la persona.
- [ ] **Eventos y recordatorios (SQLite + APScheduler, exclusivo admins):**
  - Comandos explícitos `!evento` y `!recordar` (crear, listar, cancelar), con soporte para apuntar al Grupo General desde el Grupo Admin (`--grupo general`).
  - *Scheduler* persistente que, al cumplirse la fecha/hora, invoca `/v1/announce` (`Flash-Lite` + sticker opcional) y dispara el mensaje proactivo hacia el puente de WhatsApp.
- [ ] **Comandos de administración remota (Grupo Admin / Privado Admin):**
  - `!anunciar <texto>` (o dirigido al Grupo General): redacta y envía un aviso en personaje al Grupo General.
  - `!silenciar` / `!activar`: pausa o reactiva inmediatamente al bot en el Grupo General para frenar respuestas y consumo de tokens.
  - `!stats`: muestra métricas de uso por comando/chat y consumo estimado de tokens/API (registrado en SQLite).

---

## Opcional (Fase 1.5 / Mejora futura): Fine-tuning
- [ ] Si tras iterar el perfil + RAG el estilo todavía se percibe genérico, usar los archivos `train.jsonl` / `val.jsonl` ya generados en el Hito 1.1 para evaluar fine-tuning (Gemini tuning API o LoRA) comparando métricas con el mismo evaluador del Hito 1.4.
