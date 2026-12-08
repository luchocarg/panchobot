"""Utilidades con IA exclusivas de admins (!transcribir y !resumen en personaje)."""

from __future__ import annotations

import httpx
from google import genai
from google.genai import types

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.models import AgentResponse
from panchobot.config import Settings
from panchobot.tools.media import MediaToolError


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str,
    settings: Settings,
    content_type: str = "audio/ogg",
    max_bytes: int = 20 * 1024 * 1024,
    http_client: httpx.Client | None = None,
) -> str:
    """Transcribe una nota de voz usando Groq Whisper (gratis) o Gemini multimodal."""
    if not audio_bytes:
        raise MediaToolError("No se recibió ningún archivo de audio para !transcribir.")
    if len(audio_bytes) > max_bytes:
        raise MediaToolError("El audio supera el límite máximo permitido (20 MB).")

    # 1. Si es OpenAI-compatible (ej. Groq Whisper gratis), usar /audio/transcriptions
    if settings.llm_provider.strip().lower() == "openai_compat" and settings.llm_api_key.strip():
        url = f"{settings.llm_base_url.rstrip('/')}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {settings.llm_api_key.strip()}"}
        whisper_model = (
            "whisper-large-v3-turbo"
            if "groq.com" in settings.llm_base_url.lower()
            else "whisper-1"
        )
        files = {"file": (filename or "audio.ogg", audio_bytes, content_type)}
        data = {"model": whisper_model, "language": "es"}

        if http_client is not None:
            resp = http_client.post(url, headers=headers, files=files, data=data)
        else:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(url, headers=headers, files=files, data=data)
        if resp.status_code >= 400:
            raise MediaToolError(
                f"Error transcribiendo audio ({resp.status_code}): {resp.text[:250]}"
            )
        payload = resp.json()
        transcript = str(payload.get("text") or "").strip()
        if not transcript:
            raise MediaToolError("No se detectó voz entendible en el audio.")
        return transcript

    # 2. Fallback: Gemini multimodal
    if not settings.gemini_api_key.strip():
        raise MediaToolError("No hay proveedor de transcripción configurado (Groq o Gemini).")
    client = genai.Client(api_key=settings.gemini_api_key)
    resp = client.models.generate_content(
        model=settings.gemini_chat_model,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=content_type or "audio/ogg"),
            "Transcribe literalmente en español esta nota de voz. Devuelve solo la transcripción.",
        ],
    )
    transcript = (resp.text or "").strip()
    if not transcript:
        raise MediaToolError("No se pudo transcribir el audio.")
    return transcript


def summarize_chat_in_persona(
    agent: PanchobotAgent,
    chat_id: str,
    limit: int = 40,
) -> AgentResponse:
    """Resume los últimos N mensajes del chat con la forma de hablar de Pancho."""
    safe_limit = max(5, min(limit, 100))
    recent = agent.memory.get_recent_messages(chat_id, limit=safe_limit)
    if not recent:
        return AgentResponse(
            text="No hay mensajes recientes guardados en este chat para resumir.",
            sticker_id=None,
            reasoning="empty_history",
        )

    lines = [
        f"{m.sender_alias}: {m.text}"
        for m in recent
        if m.text.strip() and not m.text.strip().startswith("!")
    ]
    if not lines:
        return AgentResponse(
            text="Solo hubo comandos o stickers recién, nada que resumir.",
            sticker_id=None,
            reasoning="no_text_messages",
        )

    transcript = "\n".join(lines[-safe_limit:])
    system_instruction = (
        f"{agent.persona_profile}\n\n"
        "Resume en 2 a 4 oraciones cortas qué pasó en estos mensajes recientes del grupo, "
        "contándolo con tu forma natural de hablar (sin listas formales de IA).\n"
        "Devuelve JSON { text, sticker_id, reasoning } (sticker_id=null, reasoning=null)."
    )
    prompt = f"Últimos mensajes del chat:\n{transcript}\n\nHaz el resumen ahora en personaje."

    llm = agent._get_llm()
    model = agent.settings.active_lite_model
    res = llm.generate_structured(
        model=model,
        prompt=prompt,
        system_instruction=system_instruction,
        response_schema=AgentResponse,
        temperature=0.6,
    )
    agent.memory.log_token_usage(
        chat_id=chat_id,
        model=model,
        operation="command_resumen",
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
    )
    parsed = AgentResponse.model_validate(res.parsed)
    return parsed.model_copy(update={"sticker_id": None})
