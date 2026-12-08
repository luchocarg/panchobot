"""Capa de proveedores LLM desacoplada (Gemini y OpenAI-compatible: Groq, GitHub Models, Ollama)."""

from __future__ import annotations

import base64
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel

from panchobot.config import Settings

T = TypeVar("T", bound=BaseModel)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)
RETRY_IN_RE = re.compile(
    r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)?s?",
    re.IGNORECASE,
)
DAILY_LIMIT_RE = re.compile(r"\b(?:tokens per day|requests per day|tpd|rpd)\b", re.IGNORECASE)


class LLMRateLimitError(RuntimeError):
    """Error HTTP 429 de cuota/rate-limit del proveedor LLM."""

    def __init__(
        self,
        message: str,
        *,
        is_daily_limit: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.is_daily_limit = is_daily_limit
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True)
class StructuredLLMResult:
    """Resultado estructurado de una llamada LLM con conteo de tokens."""

    parsed: BaseModel
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class LLMProvider(Protocol):
    """Interfaz común para cualquier backend LLM (Gemini u OpenAI-compatible)."""

    def generate_structured(
        self,
        *,
        model: str,
        prompt: str,
        response_schema: type[T],
        system_instruction: str | None = None,
        images_png: Sequence[bytes] = (),
        temperature: float = 0.7,
    ) -> StructuredLLMResult: ...


def _extract_json_object(raw_text: str) -> str:
    """Extrae el primer objeto JSON válido incluso si el modelo agregó texto o fences."""
    text = raw_text.strip()
    if not text:
        return "{}"
    fence_match = JSON_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _schema_instruction(response_schema: type[BaseModel]) -> str:
    """Genera una guía JSON compacta (ahorra ~250 tokens/turno vs. volcar JSON Schema completo)."""
    fields_spec: dict[str, str] = {}
    for name, field_info in response_schema.model_fields.items():
        ann = getattr(field_info.annotation, "__name__", str(field_info.annotation))
        fields_spec[name] = ann.replace("typing.", "")
    compact = json.dumps(fields_spec, ensure_ascii=False)
    return (
        "\n\nRespondé ÚNICAMENTE con un objeto JSON válido (sin markdown ni texto extra) "
        f"con estas claves y tipos: {compact}"
    )


class GeminiLLMProvider:
    """Adaptador sobre el SDK oficial google-genai."""

    def __init__(self, api_key: str, client: genai.Client | None = None) -> None:
        if client is None and not api_key.strip():
            raise ValueError("GEMINI_API_KEY es obligatoria para usar el proveedor 'gemini'.")
        self.client = client or genai.Client(api_key=api_key)

    def generate_structured(
        self,
        *,
        model: str,
        prompt: str,
        response_schema: type[T],
        system_instruction: str | None = None,
        images_png: Sequence[bytes] = (),
        temperature: float = 0.7,
    ) -> StructuredLLMResult:
        contents: list[object] = [
            types.Part.from_bytes(data=img, mime_type="image/png") for img in images_png
        ]
        contents.append(prompt)
        payload_contents: object = contents if images_png else prompt

        cfg_kwargs: dict[str, object] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": temperature,
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction

        resp = self.client.models.generate_content(
            model=model,
            contents=payload_contents,
            config=types.GenerateContentConfig(**cfg_kwargs),  # type: ignore[arg-type]
        )
        meta = getattr(resp, "usage_metadata", None)
        in_toks = int(getattr(meta, "prompt_token_count", 0) or 0) if meta else 0
        out_toks = int(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0

        if getattr(resp, "parsed", None) is not None:
            parsed = response_schema.model_validate(resp.parsed)
        else:
            parsed = response_schema.model_validate_json(_extract_json_object(resp.text or "{}"))

        return StructuredLLMResult(
            parsed=parsed,
            input_tokens=in_toks,
            output_tokens=out_toks,
            model=model,
        )


class OpenAICompatibleProvider:
    """Adaptador HTTP liviano compatible con Groq, OpenRouter, GitHub Models, Mistral y Ollama."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        max_retry_wait_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_retry_wait_seconds = max_retry_wait_seconds
        self._http = http_client

    @staticmethod
    def _parse_retry_after(resp: httpx.Response) -> float | None:
        retry_after = resp.headers.get("retry-after")
        if retry_after:
            try:
                return max(0.5, float(retry_after))
            except ValueError:
                pass
        m = RETRY_IN_RE.search(resp.text)
        if m and any(m.groups()):
            hours = float(m.group(1) or 0)
            minutes = float(m.group(2) or 0)
            seconds = float(m.group(3) or 0)
            total = hours * 3600.0 + minutes * 60.0 + seconds
            if total > 0:
                return total
        return None

    @staticmethod
    def _is_daily_limit(resp: httpx.Response) -> bool:
        return bool(DAILY_LIMIT_RE.search(resp.text))

    def _post_chat_completions(self, payload: dict[str, object]) -> dict[str, object]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        for attempt in range(self.max_retries + 1):
            if self._http is not None:
                resp = self._http.post(url, headers=headers, json=payload)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(url, headers=headers, json=payload)

            if resp.status_code == 429:
                is_daily = self._is_daily_limit(resp)
                retry_after = self._parse_retry_after(resp)
                wait_s = (
                    retry_after + 0.5
                    if retry_after is not None
                    else float(2 ** (attempt + 1))
                )
                # No bloquear hilos esperando cuotas diarias (TPD/RPD) ni esperas largas:
                # fallar rápido para habilitar fallback automático al modelo liviano.
                if is_daily or wait_s > self.max_retry_wait_seconds or attempt >= self.max_retries:
                    raise LLMRateLimitError(
                        f"Rate limit HTTP 429 en {self.base_url}: {resp.text[:400]}",
                        is_daily_limit=is_daily,
                        retry_after_seconds=retry_after,
                    )
                time.sleep(wait_s)
                continue

            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Error HTTP {resp.status_code} en {self.base_url}: {resp.text[:400]}"
                )
            return resp.json()

        raise LLMRateLimitError(f"Se agotaron los reintentos HTTP 429 en {self.base_url}.")

    def generate_structured(
        self,
        *,
        model: str,
        prompt: str,
        response_schema: type[T],
        system_instruction: str | None = None,
        images_png: Sequence[bytes] = (),
        temperature: float = 0.7,
    ) -> StructuredLLMResult:
        messages: list[dict[str, object]] = []
        sys_text = (system_instruction or "").strip() + _schema_instruction(response_schema)
        messages.append({"role": "system", "content": sys_text.strip()})

        if images_png:
            user_content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
            for img in images_png:
                b64 = base64.b64encode(img).decode("ascii")
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": prompt})

        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        # Reducir tokens internos de pensamiento en modelos de razonamiento (ej. openai/gpt-oss-*)
        if "gpt-oss" in model.lower():
            payload["reasoning_effort"] = "low"
        data = self._post_chat_completions(payload)
        choices = data.get("choices") or []
        if not isinstance(choices, list) or not choices:
            raise ValueError("La respuesta OpenAI-compatible no incluyó choices.")
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        raw_content = str(message.get("content") or "{}")

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        in_toks = int(usage.get("prompt_tokens", 0) or 0)
        out_toks = int(usage.get("completion_tokens", 0) or 0)

        cleaned_json = _extract_json_object(raw_content)
        parsed = response_schema.model_validate_json(cleaned_json)
        return StructuredLLMResult(
            parsed=parsed,
            input_tokens=in_toks,
            output_tokens=out_toks,
            model=model,
        )


def build_llm_provider(
    settings: Settings,
    gemini_client: genai.Client | None = None,
) -> LLMProvider:
    """Construye el proveedor LLM configurado en Settings (gemini u openai_compat)."""
    provider = settings.llm_provider.strip().lower()
    if provider == "openai_compat":
        return OpenAICompatibleProvider(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )
    if provider == "gemini":
        if gemini_client is not None:
            return GeminiLLMProvider(
                api_key=settings.gemini_api_key or "injected",
                client=gemini_client,
            )
        return GeminiLLMProvider(api_key=settings.gemini_api_key)
    raise ValueError(
        f"LLM_PROVIDER no soportado: {settings.llm_provider!r} (usar 'gemini' o 'openai_compat')"
    )
