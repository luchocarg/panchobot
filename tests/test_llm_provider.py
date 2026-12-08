"""Tests unitarios para LLMProvider (OpenAI-compatible: Groq / GitHub Models / Ollama)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.llm import (
    GeminiLLMProvider,
    OpenAICompatibleProvider,
    build_llm_provider,
)
from panchobot.agent.models import AgentResponse
from panchobot.config import Settings
from panchobot.memory.rag import StyleRagIndex
from panchobot.memory.store import MemoryStore


def test_openai_compatible_provider_json_and_vision() -> None:
    captured_payloads: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer test_tok"
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        # Simular respuesta envuelta en bloque ```json ... ```
        content = (
            '```json\n{"text": "che todo bien xd", "sticker_id": null, '
            '"reasoning": "estilo natural"}\n```'
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 88, "completion_tokens": 14},
            },
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(_handler))
    provider = OpenAICompatibleProvider(
        api_key="test_tok",
        base_url="https://models.github.ai/inference",
        http_client=mock_http,
    )

    res = provider.generate_structured(
        model="openai/gpt-4o-mini",
        prompt="hola pancho",
        system_instruction="Hablá como Pancho",
        response_schema=AgentResponse,
        images_png=[b"\x89PNG\r\n\x1a\nfake"],
        temperature=0.5,
    )
    parsed = AgentResponse.model_validate(res.parsed)
    assert parsed.text == "che todo bien xd"
    assert parsed.sticker_id is None
    assert res.input_tokens == 88
    assert res.output_tokens == 14

    # Verificar que adjuntó la imagen como data URI PNG
    sent_messages = captured_payloads[0]["messages"]
    assert isinstance(sent_messages, list)
    user_msg = sent_messages[1]
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][1]["type"] == "image_url"
    assert user_msg["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_build_llm_provider_and_agent_with_openai_compat(tmp_path: Path) -> None:
    s_oa = Settings(
        _env_file=None,
        llm_provider="openai_compat",
        llm_base_url="https://api.groq.com/openai/v1",
        llm_api_key="gsk_fake",
        llm_chat_model="llama-3.3-70b-versatile",
        llm_lite_model="llama-3.1-8b-instant",
        gemini_api_key="gem_embeddings_key",
        data_dir=tmp_path,
    )
    # Incluso si hay un cliente Gemini cargado para embeddings, debe respetar openai_compat
    prov = build_llm_provider(s_oa, gemini_client=object())  # type: ignore[arg-type]
    assert isinstance(prov, OpenAICompatibleProvider)
    assert s_oa.active_chat_model == "llama-3.3-70b-versatile"
    assert s_oa.active_lite_model == "llama-3.1-8b-instant"

    s_gem = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="fake_gem")
    assert isinstance(build_llm_provider(s_gem), GeminiLLMProvider)

    # Integración con PanchobotAgent usando OpenAICompatibleProvider mockeado
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"text": "re pinta xd", "sticker_id": None, "reasoning": "ok"}
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    mock_prov = OpenAICompatibleProvider(
        api_key="gsk_fake",
        base_url="https://api.groq.com/openai/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    agent = PanchobotAgent(
        settings=s_oa,
        memory_store=MemoryStore(tmp_path / "store" / "memory.db"),
        style_rag=StyleRagIndex(records=[]),
        llm_provider=mock_prov,
    )
    turn = agent.reply("c1", "Persona_A", "sale algo?", extract_memory=False)
    assert turn.response.text == "re pinta xd"
    assert turn.used_model == "llama-3.3-70b-versatile"


def test_openai_compatible_provider_retries_on_429(monkeypatch) -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                text='{"error":{"message":"Rate limit reached. Please try again in 1.2s."}}',
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"text": "listo xd", "sticker_id": None, "reasoning": "ok"}
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    monkeypatch.setattr("panchobot.agent.llm.time.sleep", lambda _s: None)
    prov = OpenAICompatibleProvider(
        api_key="gsk_fake",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    res = prov.generate_structured(
        model="openai/gpt-oss-120b",
        prompt="hola",
        response_schema=AgentResponse,
    )
    assert calls == 2
    assert AgentResponse.model_validate(res.parsed).text == "listo xd"


def test_openai_compatible_fails_fast_on_tpd_and_agent_falls_back_to_lite(
    tmp_path: Path, monkeypatch
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr("panchobot.agent.llm.time.sleep", lambda s: sleep_calls.append(s))

    requested_models: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = str(body["model"])
        requested_models.append(model)
        if model == "openai/gpt-oss-120b":
            return httpx.Response(
                429,
                text=(
                    '{"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` '
                    'on tokens per day (TPD): Limit 200000, Used 199794. '
                    'Please try again in 9m16.416s."}}'
                ),
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "text": "todo tranqui por aca",
                                    "sticker_id": None,
                                    "reasoning": None,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 12},
            },
        )

    settings = Settings(
        _env_file=None,
        llm_provider="openai_compat",
        llm_base_url="https://api.groq.com/openai/v1",
        llm_api_key="gsk_fake",
        llm_chat_model="openai/gpt-oss-120b",
        llm_lite_model="openai/gpt-oss-20b",
        data_dir=tmp_path,
    )
    prov = OpenAICompatibleProvider(
        api_key="gsk_fake",
        base_url="https://api.groq.com/openai/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    agent = PanchobotAgent(
        settings=settings,
        memory_store=MemoryStore(tmp_path / "store" / "memory.db"),
        style_rag=StyleRagIndex(records=[]),
        llm_provider=prov,
    )
    turn = agent.reply("c_tpd", "Persona_A", "todo bien?", extract_memory=False)
    assert turn.response.text == "todo tranqui por aca"
    assert turn.used_model == "openai/gpt-oss-20b"
    assert requested_models == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    # TPD debe fallar rápido sin bloquear el hilo en time.sleep
    assert sleep_calls == []
