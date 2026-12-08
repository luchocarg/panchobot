"""Tests unitarios y de webhook para el puente Evolution API (Hito 2.1)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.llm import OpenAICompatibleProvider
from panchobot.agent.models import PersonaPhrasePool
from panchobot.api.app import create_app
from panchobot.bridge.aliases import JidAliasMapper
from panchobot.bridge.evolution import EvolutionClient
from panchobot.config import Settings
from panchobot.memory.rag import StyleRagIndex
from panchobot.memory.store import MemoryStore
from panchobot.stickers.models import StickerCatalog, StickerEntry, StickerVisionAnalysis


def _make_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (180, 50, 90)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_bridge_client(
    tmp_path: Path,
) -> tuple[TestClient, list[tuple[str, dict[str, object]]], list[dict[str, object]]]:
    stk_dir = tmp_path / "processed" / "stickers"
    stk_dir.mkdir(parents=True)
    Image.new("RGBA", (64, 64), (10, 80, 200, 255)).save(stk_dir / "stk_0001.webp", format="WEBP")

    settings = Settings(
        _env_file=None,
        llm_provider="openai_compat",
        llm_api_key="test_llm",
        llm_chat_model="openai/gpt-oss-120b",
        llm_lite_model="openai/gpt-oss-20b",
        target_person_name="Pancho",
        data_dir=tmp_path,
        admin_group_id="grp_admin@g.us",
        general_group_id="grp_general@g.us",
        owner_jid="56900000001@s.whatsapp.net",
        bot_jid="56900009999@s.whatsapp.net",
        evolution_api_url="http://127.0.0.1:8080",
        evolution_api_key="evo_secret",
        evolution_instance="panchobot",
        evolution_webhook_secret="wh_secret_123",
    )

    llm_calls: list[dict[str, object]] = []
    evo_calls: list[tuple[str, dict[str, object]]] = []

    def _llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        llm_calls.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "text": "wena bro, ahí vamos xd",
                                    "sticker_id": "stk_0001",
                                    "reasoning": None,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 15},
            },
        )

    def _evo_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["apikey"] == "evo_secret"
        path = request.url.path
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        evo_calls.append((path, body))

        if path.startswith("/group/participants/"):
            return httpx.Response(
                200,
                json={
                    "participants": [
                        {
                            "id": "198818532471012@lid",
                            "phoneNumber": "56912345678@s.whatsapp.net",
                        },
                        {"id": "56900000001@s.whatsapp.net"},
                    ]
                },
            )
        if path.startswith("/chat/getBase64FromMediaMessage/"):
            return httpx.Response(
                200,
                json={"base64": _make_png_b64(), "mimetype": "image/png"},
            )
        if path.startswith("/message/sendText/"):
            return httpx.Response(
                200,
                json={"status": "ok", "key": {"id": f"BOT_SENT_{len(evo_calls)}"}},
            )
        return httpx.Response(200, json={"status": "ok"})

    provider = OpenAICompatibleProvider(
        api_key="test_llm",
        http_client=httpx.Client(transport=httpx.MockTransport(_llm_handler)),
    )
    evo_client = EvolutionClient(
        base_url=settings.evolution_api_url,
        api_key=settings.evolution_api_key,
        instance=settings.evolution_instance,
        http_client=httpx.Client(transport=httpx.MockTransport(_evo_handler)),
    )
    memory = MemoryStore(tmp_path / "store" / "memory.db")
    catalog = StickerCatalog(
        total_sends=10,
        unique_stickers=1,
        analyzed_count=1,
        stickers=[
            StickerEntry(
                sticker_id="stk_0001",
                sha256="sha1",
                phash="0000",
                canonical_path="processed/stickers/stk_0001.webp",
                use_count=10,
                analysis=StickerVisionAnalysis(
                    short_label="Sonrisa anime",
                    visual_description="Sonrisa",
                    emotions=["risa"],
                    usage_triggers=["chiste"],
                ),
            )
        ],
    )
    pool = PersonaPhrasePool(
        sticker_done=["ahí tienes el sticker xd"],
        permission_denied=["solo admins pu"],
        cooldown_active=["espera un poco xd"],
    )
    agent = PanchobotAgent(
        settings=settings,
        memory_store=memory,
        style_rag=StyleRagIndex(records=[]),
        sticker_catalog=catalog,
        phrase_pool=pool,
        llm_provider=provider,
    )
    app = create_app(
        settings=settings,
        agent=agent,
        evolution_client=evo_client,
        enable_scheduler=False,
    )
    return TestClient(app), evo_calls, llm_calls


def test_jid_alias_mapper_and_sanitization(tmp_path: Path) -> None:
    mapper = JidAliasMapper(tmp_path / "jid_aliases.json")
    a1 = mapper.get_alias("56912345678@s.whatsapp.net")
    a2 = mapper.get_alias("56987654321@s.whatsapp.net")
    assert a1 == "Persona_WA_001"
    assert a2 == "Persona_WA_002"

    # Reabrir desde disco mantiene consistencia
    mapper2 = JidAliasMapper(tmp_path / "jid_aliases.json")
    assert mapper2.get_alias("56912345678@s.whatsapp.net") == "Persona_WA_001"

    sanitized = mapper.sanitize_incoming_text(
        "llamame al +56 9 1234-5678 o escribe a demo@example.com"
    )
    assert "1234-5678" not in sanitized
    assert "demo@example.com" not in sanitized
    assert "[TELEFONO]" in sanitized
    assert "[EMAIL]" in sanitized

    # !musica preserva su URL intacta
    music_cmd = mapper.sanitize_incoming_text("!musica https://youtube.com/watch?v=12345")
    assert music_cmd == "!musica https://youtube.com/watch?v=12345"


def test_evolution_webhook_auth_whitelist_sync_and_media_sticker(tmp_path: Path) -> None:
    client, evo_calls, llm_calls = _build_bridge_client(tmp_path)
    headers = {"x-webhook-secret": "wh_secret_123"}

    # 1. Secret incorrecto -> 401
    r_unauth = client.post("/v1/webhooks/evolution", json={"event": "messages.upsert"})
    assert r_unauth.status_code == 401

    # 2. Grupo fuera de lista blanca -> ignorado (0 tokens)
    r_other = client.post(
        "/v1/webhooks/evolution",
        headers=headers,
        json={
            "event": "messages.upsert",
            "data": {
                "key": {"remoteJid": "grupo_desconocido@g.us", "fromMe": False},
                "message": {"conversation": "hola pancho"},
            },
        },
    )
    assert r_other.json()["status"] == "ignored"
    assert r_other.json()["reason"] == "group_not_whitelisted"
    assert len(llm_calls) == 0

    # 3. GROUP_PARTICIPANTS_UPDATE en Grupo Admin sincroniza admins automáticamente
    r_sync = client.post(
        "/v1/webhooks/evolution",
        headers=headers,
        json={
            "event": "GROUP_PARTICIPANTS_UPDATE",
            "data": {"id": "grp_admin@g.us"},
        },
    )
    assert r_sync.status_code == 200
    assert r_sync.json()["status"] == "synced"
    assert r_sync.json()["synced_count"] == 3  # @lid + phoneNumber + owner

    # 4. Privado desde el miembro recién sincronizado -> responde texto + sticker .webp
    r_priv = client.post(
        "/v1/webhooks/evolution",
        headers=headers,
        json={
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "56912345678@s.whatsapp.net",
                    "fromMe": False,
                    "id": "MSG001",
                },
                "message": {"conversation": "wena pancho, sale flex?"},
            },
        },
    )
    assert r_priv.json()["status"] == "replied"
    assert len(llm_calls) == 1

    # 4b. Reenvío duplicado del mismo MSG001 -> ignorado con 0 llamadas LLM extra
    r_dup = client.post(
        "/v1/webhooks/evolution",
        headers=headers,
        json={
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "56912345678@s.whatsapp.net",
                    "fromMe": False,
                    "id": "MSG001",
                },
                "message": {"conversation": "wena pancho, sale flex?"},
            },
        },
    )
    assert r_dup.json()["status"] == "ignored"
    assert r_dup.json()["reason"] == "duplicate_message_id"
    assert len(llm_calls) == 1
    # Verificar que el JID real NO se filtró al LLM (solo Persona_WA_001)
    sent_to_llm = json.dumps(llm_calls[0])
    assert "56912345678" not in sent_to_llm
    assert "Persona_WA_001" in sent_to_llm

    evo_paths = [p for p, _ in evo_calls]
    assert "/chat/sendPresence/panchobot" in evo_paths
    assert "/message/sendText/panchobot" in evo_paths
    assert "/message/sendSticker/panchobot" in evo_paths

    # 5. !sticker con imagen en Grupo General (no-admin) -> 0 tokens LLM + envía .webp generado
    evo_calls.clear()
    r_stk = client.post(
        "/v1/webhooks/evolution",
        headers=headers,
        json={
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "grp_general@g.us",
                    "participant": "56955555555@s.whatsapp.net",
                    "fromMe": False,
                    "id": "MSG002",
                },
                "message": {
                    "imageMessage": {"caption": "!sticker", "mimetype": "image/png"}
                },
            },
        },
    )
    assert r_stk.json()["status"] == "replied"
    assert r_stk.json()["mode"] == "command"
    assert len(llm_calls) == 1  # sin llamadas nuevas al LLM
    assert any(p == "/message/sendSticker/panchobot" for p, _ in evo_calls)

    # 6. !anunciar desde Grupo Admin -> entrega inmediata al Grupo General vía outbox
    evo_calls.clear()
    r_ann = client.post(
        "/v1/webhooks/evolution",
        headers=headers,
        json={
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "grp_admin@g.us",
                    "participant": "56900000001@s.whatsapp.net",
                    "fromMe": False,
                    "id": "MSG003",
                },
                "message": {"conversation": "!anunciar torneo hoy 22hs"},
            },
        },
    )
    assert r_ann.json()["status"] == "replied"
    general_sends = [
        body for path, body in evo_calls if path == "/message/sendText/panchobot"
        and body.get("number") == "grp_general@g.us"
    ]
    assert len(general_sends) == 1
    assert client.get("/v1/outbox").json() == []

    # 7. Error del LLM -> devuelve 200 controlado y limpia presencia ("paused")
    evo_calls.clear()

    def _boom(*_args, **_kwargs):
        raise RuntimeError("rate_limit_exceeded")

    client.app.state.agent.reply = _boom  # type: ignore[attr-defined]
    r_err = client.post(
        "/v1/webhooks/evolution",
        headers=headers,
        json={
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "56912345678@s.whatsapp.net",
                    "fromMe": False,
                    "id": "MSG004",
                },
                "message": {"conversation": "seguis vivo?"},
            },
        },
    )
    assert r_err.status_code == 200
    assert r_err.json()["status"] == "error"
    presences = [
        body.get("presence")
        for path, body in evo_calls
        if path == "/chat/sendPresence/panchobot"
    ]
    assert presences == ["composing", "paused"]


def test_passive_group_memory_quotes_mentions_and_startup_sync(tmp_path: Path) -> None:
    client, evo_calls, llm_calls = _build_bridge_client(tmp_path)
    headers = {"x-webhook-secret": "wh_secret_123"}

    # Usar context manager para ejecutar el lifespan (auto-sync inicial de admins)
    with client:
        assert client.get("/health").json()["synced_admins"] == 3

        # 1. Mensaje en Grupo Admin SIN mención -> 0 tokens, pero guardado en memoria pasiva
        r_admin_passive = client.post(
            "/v1/webhooks/evolution",
            headers=headers,
            json={
                "event": "messages.upsert",
                "data": {
                    "key": {
                        "remoteJid": "grp_admin@g.us",
                        "participant": "198818532471012@lid",
                        "fromMe": False,
                        "id": "ADM_001",
                    },
                    "message": {"conversation": "che organizamos asado el sabado a las 21"},
                },
            },
        )
        assert r_admin_passive.json()["status"] == "ignored"
        assert r_admin_passive.json()["reason"] == "not_mentioned"
        assert r_admin_passive.json()["saved_passive"] is True
        assert len(llm_calls) == 0

        # 2. Otro usuario cita un mensaje anterior (contextInfo top-level Evolution v2.3)
        #    y menciona a "panchobot" -> el LLM recibe TANTO el historial pasivo COMO la cita
        r_quote_mention = client.post(
            "/v1/webhooks/evolution",
            headers=headers,
            json={
                "event": "messages.upsert",
                "data": {
                    "key": {
                        "remoteJid": "grp_admin@g.us",
                        "participant": "56900000001@s.whatsapp.net",
                        "fromMe": False,
                        "id": "ADM_002",
                    },
                    "message": {"conversation": "panchobot vos llevas el carbon?"},
                    "contextInfo": {
                        "stanzaId": "ADM_001",
                        "participant": "198818532471012@lid",
                        "quotedMessage": {
                            "conversation": "che organizamos asado el sabado a las 21"
                        },
                    },
                },
            },
        )
        assert r_quote_mention.json()["status"] == "replied"
        assert len(llm_calls) == 1
        sent_prompt = json.dumps(llm_calls[0], ensure_ascii=False)
        assert "asado el sabado a las 21" in sent_prompt
        assert "[Respondiendo a Persona_WA_" in sent_prompt
        # No debe filtrarse ningún JID real al LLM
        assert "198818532471012" not in sent_prompt
        assert "56900000001" not in sent_prompt

        # 3. Responder directamente al mensaje recién enviado por el bot usando solo stanzaId
        #    (simulando participant @lid distinto al phone JID) -> dispara respuesta sin nombrarlo
        bot_sent_ids = list(client.app.state.webhook_handler._bot_sent_ids.keys())
        assert len(bot_sent_ids) == 1
        bot_msg_id = bot_sent_ids[0]

        r_reply_bot = client.post(
            "/v1/webhooks/evolution",
            headers=headers,
            json={
                "event": "messages.upsert",
                "data": {
                    "key": {
                        "remoteJid": "grp_admin@g.us",
                        "participant": "198818532471012@lid",
                        "fromMe": False,
                        "id": "ADM_003",
                    },
                    "message": {"conversation": "dale buenisimo entonces"},
                    "contextInfo": {
                        "stanzaId": bot_msg_id,
                        "participant": "999999999999999@lid",
                        "quotedMessage": {"conversation": "wena bro, ahí vamos xd"},
                    },
                },
            },
        )
        assert r_reply_bot.json()["status"] == "replied"
        assert len(llm_calls) == 2
        assert "[Respondiendo a Pancho:" in json.dumps(llm_calls[1], ensure_ascii=False)

        # 4. Grupo General: mensaje pasivo guardado -> !resumen lo incluye
        r_gen_passive = client.post(
            "/v1/webhooks/evolution",
            headers=headers,
            json={
                "event": "messages.upsert",
                "data": {
                    "key": {
                        "remoteJid": "grp_general@g.us",
                        "participant": "56955555555@s.whatsapp.net",
                        "fromMe": False,
                        "id": "GEN_001",
                    },
                    "message": {"conversation": "alguien juega ranked de lol hoy?"},
                },
            },
        )
        assert r_gen_passive.json()["saved_passive"] is True
        mem_gen = client.get("/v1/memory/grp_general@g.us").json()["recent_messages"]
        assert len(mem_gen) == 1
        assert "ranked de lol" in mem_gen[0]["text"]
