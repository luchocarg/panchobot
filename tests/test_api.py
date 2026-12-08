"""Tests de contrato HTTP FastAPI + RBAC de 3 contextos (Hito 1.5)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.llm import OpenAICompatibleProvider
from panchobot.agent.models import PersonaPhrasePool
from panchobot.api.app import create_app
from panchobot.commands.access import AccessController
from panchobot.config import Settings
from panchobot.memory.rag import StyleRagIndex
from panchobot.memory.store import MemoryStore
from panchobot.stickers.models import StickerCatalog, StickerEntry, StickerVisionAnalysis


class _Clock:
    def __init__(self, value: float = 1000.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


def _build_test_client(tmp_path: Path) -> tuple[TestClient, list[dict[str, object]], _Clock]:
    # Crear un sticker .webp sintético real en disco
    stk_dir = tmp_path / "processed" / "stickers"
    stk_dir.mkdir(parents=True)
    stk_file = stk_dir / "stk_0001.webp"
    Image.new("RGBA", (64, 64), (40, 120, 220, 255)).save(stk_file, format="WEBP")

    settings = Settings(
        _env_file=None,
        llm_provider="openai_compat",
        llm_api_key="test_key",
        llm_chat_model="openai/gpt-oss-120b",
        llm_lite_model="openai/gpt-oss-20b",
        target_person_name="Pancho",
        data_dir=tmp_path,
        admin_group_id="grp_admin@g.us",
        general_group_id="grp_general@g.us",
        owner_jid="56900000001@s.whatsapp.net",
        non_admin_cooldown_seconds=30,
    )

    llm_calls: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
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
                                    "text": "wena, sale flex hoy?",
                                    "sticker_id": "stk_0001",
                                    "reasoning": None,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 110, "completion_tokens": 18},
            },
        )

    provider = OpenAICompatibleProvider(
        api_key="test_key",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    memory = MemoryStore(tmp_path / "store" / "memory.db")
    catalog = StickerCatalog(
        total_sends=20,
        unique_stickers=1,
        analyzed_count=1,
        stickers=[
            StickerEntry(
                sticker_id="stk_0001",
                sha256="abc123",
                phash="0000",
                canonical_path="processed/stickers/stk_0001.webp",
                use_count=20,
                analysis=StickerVisionAnalysis(
                    short_label="Sonrisa anime",
                    visual_description="Sonrisa pícara",
                    emotions=["burla"],
                    usage_triggers=["chiste"],
                ),
            )
        ],
    )
    pool = PersonaPhrasePool(
        sticker_done=["ahí tienes el sticker xd"],
        permission_denied=["solo admins pu"],
        cooldown_active=["aguanta un poco xd"],
        bot_silenced=["listo, me callo un rato"],
        bot_activated=["volví xd"],
    )
    agent = PanchobotAgent(
        settings=settings,
        memory_store=memory,
        style_rag=StyleRagIndex(records=[]),
        sticker_catalog=catalog,
        phrase_pool=pool,
        llm_provider=provider,
    )
    clock = _Clock(1000.0)
    access = AccessController(settings=settings, db_path=memory.db_path, clock=clock)
    app = create_app(settings=settings, agent=agent, access_controller=access)
    return TestClient(app), llm_calls, clock


def test_health_admin_sync_and_private_rbac(tmp_path: Path) -> None:
    client, llm_calls, _ = _build_test_client(tmp_path)

    # 1. Health inicial
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["stickers_cataloged"] == 1

    # 2. Privado desde NO-admin -> ignorado por completo (0 tokens!)
    r_priv_denied = client.post(
        "/v1/reply",
        json={
            "chat_id": "56999999999@s.whatsapp.net",
            "chat_type": "private",
            "sender_alias": "Persona_Z",
            "sender_jid": "56999999999@s.whatsapp.net",
            "message": "hola pancho",
        },
    )
    assert r_priv_denied.status_code == 200
    assert r_priv_denied.json()["should_reply"] is False
    assert r_priv_denied.json()["reason"] == "private_non_admin_ignored"
    assert len(llm_calls) == 0

    # 3. Sincronizar miembros del Grupo Admin (rechaza admin_group_id ajeno)
    r_bad_sync = client.post(
        "/v1/admin/sync",
        json={"admin_group_id": "otro@g.us", "member_jids": ["56988888888@s.whatsapp.net"]},
    )
    assert r_bad_sync.status_code == 403

    r_sync = client.post(
        "/v1/admin/sync",
        json={
            "admin_group_id": "grp_admin@g.us",
            "member_jids": ["56988888888@s.whatsapp.net"],
        },
    )
    assert r_sync.status_code == 200
    assert r_sync.json()["synced_count"] == 1
    assert r_sync.json()["total_admins"] == 2  # 1 sincronizado + 1 owner_jid

    # 4. Ahora ese miembro sincronizado SÍ puede hablar por privado
    r_priv_ok = client.post(
        "/v1/reply",
        json={
            "chat_id": "56988888888@s.whatsapp.net",
            "chat_type": "private",
            "sender_alias": "Persona_A",
            "sender_jid": "56988888888@s.whatsapp.net",
            "message": "wena sale flex?",
            "extract_memory": False,
        },
    )
    assert r_priv_ok.status_code == 200
    body = r_priv_ok.json()
    assert body["should_reply"] is True
    assert body["is_admin"] is True
    assert body["sticker_id"] == "stk_0001"
    assert body["sticker_url"] == "/v1/stickers/stk_0001"
    assert len(llm_calls) == 1


def test_general_group_mention_cooldown_and_silence(tmp_path: Path) -> None:
    client, llm_calls, clock = _build_test_client(tmp_path)

    # 1. No-admin sin mención -> ignorado (0 tokens)
    r_nomention = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_general@g.us",
            "chat_type": "general_group",
            "sender_alias": "Persona_B",
            "sender_jid": "56977777777@s.whatsapp.net",
            "is_mentioned": False,
            "message": "hola a todos",
        },
    )
    assert r_nomention.json()["should_reply"] is False
    assert r_nomention.json()["reason"] == "not_mentioned"
    assert len(llm_calls) == 0

    # 2. No-admin CON mención -> responde (1 llamada LLM)
    r_ok = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_general@g.us",
            "chat_type": "general_group",
            "sender_alias": "Persona_B",
            "sender_jid": "56977777777@s.whatsapp.net",
            "is_mentioned": True,
            "message": "pancho sale flex?",
            "extract_memory": False,
        },
    )
    assert r_ok.json()["should_reply"] is True
    assert len(llm_calls) == 1

    # 3. Segundo mensaje inmediato (dentro de 30s) -> cooldown con frase 0-token (0 llamadas extra)
    clock.value += 5.0
    r_cd = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_general@g.us",
            "chat_type": "general_group",
            "sender_alias": "Persona_B",
            "sender_jid": "56977777777@s.whatsapp.net",
            "is_mentioned": True,
            "message": "responde pu",
        },
    )
    assert r_cd.json()["should_reply"] is True
    assert r_cd.json()["reason"] == "cooldown"
    assert r_cd.json()["text"] == "aguanta un poco xd"
    assert len(llm_calls) == 1

    # 4. Silenciar Grupo General -> bloquea a no-admin pero sigue dejando pasar al owner admin
    r_sil = client.post("/v1/admin/silence", json={"silenced": True})
    assert r_sil.status_code == 200
    assert r_sil.json()["general_silenced"] is True
    assert r_sil.json()["confirmation_text"] == "listo, me callo un rato"

    clock.value += 60.0
    r_blocked = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_general@g.us",
            "chat_type": "general_group",
            "sender_alias": "Persona_B",
            "sender_jid": "56977777777@s.whatsapp.net",
            "is_mentioned": True,
            "message": "hola?",
        },
    )
    assert r_blocked.json()["should_reply"] is False
    assert r_blocked.json()["reason"] == "general_silenced"
    assert len(llm_calls) == 1

    # Owner admin sí pasa aunque esté silenciado
    r_owner = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_general@g.us",
            "chat_type": "general_group",
            "sender_alias": "Owner",
            "sender_jid": "56900000001@s.whatsapp.net",
            "is_mentioned": True,
            "message": "prueba admin",
            "extract_memory": False,
        },
    )
    assert r_owner.json()["should_reply"] is True
    assert r_owner.json()["is_admin"] is True
    assert len(llm_calls) == 2


def test_announce_stickers_memory_and_stats_endpoints(tmp_path: Path) -> None:
    client, llm_calls, _ = _build_test_client(tmp_path)

    # 1. Announce pool 0-token -> 0 llamadas LLM
    r_pool = client.post(
        "/v1/announce",
        json={
            "target_chat_id": "grp_general@g.us",
            "kind": "tool_result",
            "phrase_category": "sticker_done",
        },
    )
    assert r_pool.status_code == 200
    assert r_pool.json()["text"] == "ahí tienes el sticker xd"
    assert len(llm_calls) == 0

    # 2. Announce contextual (recordatorio) -> 1 llamada con modelo liviano (20b)
    r_rem = client.post(
        "/v1/announce",
        json={
            "target_chat_id": "grp_general@g.us",
            "kind": "reminder",
            "payload": {"evento": "Torneo ARAM 22hs"},
        },
    )
    assert r_rem.status_code == 200
    assert r_rem.json()["sticker_url"] == "/v1/stickers/stk_0001"
    assert len(llm_calls) == 1
    assert llm_calls[0]["model"] == "openai/gpt-oss-20b"

    # 3. Servir archivo .webp real y rechazar desconocidos
    r_stk = client.get("/v1/stickers/stk_0001")
    assert r_stk.status_code == 200
    assert r_stk.headers["content-type"] == "image/webp"
    assert r_stk.content[:4] == b"RIFF"

    assert client.get("/v1/stickers/stk_9999").status_code == 404

    # 4. Memoria y stats
    client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_admin@g.us",
            "chat_type": "admin_group",
            "sender_alias": "Admin_1",
            "message": "che probando memoria",
            "extract_memory": False,
        },
    )
    r_mem = client.get("/v1/memory/grp_admin@g.us")
    assert r_mem.status_code == 200
    assert len(r_mem.json()["recent_messages"]) == 2

    r_del = client.delete("/v1/memory/grp_admin@g.us/history")
    assert r_del.status_code == 200
    assert r_del.json()["deleted_messages"] == 2

    r_stats = client.get("/v1/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["total_calls"] == 2
