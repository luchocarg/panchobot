"""Tests unitarios y de API para Hitos 2.2 y 2.3 (comandos !, tools, eventos y scheduler)."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.llm import OpenAICompatibleProvider
from panchobot.agent.models import PersonaPhrasePool
from panchobot.api.app import create_app
from panchobot.commands.access import AccessController
from panchobot.commands.router import CommandRouter
from panchobot.config import Settings
from panchobot.memory.rag import StyleRagIndex
from panchobot.memory.store import MemoryStore
from panchobot.tools.ai_tools import transcribe_audio_bytes
from panchobot.tools.events import EventReminderStore, parse_schedule_expression
from panchobot.tools.group_utils import format_countdown, pick_random_option
from panchobot.tools.media import TempMediaStore, convert_image_to_sticker_webp


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), (20, 160, 90)).save(buf, format="PNG")
    return buf.getvalue()


def _build_full_client(
    tmp_path: Path,
) -> tuple[TestClient, list[dict[str, object]], EventReminderStore]:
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
                                    "text": "ahí quedó listo xd",
                                    "sticker_id": None,
                                    "reasoning": None,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 90, "completion_tokens": 12},
            },
        )

    provider = OpenAICompatibleProvider(
        api_key="test_key",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    memory = MemoryStore(tmp_path / "store" / "memory.db")
    pool = PersonaPhrasePool(
        sticker_done=["toma tu sticker xd"],
        permission_denied=["solo admins pu"],
        cooldown_active=["espera un poco xd"],
        generic_error=["se rompió algo xd"],
        sorteo_intro=["salió ganador: {result}"],
        bot_silenced=["me callo en el general"],
        bot_activated=["volví al general xd"],
    )
    agent = PanchobotAgent(
        settings=settings,
        memory_store=memory,
        style_rag=StyleRagIndex(records=[]),
        phrase_pool=pool,
        llm_provider=provider,
    )
    access = AccessController(settings=settings, db_path=memory.db_path)
    events = EventReminderStore(db_path=memory.db_path)
    media_store = TempMediaStore(base_dir=tmp_path / "store" / "tmp_media")

    def _fake_download(url: str, max_dur: int) -> tuple[bytes, str, float | None]:
        return b"ID3fake_mp3_bytes", "Cancion Demo - Test", 180.0

    def _fake_transcribe(data: bytes, filename: str, cfg: Settings, content_type: str = "") -> str:
        return "che nos juntamos a las diez para el aram"

    router = CommandRouter(
        settings=settings,
        agent=agent,
        access=access,
        events=events,
        media_store=media_store,
        audio_downloader=_fake_download,
        audio_transcriber=_fake_transcribe,
    )
    app = create_app(
        settings=settings,
        agent=agent,
        access_controller=access,
        event_store=events,
        media_store=media_store,
        command_router=router,
        enable_scheduler=False,
    )
    return TestClient(app), llm_calls, events


def test_deterministic_helpers_and_sticker_conversion() -> None:
    webp = convert_image_to_sticker_webp(_make_png_bytes())
    assert webp[:4] == b"RIFF"
    with Image.open(io.BytesIO(webp)) as im:
        assert im.size == (512, 512)

    winner, opts = pick_random_option("pizza | sushi | hamburguesa")
    assert winner in opts
    assert len(opts) == 3

    now = datetime(2026, 12, 8, 14, 0, tzinfo=UTC)
    dt, title = parse_schedule_expression("en 30m torneo aram", now=now)
    assert dt == now + timedelta(minutes=30)
    assert title == "torneo aram"
    assert "30 min" in format_countdown(dt, now)

    dt2, title2 = parse_schedule_expression("2026-12-10 21:00 asado", now=now)
    assert dt2.day == 10 and dt2.hour == 21
    assert title2 == "asado"


def test_transcribe_audio_bytes_groq_whisper_mock() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/audio/transcriptions")
        return httpx.Response(200, json={"text": "hola mundo desde audio"})

    cfg = Settings(
        _env_file=None,
        llm_provider="openai_compat",
        llm_base_url="https://api.groq.com/openai/v1",
        llm_api_key="gsk_fake",
    )
    txt = transcribe_audio_bytes(
        b"OggSfake",
        "nota.ogg",
        cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    assert txt == "hola mundo desde audio"


def test_public_commands_and_non_admin_restrictions(tmp_path: Path) -> None:
    client, llm_calls, _ = _build_full_client(tmp_path)

    # 1. Privado no-admin incluso con !sorteo -> ignorado (0 tokens)
    r_priv = client.post(
        "/v1/reply",
        json={
            "chat_id": "569999@s.whatsapp.net",
            "chat_type": "private",
            "sender_alias": "Persona_Z",
            "sender_jid": "569999@s.whatsapp.net",
            "message": "!sorteo a | b",
        },
    )
    assert r_priv.json()["should_reply"] is False
    assert len(llm_calls) == 0

    # 2. Grupo general no-admin: !sorteo funciona con 0 tokens
    r_sorteo = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_general@g.us",
            "chat_type": "general_group",
            "sender_alias": "Persona_A",
            "sender_jid": "569111@s.whatsapp.net",
            "message": "!sorteo pizza | sushi",
        },
    )
    assert r_sorteo.status_code == 200
    assert "salió ganador:" in r_sorteo.json()["text"]
    assert len(llm_calls) == 0

    # 3. Grupo general no-admin: comandos exclusivos de admin bloqueados con 0 tokens
    blocked_cmds = [
        "!evento en 1h test",
        "!recordar en 10m algo",
        "!resumen",
        "!stats",
        "!anunciar hola",
    ]
    for blocked_cmd in blocked_cmds:
        r_den = client.post(
            "/v1/reply",
            json={
                "chat_id": "grp_general@g.us",
                "chat_type": "general_group",
                "sender_alias": "Persona_B",
                "sender_jid": "569222@s.whatsapp.net",
                "message": blocked_cmd,
            },
        )
        assert r_den.json()["reason"] == "permission_denied"
        assert r_den.json()["text"] == "solo admins pu"
    assert len(llm_calls) == 0

    # 4. Grupo general no-admin: !sticker vía multipart (0 tokens) + descarga .webp
    r_stk = client.post(
        "/v1/command/media",
        data={
            "chat_id": "grp_general@g.us",
            "chat_type": "general_group",
            "sender_alias": "Persona_C",
            "sender_jid": "569333@s.whatsapp.net",
            "message": "!sticker",
        },
        files={"file": ("foto.png", _make_png_bytes(), "image/png")},
    )
    assert r_stk.status_code == 200
    assert r_stk.json()["text"] == "toma tu sticker xd"
    media_url = r_stk.json()["media_url"]
    assert media_url.startswith("/v1/media/")
    assert len(llm_calls) == 0

    r_dl = client.get(media_url)
    assert r_dl.status_code == 200
    assert r_dl.headers["content-type"] == "image/webp"

    # 5. !musica <url> -> descarga mp3 + comentario vía modelo liviano (1 llamada)
    r_mus = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_general@g.us",
            "chat_type": "general_group",
            "sender_alias": "Persona_D",
            "sender_jid": "569444@s.whatsapp.net",
            "message": "!musica https://example.com/song",
        },
    )
    assert r_mus.status_code == 200
    assert r_mus.json()["media_type"] == "audio/mpeg"
    assert client.get(r_mus.json()["media_url"]).status_code == 200
    assert len(llm_calls) == 1
    assert llm_calls[0]["model"] == "openai/gpt-oss-20b"


def test_admin_events_scheduler_outbox_announce_transcribe_and_resumen(tmp_path: Path) -> None:
    client, llm_calls, events = _build_full_client(tmp_path)

    # 1. Desde Grupo Admin, crear evento apuntando al Grupo General (--grupo general)
    past_str = (datetime.now(UTC) - timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M")
    r_ev = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_admin@g.us",
            "chat_type": "admin_group",
            "sender_alias": "Admin_1",
            "sender_jid": "56900000001@s.whatsapp.net",
            "message": f"!evento {past_str} Torneo ARAM --grupo general",
        },
    )
    assert r_ev.status_code == 200
    upcoming = client.get("/v1/events", params={"chat_id": "grp_general@g.us"}).json()
    assert len(upcoming) == 1
    assert upcoming[0]["title"] == "Torneo ARAM"

    # 2. Scheduler tick dispara el evento vencido a /v1/outbox para el Grupo General
    fired = client.post("/v1/scheduler/tick").json()
    assert len(fired) == 1
    assert fired[0]["target_chat_id"] == "grp_general@g.us"

    outbox = client.get("/v1/outbox").json()
    assert len(outbox) == 1
    ack = client.post(f"/v1/outbox/{outbox[0]['outbox_id']}/ack")
    assert ack.status_code == 200
    assert client.get("/v1/outbox").json() == []

    # 3. !anunciar desde Grupo Admin -> encola broadcast al Grupo General
    r_ann = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_admin@g.us",
            "chat_type": "admin_group",
            "sender_alias": "Admin_1",
            "message": "!anunciar hoy se juega flex a las 22",
        },
    )
    assert r_ann.status_code == 200
    assert r_ann.json()["enqueued_outbox_id"] is not None
    assert len(events.list_pending_outbox()) == 1

    # 4. !transcribir (solo admin) vía multipart
    r_tr = client.post(
        "/v1/command/media",
        data={
            "chat_id": "grp_admin@g.us",
            "chat_type": "admin_group",
            "sender_alias": "Admin_1",
            "message": "!transcribir",
        },
        files={"file": ("nota.ogg", b"OggSfake", "audio/ogg")},
    )
    assert r_tr.status_code == 200
    assert "nos juntamos a las diez" in r_tr.json()["text"]

    # 5. !resumen + !silenciar + !activar + !stats
    r_res = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_admin@g.us",
            "chat_type": "admin_group",
            "sender_alias": "Admin_1",
            "message": "!resumen 10",
        },
    )
    assert r_res.status_code == 200

    r_sil = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_admin@g.us",
            "chat_type": "admin_group",
            "sender_alias": "Admin_1",
            "message": "!silenciar",
        },
    )
    assert r_sil.json()["text"] == "me callo en el general"

    r_stats = client.post(
        "/v1/reply",
        json={
            "chat_id": "grp_admin@g.us",
            "chat_type": "admin_group",
            "sender_alias": "Admin_1",
            "message": "!stats",
        },
    )
    assert "Llamadas LLM:" in r_stats.json()["text"]
    assert len(llm_calls) >= 3
