"""Tests unitarios para perfil de estilo, pool 0-token y PanchobotAgent."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.models import (
    AgentResponse,
    AnnouncementRequest,
    ExtractedFactItem,
    ExtractedFactsResponse,
)
from panchobot.agent.profile import (
    build_default_phrase_pool,
    compute_style_stats,
    render_persona_profile_markdown,
)
from panchobot.config import Settings
from panchobot.ingestion.dataset import export_jsonl
from panchobot.ingestion.models import ChatMessage, ContextMessage, ConversationTurn
from panchobot.memory.rag import StyleRagIndex
from panchobot.memory.store import MemoryStore
from panchobot.stickers.models import StickerCatalog, StickerEntry, StickerVisionAnalysis


class _FakeAgentModels:
    def __init__(self, reply_sticker_id: str | None = "stk_0001") -> None:
        self.reply_sticker_id = reply_sticker_id
        self.calls: list[dict[str, object]] = []

    def generate_content(self, model: str, contents: object, config: object) -> object:
        schema = getattr(config, "response_schema", None)
        self.calls.append({"model": model, "schema": schema})
        usage = SimpleNamespace(prompt_token_count=120, candidates_token_count=25)

        if schema is ExtractedFactsResponse:
            return SimpleNamespace(
                parsed=ExtractedFactsResponse(
                    facts=[
                        ExtractedFactItem(
                            subject_alias="Persona_A",
                            content="Persona_A se mudó a Córdoba esta semana",
                            importance=2.0,
                        )
                    ]
                ),
                usage_metadata=usage,
            )

        return SimpleNamespace(
            parsed=AgentResponse(
                text="uhh qué buena onda che jaja",
                sticker_id=self.reply_sticker_id,
                reasoning="tono relajado y sticker acorde",
            ),
            usage_metadata=usage,
        )


class _FakeClient:
    def __init__(self, reply_sticker_id: str | None = "stk_0001") -> None:
        self.models = _FakeAgentModels(reply_sticker_id=reply_sticker_id)


def test_compute_style_stats_and_profile_markdown(tmp_path: Path) -> None:
    t0 = datetime(2026, 3, 1, 18, 0, 0)
    msgs = [
        ChatMessage(
            chat_id="g1",
            is_group=True,
            timestamp=t0,
            sender="Target",
            is_target=True,
            text="che re pinta salir hoy jaja",
        ),
        ChatMessage(
            chat_id="g1",
            is_group=True,
            timestamp=t0 + timedelta(seconds=10),
            sender="Target",
            is_target=True,
            text="avisen dónde nos juntamos?",
        ),
        ChatMessage(
            chat_id="g1",
            is_group=True,
            timestamp=t0 + timedelta(seconds=20),
            sender="Target",
            is_target=True,
            sticker_file="STK-1.webp",
        ),
        ChatMessage(
            chat_id="g1",
            is_group=True,
            timestamp=t0 + timedelta(seconds=30),
            sender="Persona_A",
            is_target=False,
            text="mensaje de otra persona que no cuenta",
        ),
    ]
    jsonl = tmp_path / "messages_anonymized.jsonl"
    export_jsonl(msgs, jsonl)

    stats = compute_style_stats(jsonl)
    assert stats.total_messages == 3
    assert stats.text_messages == 2
    assert stats.sticker_messages == 1
    assert stats.lowercase_start_pct == 100.0
    assert stats.dominant_laugh == "jaja"

    md = render_persona_profile_markdown(stats, target_name="Pancho")
    assert "Pancho" in md
    assert "jaja" in md
    pool = build_default_phrase_pool(stats)
    assert len(pool.sticker_done) >= 4
    assert len(pool.permission_denied) >= 4


def test_agent_reply_validates_stickers_and_extracts_memory(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, target_person_name="Pancho", data_dir=tmp_path)
    memory = MemoryStore(tmp_path / "store" / "memory.db")

    train_turns = [
        ConversationTurn(
            turn_id="t1",
            chat_id="g1",
            is_group=True,
            timestamp=datetime(2026, 4, 1, 19, 0, 0),
            context=[ContextMessage(sender="Persona_A", text="me mudé de ciudad")],
            target_text="uhh qué buena onda che",
        )
    ]
    train_path = tmp_path / "processed" / "train.jsonl"
    export_jsonl(train_turns, train_path)
    rag = StyleRagIndex.build_from_jsonl(train_path)

    catalog = StickerCatalog(
        total_sends=10,
        unique_stickers=1,
        analyzed_count=1,
        stickers=[
            StickerEntry(
                sticker_id="stk_0001",
                sha256="abc",
                phash="0000",
                canonical_path="processed/stickers/stk_0001.webp",
                use_count=10,
                analysis=StickerVisionAnalysis(
                    short_label="Perrito feliz",
                    visual_description="Perrito sonriendo",
                    emotions=["alegría"],
                    usage_triggers=["buenas noticias"],
                ),
            )
        ],
    )

    fake_client = _FakeClient(reply_sticker_id="stk_0001")
    agent = PanchobotAgent(
        settings=settings,
        memory_store=memory,
        style_rag=rag,
        sticker_catalog=catalog,
        client=fake_client,  # type: ignore[arg-type]
    )

    result = agent.reply(
        chat_id="grupo_general",
        sender_alias="Persona_A",
        message="che les cuento que me mudé a Córdoba esta semana!",
        is_group=True,
    )
    assert result.response.text == "uhh qué buena onda che jaja"
    assert result.response.sticker_id == "stk_0001"
    assert result.sticker_path is not None and result.sticker_path.endswith("stk_0001.webp")
    assert len(result.extracted_facts) == 1
    assert "Córdoba" in result.extracted_facts[0]

    # Verificar que el historial y el hecho quedaron en SQLite
    assert len(memory.get_recent_messages("grupo_general")) == 2
    assert len(memory.list_facts("grupo_general")) == 1
    assert memory.get_usage_stats().total_calls == 2

    # Si el modelo alucina un sticker_id inexistente, el agente lo sanitiza a None
    bad_client = _FakeClient(reply_sticker_id="stk_9999_inventado")
    agent_bad = PanchobotAgent(
        settings=settings,
        memory_store=memory,
        style_rag=rag,
        sticker_catalog=catalog,
        client=bad_client,  # type: ignore[arg-type]
    )
    res_bad = agent_bad.reply(
        chat_id="grupo_general",
        sender_alias="Persona_A",
        message="jaja ok",  # corto -> no gasta llamada en extraer memoria
        extract_memory=True,
    )
    assert res_bad.response.sticker_id is None
    assert res_bad.sticker_path is None
    assert len(bad_client.models.calls) == 1  # solo chat_reply, sin memory_extract


def test_agent_announce_hybrid_zero_token_pool_vs_flash_lite(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, target_person_name="Pancho", data_dir=tmp_path)
    memory = MemoryStore(tmp_path / "store" / "memory.db")
    rag = StyleRagIndex(records=[])
    fake_client = _FakeClient(reply_sticker_id=None)

    from panchobot.agent.models import PersonaPhrasePool

    pool = PersonaPhrasePool(
        permission_denied=["eh pará, eso es solo para admins"],
        sorteo_intro=["salió elegido: {result}"],
    )
    agent = PanchobotAgent(
        settings=settings,
        memory_store=memory,
        style_rag=rag,
        phrase_pool=pool,
        client=fake_client,  # type: ignore[arg-type]
    )

    # 1) Pool 0-token: NO debe invocar a Gemini
    r_denied = agent.announce(
        AnnouncementRequest(
            chat_id="grupo_general",
            kind="tool_result",
            phrase_category="permission_denied",
        )
    )
    assert r_denied.text == "eh pará, eso es solo para admins"
    assert len(fake_client.models.calls) == 0

    r_sorteo = agent.announce(
        AnnouncementRequest(
            chat_id="grupo_general",
            kind="tool_result",
            phrase_category="sorteo_intro",
            payload={"result": "Pizza"},
        )
    )
    assert r_sorteo.text == "salió elegido: Pizza"
    assert len(fake_client.models.calls) == 0

    # 2) Aviso contextual (recordatorio) -> usa gemini_lite_model (1 llamada)
    r_rem = agent.announce(
        AnnouncementRequest(
            chat_id="grupo_general",
            kind="reminder",
            payload={"title": "Asado el viernes a las 21"},
        )
    )
    assert r_rem.text is not None
    assert len(fake_client.models.calls) == 1
    assert fake_client.models.calls[0]["model"] == settings.gemini_lite_model
