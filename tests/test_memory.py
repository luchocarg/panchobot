"""Tests unitarios para MemoryStore (SQLite) y StyleRagIndex."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from panchobot.ingestion.dataset import export_jsonl
from panchobot.ingestion.models import ContextMessage, ConversationTurn
from panchobot.memory.rag import StyleRagIndex
from panchobot.memory.store import MemoryStore


def test_memory_store_history_facts_and_usage(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    store = MemoryStore(db_path)

    t0 = datetime(2026, 1, 10, 15, 0, 0)
    store.add_message("chat_1", "Persona_A", text="hola che", timestamp=t0)
    store.add_message(
        "chat_1",
        "Pancho",
        text="todo bien?",
        sticker_id="stk_0001",
        is_bot=True,
        timestamp=t0 + timedelta(seconds=10),
    )

    # Reabrir desde disco para verificar persistencia real en SQLite
    reloaded = MemoryStore(db_path)
    recent = reloaded.get_recent_messages("chat_1", limit=10)
    assert len(recent) == 2
    assert recent[0].sender_alias == "Persona_A"
    assert recent[1].is_bot is True
    assert recent[1].sticker_id == "stk_0001"

    # Hechos persistentes con deduplicación y búsqueda vectorial/keyword
    f1 = reloaded.add_fact(
        "chat_1",
        "A Persona_A le encanta jugar al fútbol los viernes",
        subject_alias="Persona_A",
        embedding=[1.0, 0.0, 0.0],
    )
    f1_dup = reloaded.add_fact(
        "chat_1",
        "a persona_a le encanta jugar al fútbol los viernes",
        subject_alias="Persona_A",
    )
    f2 = reloaded.add_fact(
        "chat_1",
        "El grupo suele pedir empanadas cuando hay partido",
        subject_alias="general",
        embedding=[0.0, 1.0, 0.0],
    )
    assert f1 is not None and f1_dup is not None and f2 is not None
    assert f1.fact_id == f1_dup.fact_id
    assert len(reloaded.list_facts("chat_1")) == 2

    hits = reloaded.search_facts(
        "chat_1",
        query_text="jugar fútbol",
        query_embedding=[0.98, 0.02, 0.0],
        top_k=1,
    )
    assert len(hits) == 1
    assert "fútbol" in hits[0].content

    # Tracking de tokens
    reloaded.log_token_usage("chat_1", "gemini-3.5-flash", "chat_reply", 500, 40)
    reloaded.log_token_usage("chat_1", "gemini-3.5-flash-lite", "memory_extract", 200, 15)
    stats = reloaded.get_usage_stats()
    assert stats.total_calls == 2
    assert stats.total_input_tokens == 700
    assert stats.total_output_tokens == 55
    assert stats.by_operation["chat_reply"] == 1


def test_style_rag_index_lexical_and_vector_with_sticker_mapping(tmp_path: Path) -> None:
    t_old = datetime(2022, 5, 1, 20, 0, 0)
    t_new = datetime(2026, 10, 1, 20, 0, 0)

    turns = [
        ConversationTurn(
            turn_id="c1_0001",
            chat_id="grupo_viejo",
            is_group=True,
            timestamp=t_old,
            context=[ContextMessage(sender="Persona_A", text="sale asado el domingo?")],
            target_text="si",  # señal baja sin sticker -> filtrado!
        ),
        ConversationTurn(
            turn_id="c1_0002",
            chat_id="grupo_nuevo",
            is_group=True,
            timestamp=t_new,
            context=[ContextMessage(sender="Persona_A", text="che sale asado este finde?")],
            target_text="re estoy, llevo el fernet de una",
            target_stickers=["grupo_nuevo/STK-001.webp"],
            primary_sticker="grupo_nuevo/STK-001.webp",
        ),
        ConversationTurn(
            turn_id="c1_0003",
            chat_id="dm_nuevo",
            is_group=False,
            timestamp=t_new + timedelta(days=1),
            context=[ContextMessage(sender="Persona_B", text="me fue horrible en el parcial")],
            target_text="uhh bajón mal, ya lo vas a sacar en el recu",
        ),
    ]
    train_path = tmp_path / "train.jsonl"
    export_jsonl(turns, train_path)

    def _fake_embed(texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            v0 = 1.0 if "asado" in low else 0.1
            v1 = 1.0 if "parcial" in low else 0.1
            arr = np.array([v0, v1], dtype=np.float32)
            vecs.append(arr / np.linalg.norm(arr))
        return np.vstack(vecs)

    index = StyleRagIndex.build_from_jsonl(
        train_jsonl=train_path,
        sticker_file_to_id={"grupo_nuevo/STK-001.webp": "stk_0001"},
        embed_fn=_fake_embed,
    )
    assert len(index.records) == 2  # el turno "si" fue filtrado

    index.save(tmp_path / "store")
    loaded = StyleRagIndex.load(tmp_path / "store")

    # Búsqueda solo léxica
    lex_hits = loaded.search("che sale asado", is_group=True, top_k=2)
    assert lex_hits[0].turn_id == "c1_0002"
    assert lex_hits[0].sticker_id == "stk_0001"

    # Búsqueda híbrida con embedding
    vec_hits = loaded.search("parcial facultad", query_embedding=[0.05, 0.99], top_k=1)
    assert vec_hits[0].turn_id == "c1_0003"


def test_style_rag_strongly_prioritizes_last_year(tmp_path: Path) -> None:
    turns = [
        ConversationTurn(
            turn_id="old_turn",
            chat_id="grupo_viejo",
            is_group=True,
            timestamp=datetime(2022, 6, 1, 20, 0, 0),
            context=[ContextMessage(sender="Persona_A", text="sale partidita de lol hoy?")],
            target_text="si dale viejo modismo",
        ),
        ConversationTurn(
            turn_id="recent_turn",
            chat_id="grupo_nuevo",
            is_group=True,
            timestamp=datetime(2026, 11, 15, 20, 0, 0),
            context=[ContextMessage(sender="Persona_A", text="sale partidita de lol hoy?")],
            target_text="re estoy xd modismo actual",
        ),
    ]
    train_path = tmp_path / "train.jsonl"
    export_jsonl(turns, train_path)
    idx = StyleRagIndex.build_from_jsonl(train_path)
    hits = idx.search("sale partidita de lol hoy", top_k=2)
    assert hits[0].turn_id == "recent_turn"
    assert hits[0].score > hits[1].score + 0.15
