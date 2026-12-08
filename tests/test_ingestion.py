"""Tests unitarios del Hito 1.1 (parser, anonimizador, turnos y exportación JSONL)."""

from __future__ import annotations

import json
from pathlib import Path

from panchobot.config import Settings
from panchobot.ingestion.anonymizer import TARGET_CANONICAL_ALIAS, ChatAnonymizer
from panchobot.ingestion.cli import run_ingestion
from panchobot.ingestion.dataset import build_turns, split_temporal_train_val
from panchobot.ingestion.parser import detect_date_order, parse_whatsapp_file, parse_whatsapp_text

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_parse_group_fixture_android_24h() -> None:
    msgs = parse_whatsapp_file(
        FIXTURES_DIR / "chat_group_sample.txt",
        chat_id="grupo_demo",
        target_names=["Pancho"],
    )
    # 1 línea de sistema filtrada -> 8 mensajes reales
    assert len(msgs) == 8
    assert all(m.is_group for m in msgs)

    # Mensaje con sticker .webp
    sticker_msg = msgs[4]
    assert sticker_msg.is_target is True
    assert sticker_msg.sticker_file == "STK-20240512-WA0001.webp"
    assert sticker_msg.text == ""

    # Mensaje multilínea con PII
    multiline_msg = msgs[5]
    assert multiline_msg.sender == "Martín"
    assert "y vemos bien" in multiline_msg.text

    # Multimedia omitido
    omitted_msg = msgs[7]
    assert omitted_msg.has_omitted_media is True
    assert omitted_msg.text == ""


def test_parse_dm_fixture_ios_12h() -> None:
    msgs = parse_whatsapp_file(
        FIXTURES_DIR / "chat_dm_sample.txt",
        chat_id="dm_demo",
        target_names=["Pancho"],
    )
    assert len(msgs) == 5
    assert all(not m.is_group for m in msgs)
    assert msgs[0].timestamp.hour == 21
    assert msgs[0].timestamp.minute == 15
    assert msgs[2].sticker_file == "00000004-STICKER-2024-05-14-21-16-25.webp"
    assert msgs[2].is_target is True


def test_parse_mdy_and_special_sticker_variants() -> None:
    sample = "\n".join(
        [
            "Encabezado suelto sin fecha",
            "[6/27/26, 2:20:55 AM] - Mensaje de sistema",
            "[6/27/26, 2:21:00 AM] Diego: hola <Se editó este mensaje.>",
            "[6/27/26, 2:21:10 AM] Pancho Viejo: \u200eSTK-20250315-WA0236.was (archivo adjunto)",
            "[6/27/26, 2:21:20 AM] Pancho Viejo: \u200eSTK-20231121-WA0036 (archivo adjunto)",
            "[6/27/26, 2:21:30 AM] Diego: Se eliminó este mensaje.",
            "[6/27/26, 2:21:40 AM] Diego: IMG-20260627-WA0001.jpg (archivo adjunto)",
        ]
    )
    assert detect_date_order(sample.splitlines()) == "mdy"
    msgs = parse_whatsapp_text(sample, chat_id="mdy_chat", target_names=["Pancho Viejo"])
    assert len(msgs) == 5
    assert msgs[0].timestamp.year == 2026
    assert msgs[0].timestamp.month == 6
    assert msgs[0].timestamp.day == 27
    assert msgs[0].timestamp.hour == 2
    assert msgs[0].text == "hola"
    assert msgs[1].sticker_file == "STK-20250315-WA0236.was"
    assert msgs[2].sticker_file == "STK-20231121-WA0036"
    assert msgs[3].is_deleted is True
    assert msgs[4].has_omitted_media is True


def test_anonymizer_removes_names_and_pii() -> None:
    sample = "\n".join(
        [
            "12/05/2024, 18:05 - Martín Gómez: che @Sofía llamame al +54 9 11 5555-0199",
            "12/05/2024, 18:06 - Sofía: mi mail sofia.test@example.com y https://meet.google.com/abc",
            (
                "12/05/2024, 18:07 - Pancho: dale Martín ahí le aviso a @5491144443333 "
                "y paso CBU 0000003100012345678901"
            ),
            "12/05/2024, 18:08 - Pancho 2: jaja re si",
        ]
    )
    msgs = parse_whatsapp_text(sample, chat_id="priv_test", target_names=["Pancho", "Pancho 2"])
    anon = ChatAnonymizer(target_names=["Pancho", "Pancho 2"])
    cleaned = anon.anonymize_messages(msgs)

    senders = [m.sender for m in cleaned]
    assert senders[2] == TARGET_CANONICAL_ALIAS
    assert senders[3] == TARGET_CANONICAL_ALIAS
    assert senders[0].startswith("Persona_")
    assert senders[1].startswith("Persona_")
    assert senders[0] != senders[1]

    all_text = "\n".join(f"{m.sender}: {m.text}" for m in cleaned)
    for forbidden in [
        "Martín",
        "Gómez",
        "Sofía",
        "5555-0199",
        "sofia.test@example.com",
        "meet.google.com",
        "5491144443333",
        "0000003100012345678901",
    ]:
        assert forbidden not in all_text

    assert "[TELEFONO]" in all_text
    assert "[EMAIL]" in all_text
    assert "[URL]" in all_text
    assert "[DATO_SENSIBLE]" in all_text


def test_build_turns_merges_consecutive_and_splits_temporally() -> None:
    msgs = parse_whatsapp_file(
        FIXTURES_DIR / "chat_group_sample.txt",
        chat_id="grupo_demo",
        target_names=["Pancho"],
    )
    anon = ChatAnonymizer(target_names=["Pancho"])
    cleaned = anon.anonymize_messages(msgs)

    turns = build_turns(cleaned, merge_window_seconds=120, context_window_messages=4)
    # Turno 1 agrupa 3 mensajes consecutivos de Pancho (2 textos + 1 sticker)
    # Turno 2 es la respuesta final ("dale ahí te tiro un toque jaja")
    assert len(turns) == 2
    assert "uhh re estoy" in turns[0].target_text
    assert "me da paja" in turns[0].target_text
    assert turns[0].primary_sticker == "grupo_demo/STK-20240512-WA0001.webp"
    assert len(turns[0].context) == 2

    train, val = split_temporal_train_val(turns, val_ratio=0.5)
    assert len(train) == 1
    assert len(val) == 1
    assert train[0].split == "train"
    assert val[0].split == "val"
    assert train[0].timestamp <= val[0].timestamp


def test_end_to_end_ingestion_pipeline_no_pii_leak(tmp_path: Path) -> None:
    raw_group = tmp_path / "raw" / "grupo_demo"
    raw_dm = tmp_path / "raw" / "dm_demo"
    raw_group.mkdir(parents=True)
    raw_dm.mkdir(parents=True)

    (raw_group / "chat.txt").write_text(
        (FIXTURES_DIR / "chat_group_sample.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (raw_dm / "chat.txt").write_text(
        (FIXTURES_DIR / "chat_dm_sample.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    settings = Settings(
        _env_file=None,
        target_person_name="Pancho",
        data_dir=tmp_path,
    )
    summary = run_ingestion(settings=settings, val_ratio=0.2)

    assert summary.total_chats == 2
    assert summary.total_messages == 13
    assert summary.total_target_stickers == 2
    assert (tmp_path / "store" / "alias_map.json").exists()

    # Verificar que ningún dato real se filtró a data/processed/
    processed_files = [
        tmp_path / "processed" / "messages_anonymized.jsonl",
        tmp_path / "processed" / "train.jsonl",
        tmp_path / "processed" / "val.jsonl",
        tmp_path / "processed" / "finetune_train.jsonl",
        tmp_path / "processed" / "finetune_val.jsonl",
        tmp_path / "processed" / "ingestion_summary.json",
    ]
    for p in processed_files:
        assert p.exists()
        raw_content = p.read_text(encoding="utf-8")
        for leaked in ["Martín", "Sofía", "Lucía", "martin.ficticio@example.com", "5555-0199"]:
            assert leaked not in raw_content

    # Verificar JSON válido en train.jsonl
    train_lines = (tmp_path / "processed" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) >= 1
    parsed_first = json.loads(train_lines[0])
    assert parsed_first["split"] == "train"
