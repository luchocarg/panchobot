"""CLI local para inspeccionar remitentes y ejecutar el pipeline del Hito 1.1."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from panchobot.config import Settings, get_settings
from panchobot.ingestion.anonymizer import ChatAnonymizer
from panchobot.ingestion.dataset import (
    build_turns,
    export_jsonl,
    export_summary,
    split_temporal_train_val,
    write_fine_tuning_jsonl,
)
from panchobot.ingestion.models import ChatIngestionStats, ChatMessage, IngestionSummary
from panchobot.ingestion.parser import parse_whatsapp_file


def discover_chat_files(raw_dir: Path) -> list[Path]:
    """Encuentra todos los archivos .txt dentro de data/raw/."""
    if not raw_dir.exists():
        return []
    return sorted(raw_dir.glob("*/*.txt"))


def run_ingestion(
    settings: Settings,
    val_ratio: float = 0.1,
    merge_window_seconds: int = 120,
    context_window_messages: int = 8,
    max_context_gap_minutes: int = 60,
    match_target_substring: bool = False,
) -> IngestionSummary:
    """Ejecuta ingesta -> anonimización local -> turnos -> exportación JSONL."""
    chat_files = discover_chat_files(settings.raw_dir)
    if not chat_files:
        raise FileNotFoundError(f"No se encontraron archivos .txt en {settings.raw_dir}")

    target_names = list(settings.all_target_names)

    # 1. Parsear todos los chats primero para resolver nombres objetivo y remitentes
    parsed_by_chat: dict[str, list[ChatMessage]] = {}
    all_raw_senders: set[str] = set()
    for txt_path in chat_files:
        chat_id = txt_path.parent.name
        msgs = parse_whatsapp_file(txt_path, chat_id=chat_id, target_names=target_names)
        parsed_by_chat[chat_id] = msgs
        all_raw_senders.update(m.sender for m in msgs)

    if match_target_substring:
        base_terms = [n.casefold() for n in target_names]
        for sender in all_raw_senders:
            if any(term in sender.casefold() for term in base_terms):
                if sender.casefold() not in {t.casefold() for t in target_names}:
                    target_names.append(sender)

    # 2. Anonimizar consistentemente en todo el corpus
    alias_map_path = settings.store_dir / "alias_map.json"
    existing_map = ChatAnonymizer.load_alias_map(alias_map_path)
    anonymizer = ChatAnonymizer(target_names=target_names, existing_alias_map=existing_map)
    anonymizer.register_senders(all_raw_senders)

    all_anon_messages: list[ChatMessage] = []
    all_train_turns = []
    all_val_turns = []
    chat_stats: list[ChatIngestionStats] = []

    for chat_id, raw_msgs in parsed_by_chat.items():
        anon_msgs = anonymizer.anonymize_messages(raw_msgs)
        all_anon_messages.extend(anon_msgs)

        turns = build_turns(
            anon_msgs,
            merge_window_seconds=merge_window_seconds,
            context_window_messages=context_window_messages,
            max_context_gap_minutes=max_context_gap_minutes,
        )
        train_turns, val_turns = split_temporal_train_val(turns, val_ratio=val_ratio)
        all_train_turns.extend(train_turns)
        all_val_turns.extend(val_turns)

        target_msgs = [m for m in anon_msgs if m.is_target]
        target_stickers = [m for m in target_msgs if m.sticker_file is not None]
        timestamps = [m.timestamp for m in anon_msgs]
        chat_stats.append(
            ChatIngestionStats(
                chat_id=chat_id,
                is_group=anon_msgs[0].is_group if anon_msgs else False,
                total_messages=len(anon_msgs),
                unique_senders=len({m.sender for m in anon_msgs}),
                target_messages=len(target_msgs),
                target_stickers=len(target_stickers),
                turns_train=len(train_turns),
                turns_val=len(val_turns),
                first_timestamp=min(timestamps) if timestamps else None,
                last_timestamp=max(timestamps) if timestamps else None,
            )
        )

    # 3. Persistir alias_map privado en data/store/ y datasets limpios en data/processed/
    anonymizer.save_alias_map(alias_map_path)
    export_jsonl(all_anon_messages, settings.processed_dir / "messages_anonymized.jsonl")
    export_jsonl(all_train_turns, settings.processed_dir / "train.jsonl")
    export_jsonl(all_val_turns, settings.processed_dir / "val.jsonl")
    write_fine_tuning_jsonl(all_train_turns, settings.processed_dir / "finetune_train.jsonl")
    write_fine_tuning_jsonl(all_val_turns, settings.processed_dir / "finetune_val.jsonl")

    summary = IngestionSummary(
        total_chats=len(chat_stats),
        total_messages=sum(c.total_messages for c in chat_stats),
        total_target_messages=sum(c.target_messages for c in chat_stats),
        total_target_stickers=sum(c.target_stickers for c in chat_stats),
        total_turns_train=len(all_train_turns),
        total_turns_val=len(all_val_turns),
        chats=chat_stats,
    )
    export_summary(
        summary.model_dump_json(indent=2),
        settings.processed_dir / "ingestion_summary.json",
    )
    return summary


def list_senders_local(settings: Settings, filter_substring: str = "") -> None:
    """Imprime remitentes locales para que el usuario configure TARGET_PERSON_ALIASES en .env."""
    for txt_path in discover_chat_files(settings.raw_dir):
        msgs = parse_whatsapp_file(txt_path, chat_id=txt_path.parent.name)
        counts = Counter(m.sender for m in msgs)
        print(f"\n=== {txt_path.parent.name} ({len(msgs)} mensajes) ===")
        for sender, count in counts.most_common():
            if filter_substring and filter_substring.casefold() not in sender.casefold():
                continue
            print(f"  {count:6d}  {sender}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline de ingesta y anonimización de WhatsApp.")
    parser.add_argument(
        "--list-senders",
        action="store_true",
        help="Lista localmente los remitentes de data/raw/ para configurar TARGET_PERSON_ALIASES.",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Filtro opcional (subcadena) para --list-senders.",
    )
    parser.add_argument(
        "--match-target-substring",
        action="store_true",
        help="Incluye automáticamente remitentes cuyo nombre contenga TARGET_PERSON_NAME.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--merge-window-seconds", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=8)
    args = parser.parse_args()

    settings = get_settings()
    if args.list_senders:
        list_senders_local(settings, filter_substring=args.filter)
        return

    summary = run_ingestion(
        settings=settings,
        val_ratio=args.val_ratio,
        merge_window_seconds=args.merge_window_seconds,
        context_window_messages=args.context_window,
        match_target_substring=args.match_target_substring,
    )
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
