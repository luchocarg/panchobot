"""Ingesta de exportaciones de WhatsApp y anonimización local."""

from panchobot.ingestion.anonymizer import TARGET_CANONICAL_ALIAS, ChatAnonymizer
from panchobot.ingestion.dataset import (
    build_turns,
    export_jsonl,
    split_temporal_train_val,
    write_fine_tuning_jsonl,
)
from panchobot.ingestion.models import (
    ChatIngestionStats,
    ChatMessage,
    ContextMessage,
    ConversationTurn,
    IngestionSummary,
)
from panchobot.ingestion.parser import detect_date_order, parse_whatsapp_file, parse_whatsapp_text

__all__ = [
    "ChatAnonymizer",
    "ChatIngestionStats",
    "ChatMessage",
    "ContextMessage",
    "ConversationTurn",
    "IngestionSummary",
    "TARGET_CANONICAL_ALIAS",
    "build_turns",
    "detect_date_order",
    "export_jsonl",
    "parse_whatsapp_file",
    "parse_whatsapp_text",
    "split_temporal_train_val",
    "write_fine_tuning_jsonl",
]
