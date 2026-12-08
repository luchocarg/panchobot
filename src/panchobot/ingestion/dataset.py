"""Segmentación de turnos, split temporal train/val y exportación a JSONL."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

from panchobot.ingestion.models import ChatMessage, ContextMessage, ConversationTurn


def _is_meaningful(msg: ChatMessage) -> bool:
    return not msg.is_deleted and (bool(msg.text.strip()) or msg.sticker_file is not None)


def _qualify_sticker(chat_id: str, sticker_file: str | None) -> str | None:
    if not sticker_file:
        return None
    if "/" in sticker_file:
        return sticker_file
    return f"{chat_id}/{sticker_file}"


def build_turns(
    messages: Sequence[ChatMessage],
    merge_window_seconds: int = 120,
    context_window_messages: int = 8,
    max_context_gap_minutes: int = 60,
) -> list[ConversationTurn]:
    """Agrupa mensajes consecutivos del objetivo en turnos y adjunta contexto previo."""
    if not messages:
        return []

    sorted_msgs = sorted(messages, key=lambda m: m.timestamp)
    merge_delta = timedelta(seconds=merge_window_seconds)
    context_gap = timedelta(minutes=max_context_gap_minutes)

    turns: list[ConversationTurn] = []
    n = len(sorted_msgs)
    idx = 0
    turn_counter = 0

    while idx < n:
        msg = sorted_msgs[idx]
        if not msg.is_target or not _is_meaningful(msg):
            idx += 1
            continue

        # Agrupar mensajes consecutivos de la persona objetivo dentro de la ventana temporal
        group_start = idx
        group_msgs = [msg]
        last_ts = msg.timestamp
        idx += 1
        while idx < n:
            nxt = sorted_msgs[idx]
            if not nxt.is_target:
                break
            if nxt.timestamp - last_ts > merge_delta:
                break
            if _is_meaningful(nxt):
                group_msgs.append(nxt)
                last_ts = nxt.timestamp
            idx += 1

        # Recolectar hasta context_window_messages previos relevantes sin cruzar brechas grandes
        context: list[ContextMessage] = []
        anchor_ts = group_msgs[0].timestamp
        c_idx = group_start - 1
        while c_idx >= 0 and len(context) < context_window_messages:
            prev = sorted_msgs[c_idx]
            if anchor_ts - prev.timestamp > context_gap:
                break
            if _is_meaningful(prev):
                context.append(
                    ContextMessage(
                        sender=prev.sender,
                        text=prev.text,
                        sticker_file=_qualify_sticker(prev.chat_id, prev.sticker_file),
                    )
                )
                anchor_ts = prev.timestamp
            c_idx -= 1
        context.reverse()

        texts = [m.text.strip() for m in group_msgs if m.text.strip()]
        stickers = [
            qualified
            for m in group_msgs
            if (qualified := _qualify_sticker(m.chat_id, m.sticker_file)) is not None
        ]

        turn_counter += 1
        turns.append(
            ConversationTurn(
                turn_id=f"{msg.chat_id}_{turn_counter:06d}",
                chat_id=msg.chat_id,
                is_group=msg.is_group,
                timestamp=group_msgs[0].timestamp,
                context=context,
                target_text="\n".join(texts),
                target_stickers=stickers,
                primary_sticker=stickers[0] if stickers else None,
            )
        )

    return turns


def split_temporal_train_val(
    turns: Sequence[ConversationTurn],
    val_ratio: float = 0.1,
) -> tuple[list[ConversationTurn], list[ConversationTurn]]:
    """Split temporal estricto (los más recientes van a val para evitar fugas de datos)."""
    if not turns:
        return [], []
    if len(turns) == 1 or val_ratio <= 0:
        return [t.model_copy(update={"split": "train"}) for t in turns], []

    ordered = sorted(turns, key=lambda t: t.timestamp)
    val_count = max(1, int(round(len(ordered) * val_ratio)))
    if val_count >= len(ordered):
        val_count = len(ordered) - 1

    split_idx = len(ordered) - val_count
    train = [t.model_copy(update={"split": "train"}) for t in ordered[:split_idx]]
    val = [t.model_copy(update={"split": "val"}) for t in ordered[split_idx:]]
    return train, val


def export_jsonl(records: Sequence[ChatMessage] | Sequence[ConversationTurn], path: Path) -> int:
    """Exporta modelos Pydantic en formato JSONL (una línea JSON por registro)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    return len(records)


def export_summary(summary_json: str, path: Path) -> None:
    """Guarda el resumen de ingesta en formato JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary_json + "\n", encoding="utf-8")


def write_fine_tuning_jsonl(turns: Sequence[ConversationTurn], path: Path) -> int:
    """Exporta turnos en formato chat-completion JSONL listo para fine-tuning futuro."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for turn in turns:
            if not turn.context:
                continue
            context_lines = []
            for c in turn.context:
                part = c.text
                if c.sticker_file:
                    part = f"{part} [STICKER:{c.sticker_file}]".strip()
                context_lines.append(f"{c.sender}: {part}")
            user_content = "\n".join(context_lines)
            assistant_payload = {
                "text": turn.target_text or None,
                "sticker_id": turn.primary_sticker,
            }
            record = {
                "turn_id": turn.turn_id,
                "chat_id": turn.chat_id,
                "is_group": turn.is_group,
                "messages": [
                    {"role": "user", "content": user_content},
                    {
                        "role": "assistant",
                        "content": json.dumps(assistant_payload, ensure_ascii=False),
                    },
                ],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
