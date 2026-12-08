"""Parser robusto para exportaciones de texto (.txt) de WhatsApp (Android e iOS)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from panchobot.ingestion.models import ChatMessage

# Caracteres invisibles frecuentes en exports de WhatsApp (LRM, RLM, BOM, narrow NBSP)
INVISIBLE_RE = re.compile(r"[\u200e\u200f\ufeff\u202a-\u202e\u2066-\u2069]")
WHITESPACE_SPECIAL_RE = re.compile(r"[\u00a0\u202f]")

# Soporta:
# 1) Android 24h/12h: "17/6/2024, 03:04 - Nombre: mensaje"
# 2) iOS / corchetes: "[6/27/26, 2:20:55 AM] Nombre: mensaje" o "[14/05/2024, 9:15:02 p. m.] ..."
HEADER_RE = re.compile(
    r"^(?:"
    r"(?P<date1>\d{1,2}/\d{1,2}/\d{2,4}),?\s+"
    r"(?P<time1>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?\s*m\.?)?)\s*-\s*"
    r"|"
    r"\[(?P<date2>\d{1,2}/\d{1,2}/\d{2,4}),?\s+"
    r"(?P<time2>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?\s*m\.?)?)\]\s*(?:-\s*)?"
    r")"
    r"(?P<rest>.*)$",
    re.IGNORECASE,
)

# Patrones de stickers adjuntos (.webp, .was y STK-* sin extensión)
STICKER_PATTERNS = [
    re.compile(
        r"(?P<fname>(?:STK-[\w.-]+|[\w.-]+\.(?:webp|was)))\s*\((?:archivo adjunto|file attached)\)",
        re.IGNORECASE,
    ),
    re.compile(
        r"<(?:adjunto|attached):\s*(?P<fname>[\w.-]+(?:\.(?:webp|was))?)>",
        re.IGNORECASE,
    ),
]

# Adjuntos que NO son stickers (fotos, videos, audios, documentos, contactos)
NON_STICKER_ATTACHMENT_RE = re.compile(
    r"(?:(?:IMG|VID|PTT|AUD|DOC|PHOTO|VIDEO|AUDIO)-[\w.-]+|[\w.-]+\.(?:jpg|jpeg|png|gif|mp4|opus|mp3|m4a|ogg|pdf|vcf|docx?|xlsx?))"
    r"\s*\((?:archivo adjunto|file attached)\)"
    r"|"
    r"<(?:adjunto|attached):\s*[\w.-]+\.(?:jpg|jpeg|png|gif|mp4|opus|mp3|m4a|ogg|pdf|vcf)>",
    re.IGNORECASE,
)

OMITTED_MEDIA_EXACT = {
    "<multimedia omitido>",
    "<media omitted>",
    "imagen omitida",
    "image omitted",
    "video omitido",
    "video omitted",
    "audio omitido",
    "audio omitted",
    "sticker omitido",
    "sticker omitted",
    "gif omitido",
    "gif omitted",
    "documento omitido",
    "document omitted",
    "tarjeta de contacto omitida",
    "contact card omitted",
}

DELETED_MESSAGE_EXACT = {
    "se eliminó este mensaje.",
    "se eliminó este mensaje",
    "eliminaste este mensaje.",
    "eliminaste este mensaje",
    "this message was deleted",
    "this message was deleted.",
    "you deleted this message",
    "you deleted this message.",
    "esperando este mensaje",
    "waiting for this message",
}

EDITED_SUFFIX_RE = re.compile(
    r"\s*<Se editó este mensaje\.?>\s*$|\s*<This message was edited\.?>\s*$",
    re.IGNORECASE,
)


def _clean_invisible(line: str) -> str:
    line = INVISIBLE_RE.sub("", line)
    return WHITESPACE_SPECIAL_RE.sub(" ", line)


def detect_date_order(
    lines: Sequence[str],
    default: Literal["dmy", "mdy"] = "dmy",
) -> Literal["dmy", "mdy"]:
    """Infiere si un export usa DD/MM o MM/DD observando tokens numéricos > 12."""
    dmy_votes = 0
    mdy_votes = 0
    for raw in lines[:2000]:
        cleaned = _clean_invisible(raw)
        match = HEADER_RE.match(cleaned)
        if not match:
            continue
        date_str = match.group("date1") or match.group("date2")
        parts = date_str.split("/")
        if len(parts) != 3:
            continue
        first, second = int(parts[0]), int(parts[1])
        if first > 12 and second <= 12:
            dmy_votes += 1
        elif second > 12 and first <= 12:
            mdy_votes += 1
    if mdy_votes > dmy_votes:
        return "mdy"
    if dmy_votes > mdy_votes:
        return "dmy"
    return default


def _parse_timestamp(date_str: str, time_str: str, date_order: Literal["dmy", "mdy"]) -> datetime:
    p1, p2, p3 = (int(x) for x in date_str.split("/"))
    year = p3 + 2000 if p3 < 100 else p3
    if date_order == "dmy":
        day, month = p1, p2
    else:
        month, day = p1, p2

    # Normalizar formatos "a. m." / "p. m." / "AM" / "PM"
    norm_time = re.sub(r"\s+", " ", time_str.strip()).lower()
    ampm: str | None = None
    if re.search(r"a\.?\s*m\.?$", norm_time):
        ampm = "am"
        norm_time = re.sub(r"\s*a\.?\s*m\.?$", "", norm_time).strip()
    elif re.search(r"p\.?\s*m\.?$", norm_time):
        ampm = "pm"
        norm_time = re.sub(r"\s*p\.?\s*m\.?$", "", norm_time).strip()

    t_parts = [int(x) for x in norm_time.split(":")]
    hour = t_parts[0]
    minute = t_parts[1]
    second = t_parts[2] if len(t_parts) > 2 else 0

    if ampm == "am":
        if hour == 12:
            hour = 0
    elif ampm == "pm":
        if hour != 12:
            hour += 12

    return datetime(year=year, month=month, day=day, hour=hour, minute=minute, second=second)


def _extract_body_metadata(raw_body: str) -> tuple[str, str | None, bool, bool]:
    """Limpia el cuerpo del mensaje y extrae sticker, media omitida y borrado."""
    body = EDITED_SUFFIX_RE.sub("", raw_body).strip()
    lower = body.lower()

    if lower in DELETED_MESSAGE_EXACT:
        return "", None, False, True

    if lower in OMITTED_MEDIA_EXACT:
        return "", None, True, False

    sticker_file: str | None = None
    for pat in STICKER_PATTERNS:
        m = pat.search(body)
        if m:
            candidate = m.group("fname").strip()
            # Evitar falsos positivos si <adjunto: ...> capturó algo que no es sticker
            if (
                candidate.lower().endswith((".webp", ".was"))
                or candidate.upper().startswith("STK-")
                or "STICKER" in candidate.upper()
            ):
                sticker_file = candidate
                body = (body[: m.start()] + body[m.end() :]).strip()
                break

    has_omitted_media = False
    if NON_STICKER_ATTACHMENT_RE.search(body):
        has_omitted_media = True
        body = NON_STICKER_ATTACHMENT_RE.sub("", body).strip()

    return body, sticker_file, has_omitted_media, False


def parse_whatsapp_text(
    content: str,
    chat_id: str,
    target_names: Sequence[str] = (),
    is_group: bool | None = None,
    date_order: Literal["dmy", "mdy"] | None = None,
) -> list[ChatMessage]:
    """Parsea el contenido completo de un .txt de WhatsApp en una lista de ChatMessage."""
    lines = content.splitlines()
    resolved_order = date_order or detect_date_order(lines)
    target_set = {name.strip().casefold() for name in target_names if name.strip()}

    raw_records: list[tuple[datetime, str, list[str]]] = []
    for raw_line in lines:
        cleaned = _clean_invisible(raw_line)
        match = HEADER_RE.match(cleaned)
        if match:
            date_str = match.group("date1") or match.group("date2")
            time_str = match.group("time1") or match.group("time2")
            rest = match.group("rest")
            # Si no hay ": ", es un mensaje de sistema de WhatsApp (cifrado, altas/bajas, etc.)
            if ": " not in rest:
                continue
            sender, first_body = rest.split(": ", 1)
            sender = sender.strip()
            if not sender:
                continue
            try:
                ts = _parse_timestamp(date_str, time_str, resolved_order)
            except ValueError:
                continue
            raw_records.append((ts, sender, [first_body]))
        else:
            # Continuación multilínea del mensaje anterior
            if raw_records:
                raw_records[-1][2].append(cleaned)

    unique_senders = {sender for _, sender, _ in raw_records}
    resolved_is_group = (len(unique_senders) > 2) if is_group is None else is_group

    messages: list[ChatMessage] = []
    for ts, sender, body_lines in raw_records:
        raw_body = "\n".join(body_lines)
        text, sticker_file, has_omitted_media, is_deleted = _extract_body_metadata(raw_body)
        messages.append(
            ChatMessage(
                chat_id=chat_id,
                is_group=resolved_is_group,
                timestamp=ts,
                sender=sender,
                is_target=sender.casefold() in target_set,
                text=text,
                sticker_file=sticker_file,
                has_omitted_media=has_omitted_media,
                is_deleted=is_deleted,
            )
        )
    return messages


def parse_whatsapp_file(
    file_path: Path,
    chat_id: str | None = None,
    target_names: Sequence[str] = (),
    is_group: bool | None = None,
) -> list[ChatMessage]:
    """Lee un archivo .txt de WhatsApp en disco y devuelve los ChatMessage parseados."""
    resolved_chat_id = chat_id or file_path.parent.name
    content = file_path.read_text(encoding="utf-8", errors="replace")
    return parse_whatsapp_text(
        content=content,
        chat_id=resolved_chat_id,
        target_names=target_names,
        is_group=is_group,
    )
