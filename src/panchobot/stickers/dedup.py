"""Deduplicación de stickers (SHA-256 + perceptual hash) y extracción de contexto anonimizado."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from panchobot.ingestion.models import ChatMessage
from panchobot.stickers.frames import StickerImageInfo, inspect_sticker_image, phash_distance
from panchobot.stickers.models import StickerCatalog, StickerEntry, StickerUsageSample


@dataclass
class _StickerCluster:
    sha256: str
    info: StickerImageInfo
    canonical_source: Path
    source_files: list[str] = field(default_factory=list)
    chats_used: Counter[str] = field(default_factory=Counter)
    usage_samples: list[StickerUsageSample] = field(default_factory=list)
    use_count: int = 0


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_meaningful(msg: ChatMessage) -> bool:
    return not msg.is_deleted and (bool(msg.text.strip()) or msg.sticker_file is not None)


def _extract_usage_sample(
    chat_messages: list[ChatMessage],
    idx: int,
    max_context_lines: int = 4,
    max_gap_minutes: int = 30,
    companion_window_seconds: int = 60,
) -> StickerUsageSample:
    """Extrae contexto anonimizado previo y texto acompañante del mismo envío."""
    msg = chat_messages[idx]
    gap = timedelta(minutes=max_gap_minutes)
    comp_gap = timedelta(seconds=companion_window_seconds)

    # Contexto previo (mensajes relevantes antes del sticker)
    ctx_lines: list[str] = []
    anchor = msg.timestamp
    c_idx = idx - 1
    while c_idx >= 0 and len(ctx_lines) < max_context_lines:
        prev = chat_messages[c_idx]
        if anchor - prev.timestamp > gap:
            break
        if _is_meaningful(prev):
            piece = prev.text.strip()
            if prev.sticker_file:
                piece = f"{piece} [STICKER]".strip()
            if piece:
                ctx_lines.append(f"{prev.sender}: {piece}")
                anchor = prev.timestamp
        c_idx -= 1
    ctx_lines.reverse()

    # Texto acompañante del propio Target inmediatamente antes o después
    companion_parts: list[str] = []
    if msg.text.strip():
        companion_parts.append(msg.text.strip())
    if idx > 0:
        prev = chat_messages[idx - 1]
        if prev.is_target and prev.text.strip() and (msg.timestamp - prev.timestamp) <= comp_gap:
            companion_parts.insert(0, prev.text.strip())
    if idx + 1 < len(chat_messages):
        nxt = chat_messages[idx + 1]
        if nxt.is_target and nxt.text.strip() and (nxt.timestamp - msg.timestamp) <= comp_gap:
            companion_parts.append(nxt.text.strip())

    return StickerUsageSample(
        chat_id=msg.chat_id,
        timestamp=msg.timestamp,
        context_lines=ctx_lines,
        companion_text=" | ".join(companion_parts),
    )


def _load_messages_by_chat(messages_jsonl: Path) -> dict[str, list[ChatMessage]]:
    by_chat: dict[str, list[ChatMessage]] = defaultdict(list)
    with messages_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            msg = ChatMessage.model_validate_json(line)
            by_chat[msg.chat_id].append(msg)
    for msgs in by_chat.values():
        msgs.sort(key=lambda m: m.timestamp)
    return by_chat


def build_deduplicated_catalog(
    messages_jsonl: Path,
    raw_dir: Path,
    output_stickers_dir: Path,
    data_dir: Path,
    phash_threshold: int = 4,
    max_samples_per_sticker: int = 5,
    existing_catalog: StickerCatalog | None = None,
) -> tuple[StickerCatalog, dict[str, str]]:
    """Deduplica stickers enviados por Target y genera el catálogo base sin llamar APIs."""
    by_chat = _load_messages_by_chat(messages_jsonl)

    # Índice de análisis previos por sha256 para preservar trabajo ya hecho con Gemini Vision
    prev_by_sha: dict[str, StickerEntry] = {}
    if existing_catalog is not None:
        for entry in existing_catalog.stickers:
            if entry.analysis is not None:
                prev_by_sha[entry.sha256] = entry

    clusters: list[_StickerCluster] = []
    sha_to_cluster: dict[str, _StickerCluster] = {}
    total_sends = 0

    for chat_id, msgs in sorted(by_chat.items()):
        for idx, msg in enumerate(msgs):
            if not msg.is_target or not msg.sticker_file:
                continue
            sticker_path = raw_dir / chat_id / msg.sticker_file
            if not sticker_path.exists():
                continue

            total_sends += 1
            rel_source = f"{chat_id}/{msg.sticker_file}"
            sha = _file_sha256(sticker_path)
            sample = _extract_usage_sample(msgs, idx)

            cluster = sha_to_cluster.get(sha)
            if cluster is None:
                try:
                    info = inspect_sticker_image(sticker_path)
                except Exception:
                    # Archivo ilegible por Pillow: saltar sin romper el pipeline
                    continue

                # Buscar coincidencia visual cercana (solo mismo tipo: estático vs. animado)
                matched: _StickerCluster | None = None
                for existing in clusters:
                    if existing.info.is_animated != info.is_animated:
                        continue
                    if phash_distance(existing.info.phash, info.phash) <= phash_threshold:
                        matched = existing
                        break

                if matched is not None:
                    cluster = matched
                else:
                    cluster = _StickerCluster(
                        sha256=sha,
                        info=info,
                        canonical_source=sticker_path,
                    )
                    clusters.append(cluster)
                sha_to_cluster[sha] = cluster

            cluster.use_count += 1
            cluster.chats_used[chat_id] += 1
            if rel_source not in cluster.source_files:
                cluster.source_files.append(rel_source)
            if len(cluster.usage_samples) < max_samples_per_sticker and (
                sample.context_lines or sample.companion_text
            ):
                cluster.usage_samples.append(sample)

    # Ordenar por frecuencia descendente (desempate determinista por sha256)
    clusters.sort(key=lambda c: (-c.use_count, c.sha256))

    output_stickers_dir.mkdir(parents=True, exist_ok=True)
    file_to_id: dict[str, str] = {}
    entries: list[StickerEntry] = []

    for rank, cluster in enumerate(clusters, start=1):
        sticker_id = f"stk_{rank:04d}"
        ext = cluster.canonical_source.suffix.lower() or ".webp"
        dest_file = output_stickers_dir / f"{sticker_id}{ext}"
        shutil.copy2(cluster.canonical_source, dest_file)

        try:
            canonical_rel = dest_file.relative_to(data_dir).as_posix()
        except ValueError:
            canonical_rel = dest_file.as_posix()

        for src in cluster.source_files:
            file_to_id[src] = sticker_id

        prev_entry = prev_by_sha.get(cluster.sha256)
        entries.append(
            StickerEntry(
                sticker_id=sticker_id,
                sha256=cluster.sha256,
                phash=cluster.info.phash,
                canonical_path=canonical_rel,
                source_files=cluster.source_files,
                is_animated=cluster.info.is_animated,
                n_frames=cluster.info.n_frames,
                width=cluster.info.width,
                height=cluster.info.height,
                use_count=cluster.use_count,
                chats_used=dict(cluster.chats_used),
                usage_samples=cluster.usage_samples,
                analysis=prev_entry.analysis if prev_entry else None,
                search_text=prev_entry.search_text if prev_entry else "",
            )
        )

    analyzed_count = sum(1 for e in entries if e.analysis is not None)
    catalog = StickerCatalog(
        total_sends=total_sends,
        unique_stickers=len(entries),
        analyzed_count=analyzed_count,
        stickers=entries,
    )
    return catalog, file_to_id


def save_catalog(catalog: StickerCatalog, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(catalog.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_catalog(path: Path) -> StickerCatalog | None:
    if not path.exists():
        return None
    return StickerCatalog.model_validate_json(path.read_text(encoding="utf-8"))


def save_file_to_id_map(file_to_id: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(file_to_id, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
