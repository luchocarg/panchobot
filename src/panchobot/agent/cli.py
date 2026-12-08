"""CLI del Hito 1.3: construir perfil de estilo, pool 0-token e índice RAG."""

from __future__ import annotations

import argparse
import json
import random
from datetime import timedelta

from panchobot.agent.llm import build_llm_provider
from panchobot.agent.profile import (
    build_default_phrase_pool,
    compute_style_stats,
    distill_style_notes_with_llm,
    generate_phrase_pool_with_llm,
    render_persona_profile_markdown,
    save_phrase_pool,
)
from panchobot.config import Settings, get_settings
from panchobot.ingestion.models import ChatMessage
from panchobot.memory.rag import StyleRagIndex
from panchobot.stickers.cataloger import GeminiStickerCataloger
from panchobot.stickers.dedup import load_catalog


def _sample_recent_target_messages(
    messages_jsonl,
    recent_days: int = 365,
    limit: int = 60,
) -> list[str]:
    msgs = [
        ChatMessage.model_validate_json(ln)
        for ln in messages_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    target = [
        m for m in msgs if m.is_target and not m.is_deleted and 10 <= len(m.text.strip()) <= 95
    ]
    if not target:
        return []
    cutoff = max(m.timestamp for m in target) - timedelta(days=recent_days)
    recent = [
        m.text.strip()
        for m in target
        if m.timestamp >= cutoff
        and "[URL]" not in m.text
        and "[TELEFONO]" not in m.text
        and "\n" not in m.text.strip()
    ]
    pool = list(dict.fromkeys(recent if len(recent) >= 30 else [m.text.strip() for m in target]))
    rng = random.Random(42)
    rng.shuffle(pool)
    return pool[:limit]


def build_profile_artifacts(
    settings: Settings,
    use_llm: bool = False,
    recent_days: int = 365,
) -> dict[str, object]:
    """Calcula estadísticas del último año y genera persona_profile.md + persona_phrases.json."""
    messages_jsonl = settings.processed_dir / "messages_anonymized.jsonl"
    if not messages_jsonl.exists():
        raise FileNotFoundError(f"No existe {messages_jsonl}. Ejecutá primero el Hito 1.1.")

    catalog = load_catalog(settings.processed_dir / "sticker_catalog.json")
    stats = compute_style_stats(
        messages_jsonl,
        sticker_catalog=catalog,
        recent_days=recent_days,
    )

    extra_notes = ""
    provider = None
    recent_samples: list[str] = []
    if use_llm:
        provider = build_llm_provider(settings)
        recent_samples = _sample_recent_target_messages(
            messages_jsonl,
            recent_days=recent_days,
            limit=60,
        )
        extra_notes = distill_style_notes_with_llm(
            provider=provider,
            model=settings.active_chat_model,
            target_name=settings.target_person_name,
            recent_messages=recent_samples,
        )

    bio_path = settings.processed_dir / "persona_bio.md"
    bio_markdown = bio_path.read_text(encoding="utf-8") if bio_path.exists() else ""

    profile_md = render_persona_profile_markdown(
        stats,
        target_name=settings.target_person_name,
        extra_notes=extra_notes,
        bio_markdown=bio_markdown,
    )

    profile_path = settings.processed_dir / "persona_profile.md"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(profile_md, encoding="utf-8")

    phrases_path = settings.processed_dir / "persona_phrases.json"
    if use_llm and provider is not None:
        pool = generate_phrase_pool_with_llm(
            provider=provider,
            model=settings.active_lite_model,
            profile_markdown=profile_md,
            sample_replies=recent_samples,
        )
    else:
        pool = build_default_phrase_pool(stats)

    save_phrase_pool(pool, phrases_path)
    (settings.processed_dir / "style_stats.json").write_text(
        stats.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "profile_path": str(profile_path),
        "phrases_path": str(phrases_path),
        "total_messages": stats.total_messages,
        "recent_window_days": stats.recent_window_days,
        "median_chars": stats.median_chars,
        "sticker_rate_pct": stats.sticker_rate_pct,
        "dominant_laugh": stats.dominant_laugh,
        "used_llm": use_llm,
    }


def build_rag_index(
    settings: Settings,
    with_embeddings: bool = False,
    max_turns: int | None = None,
) -> dict[str, int]:
    """Construye y guarda el índice RAG de estilo a partir de train.jsonl."""
    train_jsonl = settings.processed_dir / "train.jsonl"
    if not train_jsonl.exists():
        raise FileNotFoundError(f"No existe {train_jsonl}. Ejecutá primero el Hito 1.1.")

    file_map_path = settings.processed_dir / "sticker_file_to_id.json"
    file_to_id = (
        json.loads(file_map_path.read_text(encoding="utf-8"))
        if file_map_path.exists()
        else {}
    )

    embed_fn = None
    if with_embeddings:
        cataloger = GeminiStickerCataloger(
            api_key=settings.gemini_api_key,
            vision_model=settings.gemini_chat_model,
            embedding_model=settings.gemini_embedding_model,
        )
        embed_fn = lambda texts: cataloger.embed_texts(texts, batch_size=100)  # noqa: E731

    index = StyleRagIndex.build_from_jsonl(
        train_jsonl=train_jsonl,
        sticker_file_to_id=file_to_id,
        embed_fn=embed_fn,
        max_turns=max_turns,
    )
    index.save(settings.store_dir)
    return {
        "indexed_turns": len(index.records),
        "embedded_vectors": int(index.embeddings.shape[0]) if index.embeddings.size > 0 else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construcción de perfil, pool 0-token e índice RAG."
    )
    parser.add_argument("--build-profile", action="store_true")
    parser.add_argument(
        "--use-llm",
        "--use-gemini",
        dest="use_llm",
        action="store_true",
        help="Usa el proveedor LLM configurado para destilar modismos recientes y frases 0-token.",
    )
    parser.add_argument("--recent-days", type=int, default=365)
    parser.add_argument("--build-rag", action="store_true")
    parser.add_argument("--with-embeddings", action="store_true")
    parser.add_argument("--max-turns", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    output: dict[str, object] = {}

    if args.build_profile or (not args.build_profile and not args.build_rag):
        output["profile"] = build_profile_artifacts(
            settings,
            use_llm=args.use_llm,
            recent_days=args.recent_days,
        )

    if args.build_rag or (not args.build_profile and not args.build_rag):
        output["rag"] = build_rag_index(
            settings,
            with_embeddings=args.with_embeddings,
            max_turns=args.max_turns,
        )

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
