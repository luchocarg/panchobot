"""CLI del Hito 1.2: deduplicación local, análisis con Gemini Vision e índice vectorial."""

from __future__ import annotations

import argparse
import json

from panchobot.agent.llm import build_llm_provider
from panchobot.config import Settings, get_settings
from panchobot.stickers.cataloger import GeminiStickerCataloger, StickerVectorIndex
from panchobot.stickers.dedup import (
    build_deduplicated_catalog,
    load_catalog,
    save_catalog,
    save_file_to_id_map,
)
from panchobot.stickers.models import StickerCatalog


def run_dedup(
    settings: Settings,
    phash_threshold: int = 4,
    max_samples: int = 5,
) -> StickerCatalog:
    """Ejecuta deduplicación offline y copia los stickers canónicos a data/processed/stickers/."""
    messages_jsonl = settings.processed_dir / "messages_anonymized.jsonl"
    if not messages_jsonl.exists():
        raise FileNotFoundError(
            f"No existe {messages_jsonl}. Ejecutá primero el Hito 1.1 (panchobot.ingestion.cli)."
        )

    catalog_path = settings.processed_dir / "sticker_catalog.json"
    existing = load_catalog(catalog_path)
    catalog, file_to_id = build_deduplicated_catalog(
        messages_jsonl=messages_jsonl,
        raw_dir=settings.raw_dir,
        output_stickers_dir=settings.processed_dir / "stickers",
        data_dir=settings.data_dir,
        phash_threshold=phash_threshold,
        max_samples_per_sticker=max_samples,
        existing_catalog=existing,
    )
    save_catalog(catalog, catalog_path)
    save_file_to_id_map(file_to_id, settings.processed_dir / "sticker_file_to_id.json")
    return catalog


def run_vision_and_embeddings(
    settings: Settings,
    min_uses: int = 1,
    max_stickers: int | None = None,
    force: bool = False,
    vision_model: str | None = None,
    embed_only: bool = False,
    delay_seconds: float = 0.0,
    batch_size: int = 10,
) -> dict[str, int]:
    """Ejecuta análisis con Gemini Vision (opcional) y construye el índice vectorial."""
    catalog_path = settings.processed_dir / "sticker_catalog.json"
    catalog = load_catalog(catalog_path)
    if catalog is None:
        catalog = run_dedup(settings)

    vision_provider = build_llm_provider(settings) if not embed_only else None
    cataloger = GeminiStickerCataloger(
        api_key=settings.gemini_api_key,
        vision_model=vision_model or settings.active_vision_model,
        embedding_model=settings.gemini_embedding_model,
        vision_provider=vision_provider,
    )

    if not embed_only:
        catalog = cataloger.analyze_catalog(
            catalog=catalog,
            data_dir=settings.data_dir,
            catalog_path=catalog_path,
            min_uses=min_uses,
            max_stickers=max_stickers,
            force=force,
            delay_seconds=delay_seconds,
            batch_size=batch_size,
        )

    indexed_vectors = 0
    if settings.gemini_api_key.strip():
        index = StickerVectorIndex.build_from_catalog(catalog, cataloger)
        index.save(settings.store_dir)
        indexed_vectors = len(index.metadata)
    return {
        "total_sends": catalog.total_sends,
        "unique_stickers": catalog.unique_stickers,
        "analyzed_count": catalog.analyzed_count,
        "indexed_vectors": indexed_vectors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Catálogo inteligente de stickers (Hito 1.2).")
    parser.add_argument(
        "--dedup-only",
        action="store_true",
        help="Solo ejecuta deduplicación local (SHA-256 + phash) sin llamar a Gemini API.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Ejecuta deduplicación + análisis visual Gemini Vision + índice de embeddings.",
    )
    parser.add_argument(
        "--embed-only",
        action="store_true",
        help="Solo reconstruye el índice vectorial a partir de sticker_catalog.json.",
    )
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument("--min-uses", type=int, default=1)
    parser.add_argument("--max-stickers", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--vision-model", default=None)
    parser.add_argument("--delay-seconds", type=float, default=0.0)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Cantidad de stickers analizados por cada llamada a Gemini Vision (ahorra RPD).",
    )
    args = parser.parse_args()

    settings = get_settings()

    if args.dedup_only or (not args.analyze and not args.embed_only):
        catalog = run_dedup(settings, phash_threshold=args.phash_threshold)
        summary = {
            "total_sends": catalog.total_sends,
            "unique_stickers": catalog.unique_stickers,
            "analyzed_count": catalog.analyzed_count,
            "static_unique": sum(1 for s in catalog.stickers if not s.is_animated),
            "animated_unique": sum(1 for s in catalog.stickers if s.is_animated),
            "used_more_than_once": sum(1 for s in catalog.stickers if s.use_count > 1),
            "top_10_frequencies": [
                {"sticker_id": s.sticker_id, "use_count": s.use_count, "animated": s.is_animated}
                for s in catalog.stickers[:10]
            ],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    stats = run_vision_and_embeddings(
        settings=settings,
        min_uses=args.min_uses,
        max_stickers=args.max_stickers,
        force=args.force,
        vision_model=args.vision_model,
        embed_only=args.embed_only,
        delay_seconds=args.delay_seconds,
        batch_size=args.batch_size,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
