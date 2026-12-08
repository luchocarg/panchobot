"""Deduplicación y catalogación multimodal de stickers .webp."""

from panchobot.stickers.cataloger import (
    GeminiStickerCataloger,
    StickerVectorIndex,
    build_search_text,
)
from panchobot.stickers.dedup import (
    build_deduplicated_catalog,
    load_catalog,
    save_catalog,
    save_file_to_id_map,
)
from panchobot.stickers.frames import (
    StickerImageInfo,
    extract_keyframes,
    inspect_sticker_image,
    phash_distance,
)
from panchobot.stickers.models import (
    StickerCatalog,
    StickerEntry,
    StickerSearchResult,
    StickerUsageSample,
    StickerVisionAnalysis,
)

__all__ = [
    "GeminiStickerCataloger",
    "StickerCatalog",
    "StickerEntry",
    "StickerImageInfo",
    "StickerSearchResult",
    "StickerUsageSample",
    "StickerVectorIndex",
    "StickerVisionAnalysis",
    "build_deduplicated_catalog",
    "build_search_text",
    "extract_keyframes",
    "inspect_sticker_image",
    "load_catalog",
    "phash_distance",
    "save_catalog",
    "save_file_to_id_map",
]
