"""Tests unitarios del Hito 1.2 usando stickers .webp sintéticos y cliente Gemini mockeado."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

from panchobot.ingestion.dataset import export_jsonl
from panchobot.ingestion.models import ChatMessage
from panchobot.stickers.cataloger import (
    GeminiStickerCataloger,
    StickerVectorIndex,
    build_search_text,
)
from panchobot.stickers.dedup import build_deduplicated_catalog, load_catalog, save_catalog
from panchobot.stickers.frames import extract_keyframes, inspect_sticker_image, phash_distance
from panchobot.stickers.models import (
    StickerBatchItem,
    StickerVisionAnalysis,
    StickerVisionBatchResponse,
)


def _make_static_webp(path: Path, color: tuple[int, int, int], shape: str = "rect") -> None:
    img = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if shape == "rect":
        draw.rectangle([16, 16, 112, 112], fill=(*color, 255))
        draw.line([16, 16, 112, 112], fill=(255, 255, 255, 255), width=8)
    else:
        draw.ellipse([12, 12, 116, 116], fill=(*color, 255))
        draw.polygon([(64, 20), (104, 104), (24, 104)], fill=(20, 20, 20, 255))
    img.save(path, format="WEBP")


def _make_animated_webp(path: Path, n_frames: int = 5) -> None:
    frames: list[Image.Image] = []
    for i in range(n_frames):
        img = Image.new("RGBA", (128, 128), (240, 240, 240, 255))
        draw = ImageDraw.Draw(img)
        offset = i * 12
        draw.ellipse([10 + offset, 20, 60 + offset, 100], fill=(30, 120, 220, 255))
        frames.append(img)
    frames[0].save(
        path,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
    )


class _FakeModels:
    def __init__(self) -> None:
        self.vision_calls = 0
        self.embed_calls = 0

    def generate_content(self, model: str, contents: list[object], config: object) -> object:
        self.vision_calls += 1
        # Confirmar que recibió al menos 1 frame PNG + 1 prompt de texto
        assert len(contents) >= 2
        schema = getattr(config, "response_schema", None)
        if schema is StickerVisionBatchResponse:
            return SimpleNamespace(
                parsed=StickerVisionBatchResponse(
                    items=[
                        StickerBatchItem(
                            sticker_id="stk_0001",
                            analysis=StickerVisionAnalysis(
                                short_label="Gato burlón",
                                visual_description="Gato riéndose en lote",
                                embedded_text="JAJA",
                                emotions=["burla", "risa"],
                                usage_triggers=["chiste"],
                            ),
                        ),
                        StickerBatchItem(
                            sticker_id="stk_0002",
                            analysis=StickerVisionAnalysis(
                                short_label="Animación festejo",
                                visual_description="Festejo animado en lote",
                                embedded_text="",
                                emotions=["alegría", "festejo"],
                                usage_triggers=["celebración"],
                            ),
                        ),
                    ]
                )
            )
        label = "Gato burlón" if self.vision_calls == 1 else "Animación festejo"
        emotions = ["burla", "risa"] if self.vision_calls == 1 else ["alegría", "festejo"]
        return SimpleNamespace(
            parsed=StickerVisionAnalysis(
                short_label=label,
                visual_description=f"Descripción sintética {self.vision_calls}",
                embedded_text="JAJA" if self.vision_calls == 1 else "",
                emotions=emotions,
                usage_triggers=["cuando alguien se equivoca", "para rematar un chiste"],
            )
        )

    def embed_content(self, model: str, contents: list[str]) -> object:
        self.embed_calls += 1
        embs = []
        for text in contents:
            low = text.lower()
            # Vector 3D sintético diferenciando burla vs. festejo
            v0 = 1.0 if ("burla" in low or "jaja" in low) else 0.1
            v1 = 1.0 if ("festejo" in low or "alegría" in low) else 0.1
            v2 = 0.2
            embs.append(SimpleNamespace(values=[v0, v1, v2]))
        return SimpleNamespace(embeddings=embs)


class _FakeGeminiClient:
    def __init__(self) -> None:
        self.models = _FakeModels()


def test_frames_inspection_and_keyframe_extraction(tmp_path: Path) -> None:
    static_p = tmp_path / "static.webp"
    anim_p = tmp_path / "anim.webp"
    _make_static_webp(static_p, (200, 40, 40), shape="rect")
    _make_animated_webp(anim_p, n_frames=5)

    s_info = inspect_sticker_image(static_p)
    assert s_info.is_animated is False
    assert s_info.n_frames == 1
    assert s_info.width == 128

    a_info = inspect_sticker_image(anim_p)
    assert a_info.is_animated is True
    assert a_info.n_frames == 5

    s_frames = extract_keyframes(static_p, max_frames=3)
    a_frames = extract_keyframes(anim_p, max_frames=3)
    assert len(s_frames) == 1
    assert len(a_frames) == 3
    assert phash_distance(s_info.phash, s_info.phash) == 0


def test_dedup_clusters_exact_and_near_duplicates_and_filters_target(tmp_path: Path) -> None:
    raw_chat = tmp_path / "raw" / "grupo_test"
    raw_chat.mkdir(parents=True)

    # 2 copias exactas + 1 casi idéntica (calidad ligeramente menor) del sticker A
    stk_a1 = raw_chat / "STK-001.webp"
    stk_a2 = raw_chat / "STK-002.webp"
    stk_a3 = raw_chat / "STK-003.webp"
    _make_static_webp(stk_a1, (200, 40, 40), shape="rect")
    stk_a2.write_bytes(stk_a1.read_bytes())
    with Image.open(stk_a1) as im:
        im.save(stk_a3, format="WEBP", quality=75)

    # 1 sticker animado distinto B enviado por Target
    stk_b = raw_chat / "STK-004.webp"
    _make_animated_webp(stk_b, n_frames=4)

    # 1 sticker enviado por Persona_A (debe ignorarse!)
    stk_other = raw_chat / "STK-005.webp"
    _make_static_webp(stk_other, (20, 180, 60), shape="circle")

    base = datetime(2025, 5, 1, 18, 0, 0)
    messages = [
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base,
            sender="Persona_A",
            is_target=False,
            text="me olvidé las llaves otra vez",
        ),
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base + timedelta(seconds=10),
            sender="Target",
            is_target=True,
            text="sos un genio jaja",
        ),
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base + timedelta(seconds=15),
            sender="Target",
            is_target=True,
            sticker_file="STK-001.webp",
        ),
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base + timedelta(minutes=5),
            sender="Target",
            is_target=True,
            sticker_file="STK-002.webp",
        ),
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base + timedelta(minutes=10),
            sender="Target",
            is_target=True,
            sticker_file="STK-003.webp",
        ),
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base + timedelta(minutes=15),
            sender="Persona_A",
            is_target=False,
            sticker_file="STK-005.webp",
        ),
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base + timedelta(minutes=20),
            sender="Target",
            is_target=True,
            sticker_file="STK-004.webp",
        ),
    ]

    messages_jsonl = tmp_path / "processed" / "messages_anonymized.jsonl"
    export_jsonl(messages, messages_jsonl)

    catalog, file_to_id = build_deduplicated_catalog(
        messages_jsonl=messages_jsonl,
        raw_dir=tmp_path / "raw",
        output_stickers_dir=tmp_path / "processed" / "stickers",
        data_dir=tmp_path,
        phash_threshold=4,
    )

    assert catalog.total_sends == 4
    assert catalog.unique_stickers == 2
    assert catalog.stickers[0].sticker_id == "stk_0001"
    assert catalog.stickers[0].use_count == 3
    assert catalog.stickers[0].is_animated is False
    assert "sos un genio jaja" in catalog.stickers[0].usage_samples[0].companion_text
    assert catalog.stickers[1].sticker_id == "stk_0002"
    assert catalog.stickers[1].use_count == 1
    assert catalog.stickers[1].is_animated is True

    assert file_to_id["grupo_test/STK-001.webp"] == "stk_0001"
    assert file_to_id["grupo_test/STK-002.webp"] == "stk_0001"
    assert file_to_id["grupo_test/STK-003.webp"] == "stk_0001"
    assert file_to_id["grupo_test/STK-004.webp"] == "stk_0002"
    assert "grupo_test/STK-005.webp" not in file_to_id


def test_vision_cataloger_resumable_and_vector_search(tmp_path: Path) -> None:
    raw_chat = tmp_path / "raw" / "grupo_test"
    raw_chat.mkdir(parents=True)
    _make_static_webp(raw_chat / "STK-001.webp", (200, 40, 40), shape="rect")
    _make_animated_webp(raw_chat / "STK-002.webp", n_frames=4)

    base = datetime(2025, 5, 1, 18, 0, 0)
    messages = [
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base,
            sender="Target",
            is_target=True,
            sticker_file="STK-001.webp",
        ),
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base + timedelta(seconds=30),
            sender="Target",
            is_target=True,
            sticker_file="STK-002.webp",
        ),
    ]
    messages_jsonl = tmp_path / "processed" / "messages_anonymized.jsonl"
    export_jsonl(messages, messages_jsonl)

    catalog, _ = build_deduplicated_catalog(
        messages_jsonl=messages_jsonl,
        raw_dir=tmp_path / "raw",
        output_stickers_dir=tmp_path / "processed" / "stickers",
        data_dir=tmp_path,
    )
    catalog_path = tmp_path / "processed" / "sticker_catalog.json"
    save_catalog(catalog, catalog_path)

    fake_client = _FakeGeminiClient()
    cataloger = GeminiStickerCataloger(api_key="dummy", client=fake_client)  # type: ignore[arg-type]

    # Primera pasada con max_stickers=1 (prueba checkpoint y reanudación)
    cataloger.analyze_catalog(catalog, tmp_path, catalog_path, max_stickers=1, checkpoint_every=1)
    assert fake_client.models.vision_calls == 1
    reloaded = load_catalog(catalog_path)
    assert reloaded is not None
    assert reloaded.analyzed_count == 1

    # Segunda pasada: solo analiza el faltante (no repite el primero)
    cataloger.analyze_catalog(reloaded, tmp_path, catalog_path, checkpoint_every=1)
    assert fake_client.models.vision_calls == 2
    assert reloaded.analyzed_count == 2
    assert "Gato burlón" in build_search_text(reloaded.stickers[0])

    # Índice vectorial + búsqueda semántica
    index = StickerVectorIndex.build_from_catalog(reloaded, cataloger)
    index.save(tmp_path / "store")
    loaded_index = StickerVectorIndex.load(tmp_path / "store")

    q_burla = cataloger.embed_texts(["burla jaja"])[0]
    results = loaded_index.search(q_burla, top_k=2)
    assert len(results) == 2
    assert results[0].sticker_id == "stk_0001"
    assert results[0].short_label == "Gato burlón"


def test_vision_cataloger_batch_mode(tmp_path: Path) -> None:
    raw_chat = tmp_path / "raw" / "grupo_test"
    raw_chat.mkdir(parents=True)
    _make_static_webp(raw_chat / "STK-001.webp", (200, 40, 40), shape="rect")
    _make_animated_webp(raw_chat / "STK-002.webp", n_frames=4)

    base = datetime(2025, 5, 1, 18, 0, 0)
    messages = [
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base,
            sender="Target",
            is_target=True,
            sticker_file="STK-001.webp",
        ),
        ChatMessage(
            chat_id="grupo_test",
            is_group=True,
            timestamp=base + timedelta(seconds=30),
            sender="Target",
            is_target=True,
            sticker_file="STK-002.webp",
        ),
    ]
    messages_jsonl = tmp_path / "processed" / "messages_anonymized.jsonl"
    export_jsonl(messages, messages_jsonl)

    catalog, _ = build_deduplicated_catalog(
        messages_jsonl=messages_jsonl,
        raw_dir=tmp_path / "raw",
        output_stickers_dir=tmp_path / "processed" / "stickers",
        data_dir=tmp_path,
    )
    catalog_path = tmp_path / "processed" / "sticker_catalog.json"
    fake_client = _FakeGeminiClient()
    cataloger = GeminiStickerCataloger(api_key="dummy", client=fake_client)  # type: ignore[arg-type]

    cataloger.analyze_catalog(catalog, tmp_path, catalog_path, batch_size=10)
    assert fake_client.models.vision_calls == 1
    assert catalog.analyzed_count == 2
    assert catalog.stickers[0].analysis is not None
    assert catalog.stickers[1].analysis is not None
