"""Catalogación multimodal con Gemini Vision e índice vectorial local de stickers."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from panchobot.agent.llm import (
    GeminiLLMProvider,
    LLMProvider,
    OpenAICompatibleProvider,
)
from panchobot.stickers.dedup import save_catalog
from panchobot.stickers.frames import extract_keyframes
from panchobot.stickers.models import (
    StickerCatalog,
    StickerEntry,
    StickerSearchResult,
    StickerVisionAnalysis,
    StickerVisionBatchResponse,
)

VISION_PROMPT_TEMPLATE = (
    "Analizá este sticker de WhatsApp ({sticker_kind}, enviado {use_count} veces).\n"
    "Te muestro {n_frames} frame(s) representativo(s) del sticker y ejemplos anonimizados\n"
    "del contexto real en que esta persona lo mandó.\n\n"
    "Ejemplos de contexto real donde la persona usó este sticker:\n"
    "{context_block}\n\n"
    "Devolvé una ficha precisa en español (río platense / neutro natural) enfocada en:\n"
    "1. short_label: título corto de 3 a 6 palabras.\n"
    "2. visual_description: qué muestra la imagen/animación (personaje, gesto, meme, expresión).\n"
    "3. embedded_text: texto literal visible dentro del sticker (vacío \"\" si no tiene).\n"
    "4. emotions: 2 a 5 emociones o tonos (ej. burla, sarcasmo, risa, resignación, enojo).\n"
    "5. usage_triggers: 2 a 4 situaciones concretas en que esta persona suele mandarlo."
)


def build_search_text(entry: StickerEntry) -> str:
    """Construye el texto semántico compacto que representa al sticker para embeddings."""
    parts: list[str] = []
    if entry.analysis is not None:
        a = entry.analysis
        parts.append(f"Sticker: {a.short_label}.")
        parts.append(f"Visual: {a.visual_description}.")
        if a.embedded_text.strip():
            parts.append(f"Texto en imagen: {a.embedded_text.strip()}.")
        if a.emotions:
            parts.append(f"Emociones: {', '.join(a.emotions)}.")
        if a.usage_triggers:
            parts.append(f"Cuándo se usa: {'; '.join(a.usage_triggers)}.")
    else:
        kind = "animado" if entry.is_animated else "estático"
        parts.append(f"Sticker {kind} {entry.sticker_id}.")

    # Sumar brevemente pistas de texto acompañante anonimizado (si existen)
    companions = [s.companion_text for s in entry.usage_samples if s.companion_text][:3]
    if companions:
        parts.append(f"Ejemplos de texto acompañante: {' / '.join(companions)}.")

    return " ".join(parts).strip()


def _format_context_block(entry: StickerEntry) -> str:
    if not entry.usage_samples:
        return "- (Sin ejemplos de contexto disponibles; basarse en el contenido visual)."
    lines: list[str] = []
    for idx, sample in enumerate(entry.usage_samples[:5], start=1):
        ctx = (
            " | ".join(sample.context_lines[-3:])
            if sample.context_lines
            else "(inicio de charla)"
        )
        comp = (
            f" | Texto acompañante de Target: {sample.companion_text}"
            if sample.companion_text
            else ""
        )
        lines.append(f"- Ejemplo {idx}: {ctx}{comp}")
    return "\n".join(lines)


class GeminiStickerCataloger:
    """Ejecuta análisis visual (Gemini u OpenAI-compatible) y genera embeddings del catálogo."""

    def __init__(
        self,
        api_key: str = "",
        vision_model: str = "gemini-3.5-flash",
        embedding_model: str = "gemini-embedding-001",
        client: genai.Client | None = None,
        vision_provider: LLMProvider | None = None,
    ) -> None:
        if client is None and vision_provider is None and not api_key.strip():
            raise ValueError(
                "Se requiere GEMINI_API_KEY o un vision_provider para analizar stickers."
            )
        self._api_key = api_key
        self._client = client
        self.vision_model = vision_model
        self.embedding_model = embedding_model
        if vision_provider is not None:
            self._vision_provider = vision_provider
        elif client is not None:
            self._vision_provider = GeminiLLMProvider(api_key=api_key or "injected", client=client)
        else:
            self._vision_provider = GeminiLLMProvider(api_key=api_key)

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not self._api_key.strip():
                raise ValueError("GEMINI_API_KEY es obligatoria para generar embeddings.")
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def analyze_sticker(
        self,
        entry: StickerEntry,
        sticker_path: Path,
        max_frames: int = 3,
    ) -> StickerVisionAnalysis:
        """Envía keyframes PNG + contexto anonimizado al modelo de visión y devuelve ficha."""
        keyframes = extract_keyframes(sticker_path, max_frames=max_frames)
        prompt = VISION_PROMPT_TEMPLATE.format(
            sticker_kind="animado" if entry.is_animated else "estático",
            use_count=entry.use_count,
            n_frames=len(keyframes),
            context_block=_format_context_block(entry),
        )
        res = self._vision_provider.generate_structured(
            model=self.vision_model,
            prompt=prompt,
            response_schema=StickerVisionAnalysis,
            images_png=keyframes,
            temperature=0.2,
        )
        return StickerVisionAnalysis.model_validate(res.parsed)

    def analyze_stickers_batch(
        self,
        entries: Sequence[StickerEntry],
        data_dir: Path,
        max_frames_per_sticker: int = 2,
        max_size: int = 384,
    ) -> dict[str, StickerVisionAnalysis]:
        """Analiza múltiples stickers en una sola llamada para ahorrar cuota."""
        # Si usamos OpenAI-compatible (GitHub Models/Groq), enviar imágenes + prompt estructurado
        if isinstance(self._vision_provider, OpenAICompatibleProvider):
            prompt_parts = [
                "Analizá el siguiente lote de stickers de WhatsApp enviados por la misma persona.\n"
                "Las imágenes adjuntas aparecen en el orden exacto indicado abajo.\n"
                "Devolvé en items una ficha en español por cada sticker_id exacto."
            ]
            all_frames: list[bytes] = []
            valid_ids: set[str] = set()
            img_counter = 0
            for entry in entries:
                sticker_path = data_dir / entry.canonical_path
                if not sticker_path.exists():
                    continue
                frames = extract_keyframes(
                    sticker_path,
                    max_frames=max_frames_per_sticker,
                    max_size=max_size,
                )
                start_i = img_counter + 1
                end_i = img_counter + len(frames)
                img_counter = end_i
                all_frames.extend(frames)
                kind = "animado" if entry.is_animated else "estático"
                prompt_parts.append(
                    f"\n--- STICKER {entry.sticker_id} (imágenes #{start_i}-#{end_i}, "
                    f"{kind}, {entry.use_count} usos) ---\n"
                    f"Contexto real:\n{_format_context_block(entry)}"
                )
                valid_ids.add(entry.sticker_id)

            if not valid_ids:
                return {}
            res = self._vision_provider.generate_structured(
                model=self.vision_model,
                prompt="\n".join(prompt_parts),
                response_schema=StickerVisionBatchResponse,
                images_png=all_frames,
                temperature=0.2,
            )
            batch = StickerVisionBatchResponse.model_validate(res.parsed)
            return {
                item.sticker_id: item.analysis
                for item in batch.items
                if item.sticker_id in valid_ids
            }

        contents: list[object] = [
            (
                "Analizá el siguiente lote de stickers de WhatsApp enviados por la misma persona.\n"
                "Cada bloque empieza con su sticker_id exacto, seguido de sus frame(s) y contexto "
                "real anonimizado.\n"
                "Devolvé en items exactamente una ficha en español (río platense / neutro natural) "
                "por cada sticker_id recibido, respetando el sticker_id exacto."
            )
        ]
        valid_ids = set()
        for entry in entries:
            sticker_path = data_dir / entry.canonical_path
            if not sticker_path.exists():
                continue
            keyframes = extract_keyframes(
                sticker_path,
                max_frames=max_frames_per_sticker,
                max_size=max_size,
            )
            kind = "animado" if entry.is_animated else "estático"
            contents.append(
                f"\n--- STICKER {entry.sticker_id} ({kind}, {entry.use_count} usos) ---\n"
                f"Contexto real:\n{_format_context_block(entry)}"
            )
            for frame_png in keyframes:
                contents.append(types.Part.from_bytes(data=frame_png, mime_type="image/png"))
            valid_ids.add(entry.sticker_id)

        if not valid_ids:
            return {}

        response = self.client.models.generate_content(
            model=self.vision_model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=StickerVisionBatchResponse,
                temperature=0.2,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            batch = StickerVisionBatchResponse.model_validate(response.parsed)
        else:
            batch = StickerVisionBatchResponse.model_validate_json(response.text or "{}")

        return {
            item.sticker_id: item.analysis
            for item in batch.items
            if item.sticker_id in valid_ids
        }

    def analyze_catalog(
        self,
        catalog: StickerCatalog,
        data_dir: Path,
        catalog_path: Path,
        min_uses: int = 1,
        max_stickers: int | None = None,
        force: bool = False,
        delay_seconds: float = 0.0,
        checkpoint_every: int = 5,
        batch_size: int = 1,
    ) -> StickerCatalog:
        """Analiza stickers de forma incremental y reanudable (individual o por lotes)."""
        pending: list[StickerEntry] = []
        for entry in catalog.stickers:
            if entry.use_count < min_uses:
                continue
            if entry.analysis is not None and not force:
                if not entry.search_text:
                    entry.search_text = build_search_text(entry)
                continue
            if (data_dir / entry.canonical_path).exists():
                pending.append(entry)
            if max_stickers is not None and len(pending) >= max_stickers:
                break

        if batch_size > 1:
            by_id = {e.sticker_id: e for e in pending}
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                results = self.analyze_stickers_batch(chunk, data_dir=data_dir)
                for sid, analysis in results.items():
                    entry = by_id[sid]
                    entry.analysis = analysis
                    entry.search_text = build_search_text(entry)
                catalog.analyzed_count = sum(1 for e in catalog.stickers if e.analysis is not None)
                save_catalog(catalog, catalog_path)
                if delay_seconds > 0 and start + batch_size < len(pending):
                    time.sleep(delay_seconds)
            return catalog

        processed_now = 0
        for entry in pending:
            sticker_path = data_dir / entry.canonical_path
            entry.analysis = self.analyze_sticker(entry, sticker_path)
            entry.search_text = build_search_text(entry)
            processed_now += 1

            if processed_now % checkpoint_every == 0:
                catalog.analyzed_count = sum(1 for e in catalog.stickers if e.analysis is not None)
                save_catalog(catalog, catalog_path)

            if delay_seconds > 0:
                time.sleep(delay_seconds)

        catalog.analyzed_count = sum(1 for e in catalog.stickers if e.analysis is not None)
        save_catalog(catalog, catalog_path)
        return catalog

    def embed_texts(self, texts: Sequence[str], batch_size: int = 50) -> np.ndarray:
        """Genera embeddings L2-normalizados con Gemini para una lista de textos."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            result = self.client.models.embed_content(
                model=self.embedding_model,
                contents=batch,
            )
            for emb in result.embeddings:
                vectors.append(list(emb.values))

        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms


class StickerVectorIndex:
    """Índice vectorial liviano en disco (NumPy .npz + JSON) para recuperar stickers rápido."""

    def __init__(
        self,
        embeddings: np.ndarray,
        metadata: list[dict[str, object]],
    ) -> None:
        self.embeddings = embeddings.astype(np.float32)
        self.metadata = metadata

    @classmethod
    def build_from_catalog(
        cls,
        catalog: StickerCatalog,
        cataloger: GeminiStickerCataloger,
    ) -> StickerVectorIndex:
        entries = [e for e in catalog.stickers if e.search_text.strip() or e.analysis is not None]
        if not entries:
            return cls(embeddings=np.empty((0, 0), dtype=np.float32), metadata=[])

        texts = [e.search_text or build_search_text(e) for e in entries]
        embeddings = cataloger.embed_texts(texts)
        metadata: list[dict[str, object]] = [
            {
                "sticker_id": e.sticker_id,
                "use_count": e.use_count,
                "short_label": e.analysis.short_label if e.analysis else e.sticker_id,
                "canonical_path": e.canonical_path,
            }
            for e in entries
        ]
        return cls(embeddings=embeddings, metadata=metadata)

    def save(self, store_dir: Path) -> None:
        store_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(store_dir / "sticker_embeddings.npz", embeddings=self.embeddings)
        (store_dir / "sticker_index_meta.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, store_dir: Path) -> StickerVectorIndex:
        npz_path = store_dir / "sticker_embeddings.npz"
        meta_path = store_dir / "sticker_index_meta.json"
        if not npz_path.exists() or not meta_path.exists():
            return cls(embeddings=np.empty((0, 0), dtype=np.float32), metadata=[])
        with np.load(npz_path) as data:
            embeddings = data["embeddings"]
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(embeddings=embeddings, metadata=metadata)

    def search(
        self,
        query_embedding: Sequence[float] | np.ndarray,
        top_k: int = 5,
        frequency_boost: float = 0.03,
    ) -> list[StickerSearchResult]:
        """Devuelve los top_k stickers más afines por coseno + leve boost de frecuencia."""
        if len(self.metadata) == 0 or self.embeddings.size == 0:
            return []

        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        sims = self.embeddings @ q
        scored: list[tuple[float, dict[str, object]]] = []
        for sim, meta in zip(sims.tolist(), self.metadata, strict=True):
            use_count = int(meta["use_count"])
            score = float(sim) + frequency_boost * math.log1p(use_count)
            scored.append((score, meta))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            StickerSearchResult(
                sticker_id=str(meta["sticker_id"]),
                score=round(score, 4),
                use_count=int(meta["use_count"]),
                short_label=str(meta["short_label"]),
                canonical_path=str(meta["canonical_path"]),
            )
            for score, meta in scored[:top_k]
        ]
