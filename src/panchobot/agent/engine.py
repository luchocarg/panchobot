"""Motor conversacional del agente (RAG + Stickers + Memoria + Voz híbrida)."""

from __future__ import annotations

import json
import logging
import random
import re
from datetime import datetime

from google import genai

from panchobot.agent.llm import LLMProvider, LLMRateLimitError, build_llm_provider
from panchobot.agent.models import (
    AgentResponse,
    AgentTurnResult,
    AnnouncementRequest,
    ExtractedFactsResponse,
    PersonaPhrasePool,
)
from panchobot.agent.profile import build_default_phrase_pool, load_phrase_pool
from panchobot.config import Settings
from panchobot.memory.models import HistoryMessage, MemoryFact, RetrievedExample
from panchobot.memory.rag import StyleRagIndex
from panchobot.memory.store import MemoryStore
from panchobot.stickers.cataloger import StickerVectorIndex
from panchobot.stickers.dedup import load_catalog
from panchobot.stickers.models import StickerCatalog, StickerEntry, StickerSearchResult

logger = logging.getLogger(__name__)

MEMORY_CUE_RE = re.compile(
    r"\b(?:me mud\w*|cumpl\w*|trabaj\w*|labur\w*|estudi\w*|facu\w*|parcial\w*|examen\w*|viaj\w*|"
    r"me llamo|me gusta|odio|prefiero|arranqu\w*|empec\w*|compr\w*|novi[oa]s?|pareja|hij[oa]s?|"
    r"perro|gato|viernes|sábado|domingo|lunes|martes|miércoles|jueves|mañana|semana que viene)\b",
    re.IGNORECASE,
)


class PanchobotAgent:
    """Agente conversacional con personalidad, RAG, catálogo de stickers y memoria SQLite."""

    def __init__(
        self,
        settings: Settings,
        memory_store: MemoryStore,
        style_rag: StyleRagIndex,
        sticker_catalog: StickerCatalog | None = None,
        sticker_index: StickerVectorIndex | None = None,
        persona_profile: str = "",
        phrase_pool: PersonaPhrasePool | None = None,
        client: genai.Client | None = None,
        llm_provider: LLMProvider | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.settings = settings
        self.memory = memory_store
        self.style_rag = style_rag
        self.sticker_catalog = sticker_catalog
        self.sticker_index = sticker_index
        self.persona_profile = persona_profile or (
            f"Hablá de forma relajada y natural como {settings.target_person_name} en WhatsApp."
        )
        self.phrase_pool = phrase_pool or PersonaPhrasePool()
        self._client = client
        self._llm_provider = llm_provider
        self._rng = rng or random.Random()

        self._stickers_by_id: dict[str, StickerEntry] = {}
        if sticker_catalog is not None:
            for entry in sticker_catalog.stickers:
                self._stickers_by_id[entry.sticker_id] = entry

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        client: genai.Client | None = None,
    ) -> PanchobotAgent:
        """Carga automáticamente perfil, pool, RAG, stickers y SQLite desde data/."""
        memory = MemoryStore(settings.store_dir / "memory.db")
        style_rag = StyleRagIndex.load(settings.store_dir)
        catalog = load_catalog(settings.processed_dir / "sticker_catalog.json")
        sticker_index = StickerVectorIndex.load(settings.store_dir)

        profile_path = settings.processed_dir / "persona_profile.md"
        profile_text = (
            profile_path.read_text(encoding="utf-8") if profile_path.exists() else ""
        )

        phrases_path = settings.processed_dir / "persona_phrases.json"
        if phrases_path.exists():
            phrase_pool = load_phrase_pool(phrases_path)
        else:
            from panchobot.agent.models import StyleStats

            phrase_pool = build_default_phrase_pool(
                StyleStats(
                    total_messages=0,
                    text_messages=0,
                    sticker_messages=0,
                    sticker_rate_pct=6.0,
                    avg_chars=30.0,
                    median_chars=25.0,
                    avg_words=6.0,
                    lowercase_start_pct=80.0,
                    ends_with_period_pct=10.0,
                    question_mark_pct=15.0,
                    exclamation_pct=5.0,
                    laugh_rate_pct=15.0,
                )
            )

        return cls(
            settings=settings,
            memory_store=memory,
            style_rag=style_rag,
            sticker_catalog=catalog,
            sticker_index=sticker_index,
            persona_profile=profile_text,
            phrase_pool=phrase_pool,
            client=client,
        )

    def _get_llm(self) -> LLMProvider:
        if self._llm_provider is None:
            self._llm_provider = build_llm_provider(
                self.settings,
                gemini_client=self._client,
            )
        return self._llm_provider

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self.settings.gemini_api_key.strip():
                raise ValueError("GEMINI_API_KEY es obligatoria para embeddings de Gemini.")
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def _embed_query(self, text: str) -> list[float] | None:
        """Genera 1 embedding de consulta solo si hay índices vectoriales y clave Gemini."""
        needs_embedding = (
            self.style_rag.embeddings.size > 0
            or (self.sticker_index is not None and self.sticker_index.embeddings.size > 0)
        )
        if not needs_embedding or not text.strip():
            return None
        if self._client is None and not self.settings.gemini_api_key.strip():
            return None
        try:
            client = self._get_client()
            res = client.models.embed_content(
                model=self.settings.gemini_embedding_model,
                contents=[text],
            )
            return list(res.embeddings[0].values)
        except Exception:
            return None

    def _retrieve_candidate_stickers(
        self,
        query_embedding: list[float] | None,
        top_k: int = 5,
    ) -> list[StickerSearchResult]:
        if (
            self.sticker_index is not None
            and query_embedding is not None
            and len(self.sticker_index.metadata) > 0
        ):
            return self.sticker_index.search(query_embedding, top_k=top_k)

        # Fallback sin embedding: top stickers más usados que tengan análisis visual
        if self.sticker_catalog is None:
            return []
        candidates: list[StickerSearchResult] = []
        for entry in self.sticker_catalog.stickers:
            if entry.analysis is None:
                continue
            candidates.append(
                StickerSearchResult(
                    sticker_id=entry.sticker_id,
                    score=0.0,
                    use_count=entry.use_count,
                    short_label=entry.analysis.short_label,
                    canonical_path=entry.canonical_path,
                )
            )
            if len(candidates) >= top_k:
                break
        return candidates

    def _format_examples_block(self, examples: list[RetrievedExample]) -> str:
        if not examples:
            return "(Sin ejemplos históricos recuperados)."
        blocks: list[str] = []
        for idx, ex in enumerate(examples, start=1):
            stk = f" [STICKER: {ex.sticker_id}]" if ex.sticker_id else ""
            blocks.append(
                f"Ejemplo {idx} ({'grupo' if ex.is_group else 'privado'}):\n"
                f"{ex.context_text}\n"
                f"-> Respuesta real: {ex.target_text}{stk}"
            )
        return "\n\n".join(blocks)

    def _format_stickers_block(self, candidates: list[StickerSearchResult]) -> str:
        if not candidates:
            return "(No hay stickers candidatos disponibles; devolvé sticker_id=null)."
        lines: list[str] = []
        for c in candidates:
            entry = self._stickers_by_id.get(c.sticker_id)
            if entry and entry.analysis:
                a = entry.analysis
                emos = ", ".join(a.emotions[:4])
                trigs = "; ".join(a.usage_triggers[:2])
                lines.append(
                    f"- {c.sticker_id} ({c.use_count} usos): {a.short_label} | "
                    f"emociones: {emos} | cuándo usarlo: {trigs}"
                )
            else:
                lines.append(f"- {c.sticker_id} ({c.use_count} usos): {c.short_label}")
        return "\n".join(lines)

    def _format_facts_block(self, facts: list[MemoryFact]) -> str:
        if not facts:
            return "(Sin recuerdos previos relevantes para este chat)."
        return "\n".join(f"- [{f.subject_alias}] {f.content}" for f in facts)

    def _format_history_block(self, history: list[HistoryMessage]) -> str:
        if not history:
            return "(Inicio de la conversación)."
        lines: list[str] = []
        for m in history:
            stk = f" [STICKER: {m.sticker_id}]" if m.sticker_id else ""
            lines.append(f"{m.sender_alias}: {m.text}{stk}".strip())
        return "\n".join(lines)

    def _validate_sticker_id(self, sticker_id: str | None) -> tuple[str | None, str | None]:
        if not sticker_id:
            return None, None
        clean_id = sticker_id.strip()
        entry = self._stickers_by_id.get(clean_id)
        if entry is None:
            return None, None
        full_path = (self.settings.data_dir / entry.canonical_path).as_posix()
        return clean_id, full_path

    def _should_extract_memory(self, chat_id: str, message: str) -> bool:
        """Dispara extracción solo ante pistas concretas o cada 4 mensajes para ahorrar tokens."""
        clean = message.strip()
        if len(clean) < 24:
            return False
        if MEMORY_CUE_RE.search(clean):
            return True
        recent = self.memory.get_recent_messages(chat_id, limit=8)
        user_turns = sum(1 for m in recent if not m.is_bot)
        return user_turns > 0 and user_turns % 4 == 0

    def _extract_and_save_facts(
        self,
        chat_id: str,
        sender_alias: str,
        message: str,
        bot_reply: str | None,
    ) -> list[str]:
        """Extrae hechos duraderos del turno usando el modelo liviano (Flash-Lite / 20b)."""
        if not self._should_extract_memory(chat_id, message):
            return []

        prompt = (
            "Analizá este intercambio de WhatsApp y extraé SOLO hechos duraderos o concretos "
            "que valga la pena recordar en futuras conversaciones (ej. planes, gustos, trabajo, "
            "estudios, cumpleaños, problemas o proyectos de alguien).\n"
            "Si es charla pasajera o un chiste sin datos nuevos, devolvé una lista vacía.\n\n"
            f"{sender_alias}: {message}\n"
            f"{self.settings.target_person_name}: {bot_reply or ''}"
        )
        try:
            llm = self._get_llm()
            lite_model = self.settings.active_lite_model
            res = llm.generate_structured(
                model=lite_model,
                prompt=prompt,
                response_schema=ExtractedFactsResponse,
                temperature=0.1,
            )
            self.memory.log_token_usage(
                chat_id=chat_id,
                model=lite_model,
                operation="memory_extract",
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
            )
            parsed = ExtractedFactsResponse.model_validate(res.parsed)
        except Exception:
            return []

        saved: list[str] = []
        for item in parsed.facts[:3]:
            emb = self._embed_query(item.content)
            fact = self.memory.add_fact(
                chat_id=chat_id,
                subject_alias=item.subject_alias or sender_alias,
                content=item.content,
                importance=item.importance,
                embedding=emb,
            )
            if fact is not None:
                saved.append(fact.content)
        return saved

    def reply(
        self,
        chat_id: str,
        sender_alias: str,
        message: str,
        is_group: bool = False,
        timestamp: datetime | None = None,
        extract_memory: bool = True,
        history_limit: int = 6,
        rag_top_k: int = 4,
        sticker_top_k: int = 4,
    ) -> AgentTurnResult:
        """Genera una respuesta estructurada (1 texto + sticker opcional) y actualiza memoria."""
        history = self.memory.get_recent_messages(chat_id, limit=history_limit)
        recent_snippet = "\n".join(f"{m.sender_alias}: {m.text}" for m in history[-3:] if m.text)
        query_text = f"{recent_snippet}\n{sender_alias}: {message}".strip()
        query_embedding = self._embed_query(query_text)

        retrieved_examples = self.style_rag.search(
            query_text=query_text,
            query_embedding=query_embedding,
            is_group=is_group,
            top_k=rag_top_k,
        )
        retrieved_facts = self.memory.search_facts(
            chat_id=chat_id,
            query_text=message,
            query_embedding=query_embedding,
            top_k=5,
        )
        candidate_stickers = self._retrieve_candidate_stickers(
            query_embedding=query_embedding,
            top_k=sticker_top_k,
        )

        system_instruction = (
            f"{self.persona_profile}\n\n"
            "## Reglas estrictas de salida\n"
            "- Devuelve JSON { text, sticker_id, reasoning } (deja reasoning en null).\n"
            "- Envía 1 solo mensaje corto y natural usando su dialecto y modismos actuales.\n"
            "- Solo elige un sticker_id que aparezca en los candidatos (85%-90% de las veces null)."
        )

        facts_blk = self._format_facts_block(retrieved_facts)
        examples_blk = self._format_examples_block(retrieved_examples)
        stickers_blk = self._format_stickers_block(candidate_stickers)
        history_blk = self._format_history_block(history)
        user_prompt = (
            f"Contexto: {'Grupo de WhatsApp' if is_group else 'Chat privado 1 a 1'}\n\n"
            f"### Memoria a largo plazo de este chat\n{facts_blk}\n\n"
            f"### Ejemplos reales de cómo habla en situaciones parecidas\n{examples_blk}\n\n"
            f"### Stickers candidatos disponibles\n{stickers_blk}\n\n"
            f"### Historial reciente\n{history_blk}\n\n"
            f"### Nuevo mensaje recibido\n{sender_alias}: {message}\n\n"
            "Responde ahora como esta persona."
        )

        llm = self._get_llm()
        chat_model = self.settings.active_chat_model
        used_model = chat_model
        try:
            res = llm.generate_structured(
                model=chat_model,
                prompt=user_prompt,
                system_instruction=system_instruction,
                response_schema=AgentResponse,
                temperature=0.8,
            )
        except LLMRateLimitError as exc:
            lite_model = self.settings.active_lite_model
            if lite_model and lite_model != chat_model:
                logger.warning(
                    "Rate limit en %s (%s); haciendo fallback automático a %s",
                    chat_model,
                    "TPD/diario" if exc.is_daily_limit else "TPM/temporal",
                    lite_model,
                )
                used_model = lite_model
                res = llm.generate_structured(
                    model=lite_model,
                    prompt=user_prompt,
                    system_instruction=system_instruction,
                    response_schema=AgentResponse,
                    temperature=0.8,
                )
            else:
                raise
        self.memory.log_token_usage(
            chat_id=chat_id,
            model=used_model,
            operation="chat_reply",
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
        )

        parsed = AgentResponse.model_validate(res.parsed)
        valid_sticker_id, sticker_path = self._validate_sticker_id(parsed.sticker_id)
        final_response = parsed.model_copy(update={"sticker_id": valid_sticker_id})

        # Persistir turno en el historial SQLite
        self.memory.add_message(
            chat_id=chat_id,
            sender_alias=sender_alias,
            text=message,
            is_bot=False,
            timestamp=timestamp,
        )
        self.memory.add_message(
            chat_id=chat_id,
            sender_alias=self.settings.target_person_name,
            text=final_response.text or "",
            sticker_id=final_response.sticker_id,
            is_bot=True,
        )

        extracted_facts: list[str] = []
        if extract_memory:
            extracted_facts = self._extract_and_save_facts(
                chat_id=chat_id,
                sender_alias=sender_alias,
                message=message,
                bot_reply=final_response.text,
            )

        return AgentTurnResult(
            response=final_response,
            sticker_path=sticker_path,
            retrieved_examples=retrieved_examples,
            retrieved_facts=retrieved_facts,
            candidate_stickers=candidate_stickers,
            extracted_facts=extracted_facts,
            used_model=used_model,
        )

    def announce(self, request: AnnouncementRequest) -> AgentResponse:
        """Capa de voz híbrida: pool 0-token para comandos repetitivos o Flash-Lite con contexto."""
        # 1) Ruta 0-token si corresponde a una categoría del pool pre-generado
        if request.phrase_category is not None:
            pool_list: list[str] = getattr(self.phrase_pool, request.phrase_category, [])
            if pool_list:
                template = self._rng.choice(pool_list)
                try:
                    rendered = template.format(**request.payload)
                except KeyError:
                    rendered = template
                return AgentResponse(
                    text=rendered,
                    sticker_id=None,
                    reasoning=f"pool_0_token:{request.phrase_category}",
                )

        # 2) Ruta liviana con contexto (Gemini Flash-Lite) para eventos, recordatorios, !musica...
        payload_text = json.dumps(request.payload, ensure_ascii=False)
        query_embedding = self._embed_query(f"{request.kind} {payload_text}")
        candidates = self._retrieve_candidate_stickers(query_embedding=query_embedding, top_k=4)

        system_instruction = (
            f"{self.persona_profile}\n\n"
            "Redacta un aviso o confirmación breve de WhatsApp con su forma exacta de hablar.\n"
            "Devuelve JSON { text, sticker_id, reasoning } (reasoning en null). "
            "Usa sticker_id solo si aparece en los candidatos y encaja; si no, null."
        )
        prompt = (
            f"Tipo de aviso: {request.kind}\n"
            f"Datos estructurados: {payload_text}\n\n"
            f"Stickers candidatos:\n{self._format_stickers_block(candidates)}\n\n"
            "Escribe el mensaje tal como se lo diría al grupo o persona."
        )

        llm = self._get_llm()
        lite_model = self.settings.active_lite_model
        res = llm.generate_structured(
            model=lite_model,
            prompt=prompt,
            system_instruction=system_instruction,
            response_schema=AgentResponse,
            temperature=0.7,
        )
        self.memory.log_token_usage(
            chat_id=request.chat_id,
            model=lite_model,
            operation=f"announce_{request.kind}",
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
        )
        parsed = AgentResponse.model_validate(res.parsed)
        valid_sticker_id, _ = self._validate_sticker_id(parsed.sticker_id)
        return parsed.model_copy(update={"sticker_id": valid_sticker_id})
