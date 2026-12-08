"""Índice RAG de turnos reales (vectorial + fallback léxico BM25 con boost por recencia)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from panchobot.ingestion.models import ConversationTurn
from panchobot.memory.models import RetrievedExample

WORD_RE = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9]{2,}")

# Respuestas demasiado cortas/genéricas sin sticker aportan poco como ejemplos few-shot
LOW_SIGNAL_EXACT = {
    "si",
    "sí",
    "no",
    "ok",
    "okay",
    "dale",
    "jaja",
    "jajaja",
    "xd",
    "mal",
    "bien",
    "bueno",
    "claro",
    "sep",
    "nop",
}


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in WORD_RE.findall(text)]


def _format_turn_context(turn: ConversationTurn) -> str:
    lines: list[str] = []
    for ctx in turn.context[-4:]:
        piece = ctx.text.strip()
        if ctx.sticker_file:
            piece = f"{piece} [STICKER]".strip()
        if piece:
            lines.append(f"{ctx.sender}: {piece}")
    return "\n".join(lines)


def _is_high_signal_turn(turn: ConversationTurn) -> bool:
    """Filtra turnos sin contexto o demasiado vacíos para mejorar la calidad del RAG."""
    if not turn.context:
        return False
    text = turn.target_text.strip()
    if turn.primary_sticker is not None:
        return True
    if len(text) < 4:
        return False
    return text.lower() not in LOW_SIGNAL_EXACT


class StyleRagIndex:
    """Índice local de ejemplos reales (contexto -> respuesta + sticker) para few-shot RAG."""

    def __init__(
        self,
        records: list[dict[str, object]],
        embeddings: np.ndarray | None = None,
    ) -> None:
        self.records = records
        self.embeddings = (
            embeddings.astype(np.float32)
            if embeddings is not None and embeddings.size > 0
            else np.empty((0, 0), dtype=np.float32)
        )
        self._doc_tokens: list[list[str]] = []
        self._doc_freq: Counter[str] = Counter()
        self._avg_doc_len: float = 1.0
        self._min_ts: float = 0.0
        self._max_ts: float = 1.0
        self._build_lexical_structures()

    def _build_lexical_structures(self) -> None:
        self._doc_tokens = []
        self._doc_freq = Counter()
        timestamps: list[float] = []

        for rec in self.records:
            combined = f"{rec.get('context_text', '')} {rec.get('target_text', '')}"
            toks = _tokenize(combined)
            self._doc_tokens.append(toks)
            for unique_tok in set(toks):
                self._doc_freq[unique_tok] += 1
            ts_str = str(rec.get("timestamp", ""))
            if ts_str:
                try:
                    timestamps.append(datetime.fromisoformat(ts_str).timestamp())
                except ValueError:
                    pass

        total_len = sum(len(t) for t in self._doc_tokens)
        self._avg_doc_len = (total_len / len(self._doc_tokens)) if self._doc_tokens else 1.0
        if timestamps:
            self._min_ts = min(timestamps)
            self._max_ts = max(timestamps)

    @classmethod
    def build_from_jsonl(
        cls,
        train_jsonl: Path,
        sticker_file_to_id: dict[str, str] | None = None,
        embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
        max_turns: int | None = None,
    ) -> StyleRagIndex:
        """Construye el índice RAG curando turnos de train.jsonl (con o sin embeddings)."""
        sticker_map = sticker_file_to_id or {}
        turns: list[ConversationTurn] = []
        with train_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                turn = ConversationTurn.model_validate_json(line)
                if _is_high_signal_turn(turn):
                    turns.append(turn)

        # Si se limita max_turns, priorizar los turnos más recientes
        turns.sort(key=lambda t: t.timestamp)
        if max_turns is not None and len(turns) > max_turns:
            turns = turns[-max_turns:]

        records: list[dict[str, object]] = []
        embed_inputs: list[str] = []
        for turn in turns:
            ctx_text = _format_turn_context(turn)
            if not ctx_text:
                continue
            resolved_sticker = (
                sticker_map.get(turn.primary_sticker) if turn.primary_sticker else None
            )
            records.append(
                {
                    "turn_id": turn.turn_id,
                    "chat_id": turn.chat_id,
                    "is_group": turn.is_group,
                    "timestamp": turn.timestamp.isoformat(),
                    "context_text": ctx_text,
                    "target_text": turn.target_text,
                    "sticker_id": resolved_sticker,
                }
            )
            embed_inputs.append(ctx_text)

        embeddings: np.ndarray | None = None
        if embed_fn is not None and embed_inputs:
            embeddings = embed_fn(embed_inputs)

        return cls(records=records, embeddings=embeddings)

    def save(self, store_dir: Path) -> None:
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / "style_rag_meta.json").write_text(
            json.dumps(self.records, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if self.embeddings.size > 0:
            np.savez_compressed(
                store_dir / "style_rag_embeddings.npz",
                embeddings=self.embeddings,
            )

    @classmethod
    def load(cls, store_dir: Path) -> StyleRagIndex:
        meta_path = store_dir / "style_rag_meta.json"
        if not meta_path.exists():
            return cls(records=[], embeddings=None)
        records = json.loads(meta_path.read_text(encoding="utf-8"))
        npz_path = store_dir / "style_rag_embeddings.npz"
        embeddings: np.ndarray | None = None
        if npz_path.exists():
            with np.load(npz_path) as data:
                embeddings = data["embeddings"]
        return cls(records=records, embeddings=embeddings)

    def _bm25_scores(self, query_text: str) -> np.ndarray:
        n_docs = len(self.records)
        scores = np.zeros(n_docs, dtype=np.float32)
        q_tokens = _tokenize(query_text)
        if not q_tokens or n_docs == 0:
            return scores

        k1 = 1.5
        b = 0.75
        for idx, doc_toks in enumerate(self._doc_tokens):
            if not doc_toks:
                continue
            tf_map = Counter(doc_toks)
            doc_len = len(doc_toks)
            score = 0.0
            for qt in q_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(qt, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_doc_len))
                score += idf * (tf * (k1 + 1.0)) / denom
            scores[idx] = score

        max_s = float(scores.max()) if n_docs > 0 else 0.0
        if max_s > 0:
            scores /= max_s
        return scores

    def _recency_scores(self, recent_days: int = 365) -> np.ndarray:
        """Prioriza fuertemente los últimos 365 días y penaliza mensajes de hace años."""
        n_docs = len(self.records)
        if n_docs == 0 or self._max_ts <= self._min_ts:
            return np.zeros(n_docs, dtype=np.float32)
        recent_window_sec = float(max(1, recent_days) * 86400)
        vals = np.zeros(n_docs, dtype=np.float32)
        for i, rec in enumerate(self.records):
            try:
                ts = datetime.fromisoformat(str(rec["timestamp"])).timestamp()
                age_sec = max(0.0, self._max_ts - ts)
                if age_sec <= recent_window_sec:
                    # Rango [0.65, 1.0] dentro del último año
                    vals[i] = 0.65 + 0.35 * (1.0 - age_sec / recent_window_sec)
                else:
                    # Caída exponencial fuerte para mensajes de hace 2-5 años: <= 0.25
                    extra_years = (age_sec - recent_window_sec) / (365.0 * 86400.0)
                    vals[i] = 0.25 * math.exp(-0.9 * extra_years)
            except ValueError:
                vals[i] = 0.0
        return vals

    def search(
        self,
        query_text: str,
        query_embedding: Sequence[float] | np.ndarray | None = None,
        is_group: bool | None = None,
        top_k: int = 4,
        recency_boost: float = 0.30,
    ) -> list[RetrievedExample]:
        """Recupera los top_k turnos más afines usando similitud híbrida + recencia."""
        n_docs = len(self.records)
        if n_docs == 0:
            return []

        lexical = self._bm25_scores(query_text)
        has_vectors = (
            query_embedding is not None
            and self.embeddings.size > 0
            and self.embeddings.shape[0] == n_docs
        )
        if has_vectors:
            q_vec = np.asarray(query_embedding, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm > 0:
                q_vec = q_vec / q_norm
            vec_scores = self.embeddings @ q_vec
            base_scores = 0.75 * vec_scores + 0.25 * lexical
        else:
            base_scores = lexical

        recency = self._recency_scores()
        final_scores = base_scores + recency_boost * recency

        # Pequeño bonus si coincide el tipo de chat (grupo vs. 1 a 1)
        if is_group is not None:
            for i, rec in enumerate(self.records):
                if bool(rec.get("is_group")) == is_group:
                    final_scores[i] += 0.02

        top_indices = np.argsort(final_scores)[::-1][:top_k]
        results: list[RetrievedExample] = []
        for idx in top_indices.tolist():
            rec = self.records[idx]
            results.append(
                RetrievedExample(
                    turn_id=str(rec["turn_id"]),
                    chat_id=str(rec["chat_id"]),
                    is_group=bool(rec["is_group"]),
                    timestamp=datetime.fromisoformat(str(rec["timestamp"])),
                    context_text=str(rec["context_text"]),
                    target_text=str(rec["target_text"]),
                    sticker_id=str(rec["sticker_id"]) if rec.get("sticker_id") else None,
                    score=round(float(final_scores[idx]), 4),
                )
            )
        return results
