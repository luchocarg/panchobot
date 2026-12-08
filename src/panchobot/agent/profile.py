"""Extracción de perfil de estilo y generación del pool de frases 0-token."""

from __future__ import annotations

import random
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path
from statistics import median

from panchobot.agent.llm import LLMProvider
from panchobot.agent.models import PersonaPhrasePool, StyleNotesResponse, StyleStats
from panchobot.ingestion.models import ChatMessage
from panchobot.stickers.models import StickerCatalog

WORD_RE = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ]{2,}")
LAUGH_RE = re.compile(r"\b(?:(?:ja){2,}[a-z]*|(?:je){2,}[a-z]*|xd+|jsjs+|jiji+)\b", re.IGNORECASE)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")

# Palabras funcionales comunes + placeholders de anonimización que no reflejan estilo propio
STOPWORDS = {
    "de",
    "la",
    "que",
    "el",
    "en",
    "y",
    "a",
    "los",
    "del",
    "se",
    "las",
    "por",
    "un",
    "para",
    "con",
    "no",
    "una",
    "su",
    "al",
    "lo",
    "como",
    "mas",
    "más",
    "pero",
    "sus",
    "le",
    "ya",
    "o",
    "este",
    "ha",
    "me",
    "si",
    "sí",
    "sin",
    "sobre",
    "entre",
    "cuando",
    "muy",
    "hay",
    "donde",
    "dónde",
    "porque",
    "todo",
    "esta",
    "está",
    "son",
    "eso",
    "esa",
    "ese",
    "es",
    "te",
    "tu",
    "tú",
    "mi",
    "yo",
    "vos",
    "nos",
    "les",
    "era",
    "fue",
    "ser",
    "tiene",
    "tengo",
    "hacer",
    "hace",
    "voy",
    "vas",
    "va",
    "van",
    "url",
    "email",
    "telefono",
    "persona",
    "dato",
    "sensible",
    "target",
    "sticker",
}


def compute_style_stats(
    messages_jsonl: Path,
    sticker_catalog: StickerCatalog | None = None,
    recent_days: int | None = 365,
    min_recent_messages: int = 150,
) -> StyleStats:
    """Analiza localmente mensajes anonimizados de Target priorizando el último año."""
    target_msgs: list[ChatMessage] = []
    with messages_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            msg = ChatMessage.model_validate_json(line)
            if not msg.is_target or msg.is_deleted:
                continue
            target_msgs.append(msg)

    applied_window_days: int | None = None
    selected = target_msgs
    if recent_days is not None and target_msgs:
        max_ts = max(m.timestamp for m in target_msgs)
        cutoff = max_ts - timedelta(days=recent_days)
        recent_only = [m for m in target_msgs if m.timestamp >= cutoff]
        if len(recent_only) >= min_recent_messages:
            selected = recent_only
            applied_window_days = recent_days

    total = 0
    text_msgs = 0
    sticker_msgs = 0
    char_lengths: list[int] = []
    word_lengths: list[int] = []
    lowercase_starts = 0
    ends_period = 0
    has_question = 0
    has_inv_question = 0
    has_exclamation = 0
    has_emoji = 0
    has_laugh = 0
    laugh_counter: Counter[str] = Counter()
    word_counter: Counter[str] = Counter()
    bigram_counter: Counter[str] = Counter()
    expressive_candidates: list[str] = []

    for msg in selected:
        total += 1
        if msg.sticker_file is not None:
            sticker_msgs += 1

        text = msg.text.strip()
        if not text:
            continue

        text_msgs += 1
        char_lengths.append(len(text))
        tokens = [w.lower() for w in WORD_RE.findall(text)]
        word_lengths.append(len(tokens))

        if (
            12 <= len(text) <= 90
            and "[URL]" not in text
            and "[TELEFONO]" not in text
            and "\n" not in text
        ):
            expressive_candidates.append(text)

        first_alpha = next((ch for ch in text if ch.isalpha()), None)
        if first_alpha is not None and first_alpha.islower():
            lowercase_starts += 1
        if text.endswith(".") and not text.endswith("..."):
            ends_period += 1
        if "?" in text:
            has_question += 1
        if "¿" in text:
            has_inv_question += 1
        if "!" in text:
            has_exclamation += 1
        if EMOJI_RE.search(text):
            has_emoji += 1

        laughs = LAUGH_RE.findall(text)
        if laughs:
            has_laugh += 1
            for lf in laughs:
                norm_lf = "jaja" if lf.lower().startswith("ja") else lf.lower()[:4]
                laugh_counter[norm_lf] += 1

        filtered = [
            t
            for t in tokens
            if t not in STOPWORDS and not t.startswith("persona_") and len(t) >= 3
        ]
        word_counter.update(filtered)
        for a, b in zip(filtered, filtered[1:], strict=False):
            bigram_counter[f"{a} {b}"] += 1

    # Muestra determinista de mensajes recientes reales para anclar modismos actuales
    rng = random.Random(42)
    unique_candidates = list(dict.fromkeys(expressive_candidates[-400:]))
    rng.shuffle(unique_candidates)
    recent_samples = unique_candidates[:15]

    denom_total = max(1, total)
    denom_text = max(1, text_msgs)
    dominant_laugh = laugh_counter.most_common(1)[0][0] if laugh_counter else "jaja"

    top_sticker_labels: list[str] = []
    if sticker_catalog is not None:
        for entry in sticker_catalog.stickers[:8]:
            if entry.analysis is not None:
                top_sticker_labels.append(
                    f"{entry.sticker_id} ({entry.use_count} usos): {entry.analysis.short_label}"
                )

    return StyleStats(
        total_messages=total,
        text_messages=text_msgs,
        sticker_messages=sticker_msgs,
        sticker_rate_pct=round(100.0 * sticker_msgs / denom_total, 2),
        avg_chars=round(sum(char_lengths) / denom_text, 1) if char_lengths else 0.0,
        median_chars=round(float(median(char_lengths)), 1) if char_lengths else 0.0,
        avg_words=round(sum(word_lengths) / denom_text, 1) if word_lengths else 0.0,
        lowercase_start_pct=round(100.0 * lowercase_starts / denom_text, 1),
        ends_with_period_pct=round(100.0 * ends_period / denom_text, 1),
        question_mark_pct=round(100.0 * has_question / denom_text, 1),
        inv_question_pct=round(100.0 * has_inv_question / denom_text, 1),
        exclamation_pct=round(100.0 * has_exclamation / denom_text, 1),
        emoji_rate_pct=round(100.0 * has_emoji / denom_text, 1),
        laugh_rate_pct=round(100.0 * has_laugh / denom_text, 1),
        dominant_laugh=dominant_laugh,
        top_words=word_counter.most_common(25),
        top_bigrams=bigram_counter.most_common(15),
        top_sticker_labels=top_sticker_labels,
        recent_window_days=applied_window_days,
        recent_sample_messages=recent_samples,
    )


def render_persona_profile_markdown(
    stats: StyleStats,
    target_name: str = "Pancho",
    extra_notes: str = "",
    bio_markdown: str = "",
) -> str:
    """Genera el archivo editable persona_profile.md a partir de estadísticas reales y bio."""
    words_line = ", ".join(w for w, _ in stats.top_words[:20]) or "(sin datos)"
    bigrams_line = ", ".join(b for b, _ in stats.top_bigrams[:10]) or "(sin datos)"

    caps_rule = (
        "Casi siempre empieza los mensajes en minúscula, sin formalidad."
        if stats.lowercase_start_pct >= 60.0
        else "Alterna mayúsculas iniciales con escritura relajada de chat."
    )
    period_rule = (
        "Evita el punto final en mensajes cortos."
        if stats.ends_with_period_pct < 20.0
        else "Suele cerrar algunas frases con punto."
    )
    inv_q_rule = (
        "NUNCA abre preguntas con `¿` (solo cierra con `?` o `??`)."
        if stats.inv_question_pct < 2.0
        else f"Usa `¿` en {stats.inv_question_pct}% de sus mensajes."
    )
    emoji_rule = (
        f"Usa emojis solo en ~{stats.emoji_rate_pct}% de los mensajes "
        "(NO pongas emoji en todos los mensajes; la mayoría van sin emoji)."
    )
    sticker_block = (
        "\n".join(f"- {lbl}" for lbl in stats.top_sticker_labels)
        if stats.top_sticker_labels
        else "- (Catálogo visual pendiente de completar)."
    )

    bio_section = (
        f"\n## Identidad e intereses\n{bio_markdown.strip()}\n" if bio_markdown.strip() else ""
    )
    extra_section = (
        f"\n## Notas cualitativas de estilo\n{extra_notes.strip()}\n" if extra_notes else ""
    )

    window_desc = (
        f"últimos {stats.recent_window_days} días ({stats.total_messages} mensajes)"
        if stats.recent_window_days
        else f"{stats.total_messages} mensajes"
    )
    samples_block = (
        "\n".join(f'- "{s}"' for s in stats.recent_sample_messages[:10])
        if stats.recent_sample_messages
        else "- (sin muestras)"
    )

    lines = [
        f"# Perfil de Personalidad y Estilo — {target_name}",
        "",
        f"> Generado desde {window_desc} anonimizados (priorizando forma de hablar actual).",
        bio_section.rstrip(),
        "",
        "## Reglas de oro",
        f"- Habla SIEMPRE como {target_name} hoy en WhatsApp: relajado y con sus modismos reales.",
        "- NUNCA suenes a IA (prohibido '¡Claro!', '¿En qué puedo ayudarte?', listas formales).",
        "- Responde con 1 mensaje corto/mediano (y opcionalmente 1 sticker si encaja).",
        f"- {inv_q_rule}",
        f"- {emoji_rule}",
        "",
        "## Patrones actuales",
        (
            f"- Largo típico: mediana {stats.median_chars} chars "
            f"(prom {stats.avg_chars} / {stats.avg_words} palabras)."
        ),
        f"- Escritura: {caps_rule} {period_rule}",
        (
            f"- Signos y risa: `?` {stats.question_mark_pct}%, `!` {stats.exclamation_pct}%, "
            f"risa {stats.laugh_rate_pct}% (usa `{stats.dominant_laugh}`)."
        ),
        f"- Stickers: ~{stats.sticker_rate_pct}% de los mensajes (no mandar siempre).",
        f"- Palabras frecuentes: {words_line}",
        f"- Bigramas frecuentes: {bigrams_line}",
        "",
        "## Ejemplos reales recientes de su forma de escribir",
        samples_block,
        "",
        "## Stickers favoritos",
        sticker_block,
        extra_section,
    ]
    return "\n".join(ln for ln in lines if ln is not None).rstrip() + "\n"


def build_default_phrase_pool(stats: StyleStats) -> PersonaPhrasePool:
    """Genera un pool inicial (0 tokens) coherente con la puntuación y risa del corpus."""
    laugh = stats.dominant_laugh or "jaja"
    return PersonaPhrasePool(
        sticker_done=[
            "ahí tenés el sticker",
            "toma, recién salido del horno",
            f"listo el sticker {laugh}",
            "ahí te lo armé, disfrutalo",
            "ya está, guardalo bien eh",
            "ahí va el sticker",
        ],
        permission_denied=[
            "eh pará, eso es solo para los admins",
            f"no tenés permisos para eso {laugh}",
            "eso lo manejan solo los admins del grupo",
            "buen intento, pero necesitás ser admin",
            "no puedo hacer eso para vos, pedile a un admin",
        ],
        cooldown_active=[
            "aguantá un toque que recién tiraste uno",
            "pará un cachito, dejame respirar",
            f"bajá un cambio {laugh}, probá en unos segundos",
            "tranqui, esperá un ratito antes de mandar otro comando",
        ],
        generic_error=[
            "uy, algo se rompió con eso, probá de nuevo",
            "no pude hacerlo, tirame el comando otra vez",
            "falló feo esto, fijate si pasaste bien el link o archivo",
            "ni idea qué pasó pero explotó, reintentá en un toque",
        ],
        sorteo_intro=[
            "y el elegido es: {result}",
            "salió sorteado: {result}",
            f"la suerte habló: {{result}} {laugh}",
            "sin reclamos eh, tocó: {result}",
            "ganó: {result}",
        ],
        bot_silenced=[
            "listo, me callo un rato en el grupo general",
            "ok, modo silencio activado hasta que me avisen",
            "bueno che, no molesto más hasta nuevo aviso",
        ],
        bot_activated=[
            "volví, a ver qué cuentan",
            "activado de nuevo en el grupo general",
            f"ya estoy de vuelta {laugh}",
        ],
    )


def distill_style_notes_with_llm(
    provider: LLMProvider,
    model: str,
    target_name: str,
    recent_messages: list[str],
) -> str:
    """Usa 1 llamada LLM para destilar modismos actuales exactos desde mensajes del último año."""
    sample_block = "\n".join(f"- {m}" for m in recent_messages[:60])
    prompt = (
        f"Analiza estos mensajes reales del ÚLTIMO AÑO de {target_name} en WhatsApp.\n"
        "Extrae únicamente sus modismos reales, muletillas, jerga, forma exacta de reírse, "
        "saludos, abreviaciones y reglas de tono para imitarlo fielmente.\n"
        "NO incluyas nombres propios ni apodos de otras personas del chat.\n"
        "Sé concreto y cita palabras/expresiones exactas que aparezcan en los mensajes.\n\n"
        f"MENSAJES RECIENTES:\n{sample_block}"
    )
    res = provider.generate_structured(
        model=model,
        prompt=prompt,
        response_schema=StyleNotesResponse,
        temperature=0.3,
    )
    notes = StyleNotesResponse.model_validate(res.parsed)
    lines: list[str] = []
    if notes.modismos_y_muletillas:
        lines.append("- Modismos y muletillas actuales: " + ", ".join(notes.modismos_y_muletillas))
    for rule in notes.reglas_de_tono:
        lines.append(f"- {rule}")
    if notes.evitar:
        lines.append("- Evitar siempre: " + ", ".join(notes.evitar))
    return "\n".join(lines)


def generate_phrase_pool_with_llm(
    provider: LLMProvider,
    model: str,
    profile_markdown: str,
    sample_replies: list[str],
) -> PersonaPhrasePool:
    """Usa 1 llamada LLM para refinar el pool 0-token con los modismos actuales de la persona."""
    examples = "\n".join(f"- {r}" for r in sample_replies[:30])
    prompt = (
        "Con base en este perfil actual (incluyendo su país/dialecto) y mensajes reales del "
        "último año, genera un banco de frases cortas (6 variantes por categoría) escritas "
        "exactamente como hablaría esta persona para responder comandos del bot sin sonar IA.\n"
        "En sorteo_intro incluye exactamente {result} donde irá el ganador.\n\n"
        f"PERFIL:\n{profile_markdown}\n\n"
        f"EJEMPLOS RECIENTES:\n{examples}"
    )
    res = provider.generate_structured(
        model=model,
        prompt=prompt,
        response_schema=PersonaPhrasePool,
        temperature=0.6,
    )
    return PersonaPhrasePool.model_validate(res.parsed)


def save_phrase_pool(pool: PersonaPhrasePool, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pool.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_phrase_pool(path: Path) -> PersonaPhrasePool:
    if not path.exists():
        return PersonaPhrasePool()
    return PersonaPhrasePool.model_validate_json(path.read_text(encoding="utf-8"))
