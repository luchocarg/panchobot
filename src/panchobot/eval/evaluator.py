"""Evaluador offline sobre val.jsonl (métricas deterministas + LLM-as-a-judge opcional)."""

from __future__ import annotations

import json
import random
import re
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from google.genai import types

from panchobot.agent.engine import PanchobotAgent
from panchobot.eval.models import EvalCaseResult, EvalReport, JudgeScore
from panchobot.ingestion.models import ConversationTurn
from panchobot.memory.store import MemoryStore

WORD_RE = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9]{2,}")


def _token_overlap(a: str, b: str) -> float:
    ta = {w.lower() for w in WORD_RE.findall(a)}
    tb = {w.lower() for w in WORD_RE.findall(b)}
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return round(len(ta & tb) / len(ta | tb), 4)


def sample_validation_turns(
    val_jsonl: Path,
    limit: int = 20,
    seed: int = 42,
) -> list[ConversationTurn]:
    """Toma una muestra estratificada de val.jsonl mezclando turnos con y sin sticker."""
    with_sticker: list[ConversationTurn] = []
    text_only: list[ConversationTurn] = []

    with val_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            turn = ConversationTurn.model_validate_json(line)
            if not turn.context:
                continue
            if turn.primary_sticker is not None:
                with_sticker.append(turn)
            elif len(turn.target_text.strip()) >= 4:
                text_only.append(turn)

    rng = random.Random(seed)
    rng.shuffle(with_sticker)
    rng.shuffle(text_only)

    all_valid = with_sticker + text_only
    if limit <= 0 or limit >= len(all_valid):
        return sorted(all_valid, key=lambda t: t.timestamp)

    # Incluir ~20% de turnos con sticker (si existen) para evaluar también selección de stickers
    target_stk = min(len(with_sticker), max(1, round(limit * 0.2))) if with_sticker else 0
    selected = with_sticker[:target_stk] + text_only[: max(0, limit - target_stk)]
    if len(selected) < limit:
        remaining = [t for t in all_valid if t not in selected]
        selected.extend(remaining[: limit - len(selected)])
    return sorted(selected[:limit], key=lambda t: t.timestamp)


def _judge_case(
    agent: PanchobotAgent,
    context_preview: str,
    real_text: str,
    real_sticker_id: str | None,
    gen_text: str,
    gen_sticker_id: str | None,
) -> JudgeScore | None:
    """Evalúa un par real vs. generado usando Gemini Flash-Lite con rúbrica estructurada."""
    prompt = (
        "Compará la respuesta REAL de una persona en WhatsApp con la respuesta GENERADA por "
        "su bot imitador para el mismo contexto.\n"
        "Evaluá del 1 al 5:\n"
        "- tone_match: fidelidad de estilo, jerga, puntuación y largo.\n"
        "- naturalness: qué tan humana suena (5 = indistinguible, 1 = suena a IA).\n"
        "- sticker_fit: qué tan apropiado fue mandar/no mandar sticker.\n\n"
        f"CONTEXTO:\n{context_preview}\n\n"
        f"RESPUESTA REAL: {real_text or '(solo sticker)'} | sticker={real_sticker_id}\n"
        f"RESPUESTA GENERADA: {gen_text or '(solo sticker)'} | sticker={gen_sticker_id}"
    )
    try:
        client = agent._get_client()
        resp = client.models.generate_content(
            model=agent.settings.gemini_lite_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JudgeScore,
                temperature=0.1,
            ),
        )
        if getattr(resp, "parsed", None) is not None:
            return JudgeScore.model_validate(resp.parsed)
        return JudgeScore.model_validate_json(resp.text or "{}")
    except Exception:
        return None


def evaluate_agent(
    agent: PanchobotAgent,
    val_turns: Sequence[ConversationTurn],
    sticker_file_to_id: dict[str, str] | None = None,
    use_judge: bool = False,
    delay_seconds: float = 0.0,
) -> EvalReport:
    """Ejecuta el agente sobre val_turns en una memoria aislada y construye EvalReport."""
    sticker_map = sticker_file_to_id or {}
    cases: list[EvalCaseResult] = []

    with tempfile.TemporaryDirectory(prefix="panchobot_eval_") as tmp_dir:
        isolated_memory = MemoryStore(Path(tmp_dir) / "eval_memory.db")
        eval_agent = PanchobotAgent(
            settings=agent.settings,
            memory_store=isolated_memory,
            style_rag=agent.style_rag,
            sticker_catalog=agent.sticker_catalog,
            sticker_index=agent.sticker_index,
            persona_profile=agent.persona_profile,
            phrase_pool=agent.phrase_pool,
            client=agent._client,
        )

        for idx, turn in enumerate(val_turns):
            if not turn.context:
                continue

            eval_chat_id = f"eval_{turn.turn_id}"
            # Cargar mensajes previos (salvo el último que entra como mensaje disparador)
            for prev in turn.context[:-1]:
                isolated_memory.add_message(
                    chat_id=eval_chat_id,
                    sender_alias=prev.sender,
                    text=prev.text,
                    is_bot=(prev.sender == "Target"),
                )

            trigger = turn.context[-1]
            trigger_text = trigger.text or "[STICKER]"
            turn_res = eval_agent.reply(
                chat_id=eval_chat_id,
                sender_alias=trigger.sender,
                message=trigger_text,
                is_group=turn.is_group,
                timestamp=turn.timestamp,
                extract_memory=False,
            )

            ctx_preview = "\n".join(
                f"{c.sender}: {c.text or '[STICKER]'}" for c in turn.context[-4:]
            )
            real_stk = sticker_map.get(turn.primary_sticker) if turn.primary_sticker else None
            gen_text = (turn_res.response.text or "").strip()
            gen_stk = turn_res.response.sticker_id
            real_text = turn.target_text.strip()

            judge = None
            if use_judge:
                judge = _judge_case(
                    agent=eval_agent,
                    context_preview=ctx_preview,
                    real_text=real_text,
                    real_sticker_id=real_stk,
                    gen_text=gen_text,
                    gen_sticker_id=gen_stk,
                )

            cases.append(
                EvalCaseResult(
                    turn_id=turn.turn_id,
                    chat_id=turn.chat_id,
                    is_group=turn.is_group,
                    context_preview=ctx_preview,
                    real_text=real_text,
                    real_sticker_id=real_stk,
                    generated_text=gen_text,
                    generated_sticker_id=gen_stk,
                    real_chars=len(real_text),
                    generated_chars=len(gen_text),
                    token_overlap=_token_overlap(real_text, gen_text),
                    judge=judge,
                )
            )
            if delay_seconds > 0 and idx + 1 < len(val_turns):
                time.sleep(delay_seconds)

    total = len(cases)
    if total == 0:
        return EvalReport(
            total_evaluated=0,
            real_avg_chars=0.0,
            generated_avg_chars=0.0,
            length_ratio=0.0,
            real_sticker_rate_pct=0.0,
            generated_sticker_rate_pct=0.0,
            avg_token_overlap=0.0,
            cases=[],
        )

    real_avg = sum(c.real_chars for c in cases) / total
    gen_avg = sum(c.generated_chars for c in cases) / total
    real_stk_rate = 100.0 * sum(1 for c in cases if c.real_sticker_id) / total
    gen_stk_rate = 100.0 * sum(1 for c in cases if c.generated_sticker_id) / total
    avg_overlap = sum(c.token_overlap for c in cases) / total

    judged = [c.judge for c in cases if c.judge is not None]
    avg_tone = round(sum(j.tone_match for j in judged) / len(judged), 2) if judged else None
    avg_nat = round(sum(j.naturalness for j in judged) / len(judged), 2) if judged else None
    avg_stk_fit = round(sum(j.sticker_fit for j in judged) / len(judged), 2) if judged else None

    return EvalReport(
        total_evaluated=total,
        real_avg_chars=round(real_avg, 1),
        generated_avg_chars=round(gen_avg, 1),
        length_ratio=round(gen_avg / max(1.0, real_avg), 2),
        real_sticker_rate_pct=round(real_stk_rate, 1),
        generated_sticker_rate_pct=round(gen_stk_rate, 1),
        avg_token_overlap=round(avg_overlap, 4),
        avg_judge_tone=avg_tone,
        avg_judge_naturalness=avg_nat,
        avg_judge_sticker_fit=avg_stk_fit,
        cases=cases,
    )


def render_markdown_report(report: EvalReport) -> str:
    """Genera un reporte Markdown legible comparando respuestas reales vs. generadas."""
    lines = [
        "# Reporte de Evaluación Offline — Panchobot",
        "",
        "## Métricas agregadas",
        f"- **Turnos evaluados:** {report.total_evaluated}",
        (
            f"- **Longitud promedio:** Real `{report.real_avg_chars}` chars vs. "
            f"Generado `{report.generated_avg_chars}` chars (ratio `{report.length_ratio}x`)"
        ),
        (
            f"- **Tasa de stickers:** Real `{report.real_sticker_rate_pct}%` vs. "
            f"Generado `{report.generated_sticker_rate_pct}%`"
        ),
        f"- **Solapamiento léxico promedio:** `{report.avg_token_overlap}`",
    ]
    if report.avg_judge_tone is not None:
        lines.extend(
            [
                f"- **LLM Judge — Tono:** `{report.avg_judge_tone}/5`",
                f"- **LLM Judge — Naturalidad:** `{report.avg_judge_naturalness}/5`",
                f"- **LLM Judge — Stickers:** `{report.avg_judge_sticker_fit}/5`",
            ]
        )

    lines.extend(["", "## Comparación turno por turno", ""])
    for idx, c in enumerate(report.cases, start=1):
        lines.append(f"### Caso {idx} — `{c.turn_id}` ({'grupo' if c.is_group else '1:1'})")
        lines.append("```text")
        lines.append(c.context_preview)
        lines.append("```")
        lines.append(
            f"- **Real:** {c.real_text or '(solo sticker)'} | sticker: `{c.real_sticker_id}`"
        )
        lines.append(
            f"- **Generado:** {c.generated_text or '(solo sticker)'} "
            f"| sticker: `{c.generated_sticker_id}`"
        )
        if c.judge is not None:
            lines.append(
                f"- **Judge:** tono={c.judge.tone_match}/5, natural={c.judge.naturalness}/5, "
                f"sticker={c.judge.sticker_fit}/5 — {c.judge.notes}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_eval_report(report: EvalReport, md_path: Path, json_path: Path) -> None:
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_sticker_file_map(processed_dir: Path) -> dict[str, str]:
    path = processed_dir / "sticker_file_to_id.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
