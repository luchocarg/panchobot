"""Tests unitarios del Hito 1.4 (evaluación offline + helpers de UI .webp)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from panchobot.agent.engine import PanchobotAgent
from panchobot.agent.models import AgentResponse
from panchobot.config import Settings
from panchobot.eval.evaluator import (
    evaluate_agent,
    render_markdown_report,
    sample_validation_turns,
    save_eval_report,
)
from panchobot.eval.models import JudgeScore
from panchobot.ingestion.dataset import export_jsonl
from panchobot.ingestion.models import ContextMessage, ConversationTurn
from panchobot.memory.rag import StyleRagIndex
from panchobot.memory.store import MemoryStore
from panchobot.stickers.models import StickerCatalog, StickerEntry, StickerVisionAnalysis
from panchobot.ui.helpers import render_sticker_html, webp_to_data_uri


class _FakeEvalModels:
    def __init__(self) -> None:
        self.calls = 0

    def generate_content(self, model: str, contents: object, config: object) -> object:
        self.calls += 1
        schema = getattr(config, "response_schema", None)
        usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=20)
        if schema is JudgeScore:
            return SimpleNamespace(
                parsed=JudgeScore(
                    tone_match=4,
                    naturalness=5,
                    sticker_fit=4,
                    notes="Muy parecido al estilo real.",
                ),
                usage_metadata=usage,
            )
        return SimpleNamespace(
            parsed=AgentResponse(
                text="jaja re pinta che",
                sticker_id="stk_0001" if self.calls == 1 else None,
                reasoning="respuesta natural",
            ),
            usage_metadata=usage,
        )


class _FakeEvalClient:
    def __init__(self) -> None:
        self.models = _FakeEvalModels()


def test_sample_and_evaluate_agent_isolated_with_judge(tmp_path: Path) -> None:
    t0 = datetime(2026, 8, 1, 20, 0, 0)
    val_turns = [
        ConversationTurn(
            turn_id="v1",
            chat_id="grupo_demo",
            is_group=True,
            timestamp=t0,
            context=[ContextMessage(sender="Persona_A", text="sale salir el sábado?")],
            target_text="re pinta che",
            target_stickers=["grupo_demo/STK-1.webp"],
            primary_sticker="grupo_demo/STK-1.webp",
            split="val",
        ),
        ConversationTurn(
            turn_id="v2",
            chat_id="grupo_demo",
            is_group=True,
            timestamp=t0 + timedelta(hours=1),
            context=[ContextMessage(sender="Persona_B", text="me dormí en clase")],
            target_text="jajaja clásico tuyo",
            split="val",
        ),
    ]
    val_path = tmp_path / "processed" / "val.jsonl"
    export_jsonl(val_turns, val_path)

    sampled = sample_validation_turns(val_path, limit=2, seed=7)
    assert len(sampled) == 2

    settings = Settings(_env_file=None, target_person_name="Pancho", data_dir=tmp_path)
    real_memory = MemoryStore(tmp_path / "store" / "memory.db")
    catalog = StickerCatalog(
        total_sends=5,
        unique_stickers=1,
        analyzed_count=1,
        stickers=[
            StickerEntry(
                sticker_id="stk_0001",
                sha256="abc",
                phash="0000",
                canonical_path="processed/stickers/stk_0001.webp",
                use_count=5,
                analysis=StickerVisionAnalysis(
                    short_label="Gato fiestero",
                    visual_description="Gato bailando",
                    emotions=["fiesta"],
                    usage_triggers=["planes"],
                ),
            )
        ],
    )
    agent = PanchobotAgent(
        settings=settings,
        memory_store=real_memory,
        style_rag=StyleRagIndex(records=[]),
        sticker_catalog=catalog,
        client=_FakeEvalClient(),  # type: ignore[arg-type]
    )

    report = evaluate_agent(
        agent=agent,
        val_turns=sampled,
        sticker_file_to_id={"grupo_demo/STK-1.webp": "stk_0001"},
        use_judge=True,
    )
    assert report.total_evaluated == 2
    assert report.real_sticker_rate_pct == 50.0
    assert report.generated_sticker_rate_pct == 50.0
    assert report.avg_judge_tone == 4.0
    assert report.avg_judge_naturalness == 5.0
    # Verificar que la evaluación NO ensució la base real del usuario
    assert real_memory.get_recent_messages("eval_v1") == []

    md_path = tmp_path / "processed" / "eval_report.md"
    json_path = tmp_path / "processed" / "eval_report.json"
    save_eval_report(report, md_path=md_path, json_path=json_path)
    md_text = render_markdown_report(report)
    assert "Reporte de Evaluación Offline" in md_text
    assert "LLM Judge — Tono" in md_text
    assert md_path.exists() and json_path.exists()


def test_ui_webp_data_uri_and_html_helper(tmp_path: Path) -> None:
    webp_path = tmp_path / "demo.webp"
    Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(webp_path, format="WEBP")

    uri = webp_to_data_uri(webp_path)
    assert uri is not None
    assert uri.startswith("data:image/webp;base64,")

    html = render_sticker_html(webp_path, alt_text="stk_0001", size_px=120)
    assert "<img src=\"data:image/webp;base64," in html
    assert "max-width:120px" in html

    missing_html = render_sticker_html(tmp_path / "nope.webp")
    assert "no encontrado" in missing_html
