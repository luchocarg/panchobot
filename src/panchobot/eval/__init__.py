"""Evaluación offline comparando respuestas reales vs. generadas."""

from panchobot.eval.evaluator import (
    evaluate_agent,
    render_markdown_report,
    sample_validation_turns,
    save_eval_report,
)
from panchobot.eval.models import EvalCaseResult, EvalReport, JudgeScore

__all__ = [
    "EvalCaseResult",
    "EvalReport",
    "JudgeScore",
    "evaluate_agent",
    "render_markdown_report",
    "sample_validation_turns",
    "save_eval_report",
]
