"""CLI para correr la evaluación offline sobre val.jsonl (Hito 1.4)."""

from __future__ import annotations

import argparse
import json

from panchobot.agent.engine import PanchobotAgent
from panchobot.config import get_settings
from panchobot.eval.evaluator import (
    evaluate_agent,
    load_sticker_file_map,
    sample_validation_turns,
    save_eval_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación offline sobre val.jsonl.")
    parser.add_argument("--limit", type=int, default=10, help="Cantidad de turnos a evaluar.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-judge", action="store_true", help="Activa LLM-as-a-judge.")
    parser.add_argument("--delay-seconds", type=float, default=0.5)
    args = parser.parse_args()

    settings = get_settings()
    val_jsonl = settings.processed_dir / "val.jsonl"
    if not val_jsonl.exists():
        raise FileNotFoundError(f"No existe {val_jsonl}. Ejecutá primero el Hito 1.1.")

    agent = PanchobotAgent.from_settings(settings)
    turns = sample_validation_turns(val_jsonl, limit=args.limit, seed=args.seed)
    sticker_map = load_sticker_file_map(settings.processed_dir)
    report = evaluate_agent(
        agent=agent,
        val_turns=turns,
        sticker_file_to_id=sticker_map,
        use_judge=args.with_judge,
        delay_seconds=args.delay_seconds,
    )

    md_path = settings.processed_dir / "eval_report.md"
    json_path = settings.processed_dir / "eval_report.json"
    save_eval_report(report, md_path=md_path, json_path=json_path)

    summary = report.model_dump(exclude={"cases"})
    summary["markdown_report"] = str(md_path)
    summary["json_report"] = str(json_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
