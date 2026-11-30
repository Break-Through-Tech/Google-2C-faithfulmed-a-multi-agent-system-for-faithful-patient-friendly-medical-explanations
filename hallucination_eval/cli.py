"""Command-line interface for the FaithfulMed hallucination study."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from pydantic import ValidationError

from .io import read_csv, read_json, read_jsonl, write_csv, write_json
from .metrics import score_challenge_results, score_natural_annotations
from .schema import ChallengeCase, ChallengeResult, ManualAssessment
from .templates import (
    ASSESSMENT_FIELDS,
    NATURAL_FIELDS,
    assessment_template,
    natural_annotation_template,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "evaluation" / "hallucinations" / "challenge_v1.jsonl"
DEFAULT_RESULTS = ROOT / "evaluation" / "hallucinations" / "results" / "challenge_results.jsonl"


def _models(path: str | Path, model_type):
    return [model_type.model_validate(row) for row in read_jsonl(path)]


def validate_cases(path: str | Path) -> list[ChallengeCase]:
    cases = _models(path, ChallengeCase)
    ids = [case.case_id for case in cases]
    error_ids = [case.error_id for case in cases if case.error_id]
    if len(ids) != len(set(ids)):
        raise ValueError("challenge case_id values must be unique")
    if len(error_ids) != len(set(error_ids)):
        raise ValueError("challenge error_id values must be unique")
    return cases


def load_assessments(path: str | Path) -> list[ManualAssessment]:
    assessments = []
    fields = ("verifier_detected", "refiner_corrected", "readability_preserved")
    for row in read_csv(path):
        if not any(str(row.get(field, "")).strip() for field in fields):
            continue
        normalized = dict(row)
        for field in fields:
            if not str(normalized.get(field, "")).strip():
                normalized[field] = None
        assessments.append(ManualAssessment.model_validate(normalized))
    return assessments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="validate the controlled challenge dataset")
    validate.add_argument("--cases", default=str(DEFAULT_CASES))

    run = sub.add_parser("run-challenges", help="run the live controlled challenge")
    run.add_argument("--cases", default=str(DEFAULT_CASES))
    run.add_argument("--output", default=str(DEFAULT_RESULTS))
    run.add_argument("--model")
    run.add_argument("--limit", type=int)
    run.add_argument("--delay-seconds", type=float, default=0.0)
    run.add_argument("--timeout-seconds", type=float, default=90.0)

    score = sub.add_parser("score-challenges", help="score controlled challenge results")
    score.add_argument("--cases", default=str(DEFAULT_CASES))
    score.add_argument("--results", default=str(DEFAULT_RESULTS))
    score.add_argument("--assessments", help="optional reviewer override CSV")
    score.add_argument("--output", default=str(ROOT / "evaluation" / "hallucinations" / "results" / "challenge_report.json"))

    natural_template = sub.add_parser(
        "make-natural-template", help="turn sequential pipeline JSON into a human review CSV"
    )
    natural_template.add_argument("--pipeline-results", required=True)
    natural_template.add_argument("--output", default=str(ROOT / "evaluation" / "hallucinations" / "natural_annotations.csv"))

    natural_score = sub.add_parser("score-natural", help="score a completed natural review CSV")
    natural_score.add_argument("--annotations", required=True)
    natural_score.add_argument("--output", default=str(ROOT / "evaluation" / "hallucinations" / "results" / "natural_report.json"))

    overrides = sub.add_parser("make-assessment-template", help="make optional manual override CSV")
    overrides.add_argument("--cases", default=str(DEFAULT_CASES))
    overrides.add_argument("--output", default=str(ROOT / "evaluation" / "hallucinations" / "challenge_assessments.csv"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            cases = validate_cases(args.cases)
            counts = {category: sum(c.category == category for c in cases) for category in ("drug", "procedure", "control")}
            print(f"Valid challenge dataset: {len(cases)} cases {counts}")
        elif args.command == "run-challenges":
            from .runner import run_challenges

            cases = validate_cases(args.cases)
            if args.limit is not None:
                cases = cases[: args.limit]
            asyncio.run(run_challenges(
                cases,
                args.output,
                model=args.model,
                delay_seconds=args.delay_seconds,
                timeout_seconds=args.timeout_seconds,
            ))
            print(f"Saved {len(cases)} results to {args.output}")
        elif args.command == "score-challenges":
            cases = validate_cases(args.cases)
            results = _models(args.results, ChallengeResult)
            assessments = None
            if args.assessments:
                assessments = load_assessments(args.assessments)
            report = score_challenge_results(cases, results, assessments)
            write_json(args.output, report)
            print(f"Saved controlled challenge report to {args.output}")
        elif args.command == "make-natural-template":
            value = read_json(args.pipeline_results)
            if not isinstance(value, list):
                raise ValueError("pipeline results must be a JSON list")
            rows = natural_annotation_template(value)
            write_csv(args.output, rows, NATURAL_FIELDS)
            print(f"Saved {len(rows)} stage-review rows to {args.output}")
        elif args.command == "score-natural":
            report = score_natural_annotations(read_csv(args.annotations))
            write_json(args.output, report)
            print(f"Saved natural-frequency report to {args.output}")
        elif args.command == "make-assessment-template":
            cases = validate_cases(args.cases)
            rows = assessment_template([case.case_id for case in cases])
            write_csv(args.output, rows, ASSESSMENT_FIELDS)
            print(f"Saved {len(rows)} assessment rows to {args.output}")
    except (ValueError, ValidationError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
