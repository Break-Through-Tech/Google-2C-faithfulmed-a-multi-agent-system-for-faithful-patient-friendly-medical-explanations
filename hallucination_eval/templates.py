"""Create reviewer-friendly natural-run and manual-override templates."""

from __future__ import annotations

import json
from typing import Any

NATURAL_FIELDS = [
    "case_id",
    "stage",
    "source_text",
    "stage_text",
    "clinical_claim_count",
    "gold_hallucination",
    "category",
    "subtype",
    "claim",
    "support_status",
    "source_evidence",
    "error_id",
    "reviewer",
    "notes",
]

ASSESSMENT_FIELDS = [
    "case_id",
    "verifier_detected",
    "refiner_corrected",
    "readability_preserved",
    "reviewer",
    "notes",
]


def _text(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        candidate = text
        if candidate.startswith("```") and candidate.endswith("```"):
            lines = candidate.splitlines()
            candidate = "\n".join(lines[1:-1]).strip()
        if candidate.startswith(("{", "[")):
            try:
                return _text(json.loads(candidate))
            except json.JSONDecodeError:
                pass
        return text
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                candidate = item.get("claim") or item.get("plain_text") or item.get("text")
                if candidate:
                    parts.append(str(candidate).strip())
            elif item:
                parts.append(str(item).strip())
        return " ".join(parts)
    if isinstance(value, dict):
        if isinstance(value.get("atoms"), list):
            return _text(value["atoms"])
        for key in ("final_text", "refined_text", "draft", "text"):
            if value.get(key):
                return str(value[key]).strip()
        return json.dumps(value, ensure_ascii=False)
    return ""


def natural_annotation_template(pipeline_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in pipeline_results:
        case_id = str(result.get("case_id", "")).strip()
        source = _text(result.get("source_text") or result.get("reference_answer"))
        simplified = _text(result.get("simplified_atoms"))
        stages = [
            ("extractor", _text(result.get("atoms"))),
            ("simplifier", simplified),
            ("refiner", _text(result.get("draft"))),
            ("readability", _text(result.get("final_answer") or result.get("final"))),
        ]
        for stage, stage_text in stages:
            if not stage_text:
                continue
            rows.append({
                "case_id": case_id,
                "stage": stage,
                "source_text": source,
                "stage_text": stage_text,
                "clinical_claim_count": "",
                "gold_hallucination": "",
                "category": "",
                "subtype": "",
                "claim": "",
                "support_status": "",
                "source_evidence": "",
                "error_id": "",
                "reviewer": "",
                "notes": "",
            })
    return rows


def assessment_template(case_ids: list[str]) -> list[dict[str, str]]:
    return [
        {
            "case_id": case_id,
            "verifier_detected": "",
            "refiner_corrected": "",
            "readability_preserved": "",
            "reviewer": "",
            "notes": "",
        }
        for case_id in case_ids
    ]
