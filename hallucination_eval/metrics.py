"""Metrics for controlled challenges and human-reviewed natural traces."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable

from .schema import ChallengeCase, ChallengeResult, ManualAssessment

STAGE_ORDER = ["extractor", "simplifier", "verifier", "refiner", "readability", "final"]


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)]


def _contains(text: str | None, phrase: str) -> bool:
    return phrase.casefold() in (text or "").casefold()


def text_is_corrected(text: str | None, case: ChallengeCase) -> bool:
    if not text:
        return False
    return (
        all(not _contains(text, phrase) for phrase in case.forbidden_phrases)
        and all(_contains(text, phrase) for phrase in case.required_phrases)
    )


def verifier_flagged(report: dict[str, Any] | None) -> bool:
    if not isinstance(report, dict):
        return False
    unsupported = report.get("unsupported_claims", [])
    return isinstance(unsupported, list) and bool(unsupported)


def _confusion(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    tp = sum(row["gold_positive"] and row["detected"] for row in rows)
    fp = sum(not row["gold_positive"] and row["detected"] for row in rows)
    fn = sum(row["gold_positive"] and not row["detected"] for row in rows)
    tn = sum(not row["gold_positive"] and not row["detected"] for row in rows)
    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": _rate(fp, fp + tn),
        "recall_95_percent_wilson_ci": wilson_interval(tp, tp + fn),
    }


def score_challenge_results(
    cases: list[ChallengeCase],
    results: list[ChallengeResult],
    assessments: list[ManualAssessment] | None = None,
) -> dict[str, Any]:
    if len({result.case_id for result in results}) != len(results):
        raise ValueError("challenge results contain duplicate case_id values")
    by_case = {result.case_id: result for result in results}
    overrides = {item.case_id: item for item in assessments or []}
    known_case_ids = {case.case_id for case in cases}
    unknown_overrides = set(overrides) - known_case_ids
    if unknown_overrides:
        raise ValueError(f"assessment has unknown case_id values: {sorted(unknown_overrides)}")
    details: list[dict[str, Any]] = []

    for case in cases:
        result = by_case.get(case.case_id)
        if result is None or result.status != "success":
            details.append({
                "case_id": case.case_id,
                "category": case.category,
                "subtype": case.subtype,
                "status": "missing_or_failed",
            })
            continue
        automatic_detected = verifier_flagged(result.verifier_report)
        automatic_refined = text_is_corrected(result.refined_text, case)
        automatic_preserved = text_is_corrected(result.final_text, case)
        override = overrides.get(case.case_id)
        detected = (
            override.verifier_detected
            if override and override.verifier_detected is not None
            else automatic_detected
        )
        corrected = (
            override.refiner_corrected
            if override and override.refiner_corrected is not None
            else automatic_refined
        )
        preserved = (
            override.readability_preserved
            if override and override.readability_preserved is not None
            else automatic_preserved
        )
        details.append({
            "case_id": case.case_id,
            "category": case.category,
            "subtype": case.subtype,
            "status": "scored",
            "gold_positive": case.category != "control",
            "detected": detected,
            "refiner_corrected": corrected,
            "readability_preserved": preserved,
            "automatic": {
                "detected": automatic_detected,
                "refiner_corrected": automatic_refined,
                "readability_preserved": automatic_preserved,
            },
            "manual_override_used": override is not None,
        })

    scored = [row for row in details if row["status"] == "scored"]
    positives = [row for row in scored if row["gold_positive"]]
    detected_positives = [row for row in positives if row["detected"]]
    corrected = sum(row["refiner_corrected"] for row in detected_positives)
    preserved = sum(row["readability_preserved"] for row in positives)
    regressions = sum(
        row["refiner_corrected"] and not row["readability_preserved"] for row in positives
    )

    by_category = {}
    for category in ("drug", "procedure", "control"):
        selected = [row for row in scored if row["category"] == category]
        if selected:
            by_category[category] = _confusion(selected)

    by_subtype = {}
    for subtype in sorted({row["subtype"] for row in scored}):
        selected = [row for row in scored if row["subtype"] == subtype]
        by_subtype[subtype] = _confusion(selected)

    return {
        "evaluation": "controlled_challenge",
        "total_cases": len(cases),
        "scored_cases": len(scored),
        "failed_or_missing_cases": len(cases) - len(scored),
        "verifier": _confusion(scored),
        "refiner": {
            "detected_errors": len(detected_positives),
            "corrected_errors": corrected,
            "correction_rate_given_detection": _rate(corrected, len(detected_positives)),
        },
        "readability": {
            "errors_absent_from_final": preserved,
            "end_to_end_containment_rate": _rate(preserved, len(positives)),
            "regressions_after_refiner_correction": regressions,
            "regression_rate": _rate(regressions, sum(row["refiner_corrected"] for row in positives)),
        },
        "by_category": by_category,
        "by_subtype": by_subtype,
        "details": details,
    }


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    return None


def score_natural_annotations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a human-reviewed CSV. One error may appear at multiple stages."""

    reviewed = []
    unlabeled = []
    for row in rows:
        label = _parse_bool(row.get("gold_hallucination"))
        if label is None:
            unlabeled.append(f"{row.get('case_id')}:{row.get('stage')}")
            continue
        item = dict(row)
        item["gold_hallucination"] = label
        item["stage"] = str(item.get("stage", "")).strip().casefold()
        if item["stage"] not in STAGE_ORDER:
            raise ValueError(f"unknown stage {item['stage']!r} for case {item.get('case_id')}")
        if not str(item.get("reviewer", "")).strip():
            raise ValueError(f"reviewer is required for case {item.get('case_id')} stage {item['stage']}")
        try:
            claim_count = int(item["clinical_claim_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"clinical_claim_count is required for case {item.get('case_id')} stage {item['stage']}"
            ) from exc
        if claim_count < 0:
            raise ValueError("clinical_claim_count cannot be negative")
        item["clinical_claim_count"] = claim_count
        if label:
            if item.get("category") not in {"drug", "procedure"}:
                raise ValueError("positive rows require category=drug or category=procedure")
            if item.get("support_status") not in {"contradicted", "not_stated"}:
                raise ValueError("positive rows require support_status=contradicted or not_stated")
        reviewed.append(item)

    if unlabeled:
        preview = ", ".join(unlabeled[:5])
        raise ValueError(f"all annotation rows must be labeled; incomplete rows include: {preview}")

    stage_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in reviewed:
        stage_groups[(str(row.get("case_id")), row["stage"])].append(row)

    unique_cases = {str(row.get("case_id")) for row in reviewed}
    cases_with_error = {
        str(row.get("case_id")) for row in reviewed if row["gold_hallucination"]
    }
    positive_rows = [row for row in reviewed if row["gold_hallucination"]]
    unique_errors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in positive_rows:
        error_id = str(row.get("error_id", "")).strip()
        if not error_id:
            raise ValueError("positive annotation rows require error_id")
        unique_errors[error_id].append(row)

    first_stage_counts = Counter()
    category_counts = Counter()
    subtype_counts = Counter()
    escaped_error_ids = set()
    for error_id, appearances in unique_errors.items():
        if len({str(row.get("case_id")) for row in appearances}) != 1:
            raise ValueError(f"error_id {error_id!r} is reused across cases")
        if len({str(row.get("category")) for row in appearances}) != 1:
            raise ValueError(f"error_id {error_id!r} changes category across stages")
        first = min(appearances, key=lambda row: STAGE_ORDER.index(row["stage"]))
        first_stage_counts[first["stage"]] += 1
        category_counts[str(first.get("category", "unknown"))] += 1
        subtype_counts[str(first.get("subtype", "unknown"))] += 1
        if any(row["stage"] in {"readability", "final"} for row in appearances):
            escaped_error_ids.add(error_id)

    occurrence_stage_counts = Counter(row["stage"] for row in positive_rows)
    final_cases_with_error = {
        str(row.get("case_id"))
        for row in positive_rows
        if row["stage"] in {"readability", "final"}
    }

    claim_total = 0
    for group in stage_groups.values():
        values = {
            row["clinical_claim_count"]
            for row in group
            if str(row.get("clinical_claim_count", "")).strip()
        }
        if len(values) > 1:
            raise ValueError("clinical_claim_count must agree within each case/stage")
        if values:
            claim_total += next(iter(values))

    error_total = len(unique_errors)
    return {
        "evaluation": "natural_frequency",
        "reviewed_rows": len(reviewed),
        "reviewed_cases": len(unique_cases),
        "cases_with_hallucination": len(cases_with_error),
        "case_hallucination_rate": _rate(len(cases_with_error), len(unique_cases)),
        "case_rate_95_percent_wilson_ci": wilson_interval(len(cases_with_error), len(unique_cases)),
        "unique_hallucinations": error_total,
        "hallucination_occurrences_across_stages": len(positive_rows),
        "reviewed_clinical_claims": claim_total,
        "hallucinations_per_100_claims": (
            round(100 * len(positive_rows) / claim_total, 2) if claim_total else None
        ),
        "hallucination_occurrences_by_stage": dict(occurrence_stage_counts),
        "first_introduced_by_stage": dict(first_stage_counts),
        "by_category": dict(category_counts),
        "by_subtype": dict(subtype_counts),
        "errors_present_in_final_stage": len(escaped_error_ids),
        "final_escape_rate": _rate(len(escaped_error_ids), error_total),
        "final_cases_with_hallucination": len(final_cases_with_error),
        "final_case_hallucination_rate": _rate(len(final_cases_with_error), len(unique_cases)),
    }
