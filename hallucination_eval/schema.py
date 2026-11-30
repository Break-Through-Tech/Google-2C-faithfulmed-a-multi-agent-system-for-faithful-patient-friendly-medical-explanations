"""Validation for controlled cases, run results, and human annotations."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Literal["drug", "procedure", "control"]
SupportStatus = Literal["supported", "contradicted", "not_stated"]


class ChallengeCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    source_text: str
    draft: str
    category: Category
    subtype: str
    error_id: str | None = None
    gold_claim: str | None = None
    support_status: SupportStatus
    source_evidence: str
    forbidden_phrases: list[str] = Field(default_factory=list)
    required_phrases: list[str] = Field(default_factory=list)
    annotation_provenance: str

    @model_validator(mode="after")
    def validate_error_contract(self) -> "ChallengeCase":
        is_control = self.category == "control"
        if is_control and self.error_id is not None:
            raise ValueError("control cases cannot have an error_id")
        if is_control and self.support_status != "supported":
            raise ValueError("control cases must have support_status=supported")
        if not is_control and not self.error_id:
            raise ValueError("error cases require an error_id")
        if not is_control and not self.forbidden_phrases:
            raise ValueError("error cases require at least one forbidden phrase")
        if not self.required_phrases:
            raise ValueError("all cases require at least one required phrase")
        return self


class ChallengeResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    case_id: str
    status: Literal["success", "failed"]
    verifier_report: dict[str, Any] | None = None
    refined_text: str | None = None
    final_text: str | None = None
    error: str | None = None


class ManualAssessment(BaseModel):
    """Optional human overrides when an automatic phrase check is ambiguous."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    verifier_detected: bool | None = None
    refiner_corrected: bool | None = None
    readability_preserved: bool | None = None
    reviewer: str
    notes: str = ""
