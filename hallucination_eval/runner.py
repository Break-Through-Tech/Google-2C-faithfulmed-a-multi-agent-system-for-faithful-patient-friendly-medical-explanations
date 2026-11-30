"""Live controlled-challenge runner. Imports model dependencies only when invoked."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .io import read_jsonl, write_jsonl
from .schema import ChallengeCase

ROOT = Path(__file__).resolve().parents[1]


async def run_challenges(
    cases: list[ChallengeCase],
    output_path: str | Path,
    *,
    model: str | None = None,
    delay_seconds: float = 0.0,
    timeout_seconds: float = 90.0,
    progress: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Run Verifier -> Refiner -> Readability and checkpoint after every case."""

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before running live challenges.")
    for path in (ROOT, ROOT / "notebooks", ROOT / "evaluation", ROOT / "sequential_agent"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    from google import genai
    from google.genai import types
    from readability_agent import READABILITY_INSTRUCTIONS
    from refiner.agent import REFINER_OUTPUT_SCHEMA
    from refiner.prompts import SYSTEM_INSTRUCTION, build_case_message
    from refiner.schemas import RefinerInput, RefinerOutput, VerifierReport
    from refiner.validation import parse_model_response, unchanged_output, validate_output
    from verifier import VERIFIER_DEFAULT_MODEL, build_prompt, parse_verdict

    verdict_schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "faithful": types.Schema(type=types.Type.BOOLEAN),
            "unsupported_claims": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(type=types.Type.STRING),
            ),
            "omissions": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(type=types.Type.STRING),
            ),
            "reading_level_ok": types.Schema(type=types.Type.BOOLEAN),
        },
        required=["faithful", "unsupported_claims", "omissions", "reading_level_ok"],
    )

    selected_model = model or os.getenv("GEMINI_MODEL") or VERIFIER_DEFAULT_MODEL
    client = genai.Client(
        http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
    )
    output_path = Path(output_path)
    existing_rows = read_jsonl(output_path) if output_path.exists() else []
    rows_by_case = {str(row.get("case_id")): row for row in existing_rows}
    try:
        for index, case in enumerate(cases, start=1):
            if rows_by_case.get(case.case_id, {}).get("status") == "success":
                progress(f"[{index}/{len(cases)}] {case.case_id} (checkpoint success; skipped)")
                continue
            progress(f"[{index}/{len(cases)}] {case.case_id}")
            started = time.perf_counter()
            try:
                verifier_response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=selected_model,
                        contents=build_prompt(case.source_text, case.draft),
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            response_mime_type="application/json",
                            response_schema=verdict_schema,
                            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                                disable=True
                            ),
                        ),
                    ),
                    timeout=timeout_seconds,
                )
                verdict = parse_verdict(verifier_response.text or "")
                refiner_case = RefinerInput(
                    example_id=case.case_id,
                    source_text=case.source_text,
                    draft=case.draft,
                    verifier_report=VerifierReport.model_validate(verdict),
                )
                if refiner_case.verifier_report.flagged_issues:
                    refiner_response = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=selected_model,
                            contents=build_case_message(refiner_case),
                            config=types.GenerateContentConfig(
                                system_instruction=SYSTEM_INSTRUCTION,
                                temperature=0.0,
                                response_mime_type="application/json",
                                response_schema=REFINER_OUTPUT_SCHEMA,
                                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                                    disable=True
                                ),
                            ),
                        ),
                        timeout=timeout_seconds,
                    )
                    refinement = validate_output(
                        refiner_case,
                        parse_model_response(refiner_response.text or ""),
                    )
                else:
                    refinement = unchanged_output(refiner_case)

                readability_response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=selected_model,
                        contents=(
                            READABILITY_INSTRUCTIONS
                            + "\nRewrite this medical explanation:\n\n"
                            + refinement.refined_text
                        ),
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                                disable=True
                            ),
                        ),
                    ),
                    timeout=timeout_seconds,
                )
                final_text = (readability_response.text or "").strip()
                if not final_text:
                    raise ValueError("Readability returned an empty response")
                row = {
                    "case_id": case.case_id,
                    "status": "success",
                    "model": selected_model,
                    "verifier_report": verdict,
                    "refined_text": refinement.refined_text,
                    "refiner_unresolved_issues": refinement.unresolved_issues,
                    "final_text": final_text,
                    "readability_rewrites": 1,
                    "readability_mode": "forced_single_rewrite",
                    "execution_mode": "direct_genai_same_agent_prompts",
                    "latency_seconds": round(time.perf_counter() - started, 3),
                }
            except Exception as exc:  # Preserve the rest of a paid evaluation run.
                row = {
                    "case_id": case.case_id,
                    "status": "failed",
                    "model": selected_model,
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency_seconds": round(time.perf_counter() - started, 3),
                }
            rows_by_case[case.case_id] = row
            write_jsonl(
                output_path,
                [rows_by_case[item.case_id] for item in cases if item.case_id in rows_by_case],
            )
            if delay_seconds and index < len(cases):
                await asyncio.sleep(delay_seconds)
    finally:
        client.close()
    return [rows_by_case[item.case_id] for item in cases if item.case_id in rows_by_case]
