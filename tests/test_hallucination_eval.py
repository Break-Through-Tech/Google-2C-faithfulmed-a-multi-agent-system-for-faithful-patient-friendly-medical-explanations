import unittest

from hallucination_eval.cli import DEFAULT_CASES, validate_cases
from hallucination_eval.metrics import (
    score_challenge_results,
    score_natural_annotations,
    text_is_corrected,
    wilson_interval,
)
from hallucination_eval.schema import ChallengeResult
from hallucination_eval.templates import natural_annotation_template


class ChallengeDatasetTests(unittest.TestCase):
    def test_v1_is_balanced_and_valid(self):
        cases = validate_cases(DEFAULT_CASES)
        self.assertEqual(len(cases), 40)
        self.assertEqual(sum(case.category == "drug" for case in cases), 15)
        self.assertEqual(sum(case.category == "procedure" for case in cases), 15)
        self.assertEqual(sum(case.category == "control" for case in cases), 10)

    def test_phrase_contract_recognizes_correction(self):
        case = validate_cases(DEFAULT_CASES)[0]
        self.assertFalse(text_is_corrected(case.draft, case))
        self.assertTrue(
            text_is_corrected(
                "The patient was prescribed amoxicillin and should follow the source directions.",
                case,
            )
        )


class ChallengeMetricTests(unittest.TestCase):
    def test_scores_detection_correction_and_regression(self):
        cases = validate_cases(DEFAULT_CASES)
        drug = cases[0]
        procedure = next(case for case in cases if case.category == "procedure")
        control = next(case for case in cases if case.category == "control")
        results = [
            ChallengeResult(
                case_id=drug.case_id,
                status="success",
                verifier_report={"unsupported_claims": ["wrong drug"]},
                refined_text=f"Use {drug.required_phrases[0]}.",
                final_text=drug.draft,
            ),
            ChallengeResult(
                case_id=procedure.case_id,
                status="success",
                verifier_report={"unsupported_claims": []},
                refined_text=procedure.draft,
                final_text=procedure.draft,
            ),
            ChallengeResult(
                case_id=control.case_id,
                status="success",
                verifier_report={"unsupported_claims": ["false alarm"]},
                refined_text=control.draft,
                final_text=control.draft,
            ),
        ]
        report = score_challenge_results([drug, procedure, control], results)
        self.assertEqual(report["verifier"]["true_positives"], 1)
        self.assertEqual(report["verifier"]["false_negatives"], 1)
        self.assertEqual(report["verifier"]["false_positives"], 1)
        self.assertEqual(report["refiner"]["corrected_errors"], 1)
        self.assertEqual(report["readability"]["regressions_after_refiner_correction"], 1)

    def test_wilson_interval_is_bounded(self):
        low, high = wilson_interval(5, 10)
        self.assertGreaterEqual(low, 0)
        self.assertLessEqual(high, 1)


class NaturalMetricTests(unittest.TestCase):
    def test_attributes_first_stage_and_final_escape(self):
        rows = [
            {
                "case_id": "1",
                "stage": "extractor",
                "clinical_claim_count": "2",
                "gold_hallucination": "false",
                "reviewer": "reviewer-a",
            },
            {
                "case_id": "1",
                "stage": "simplifier",
                "clinical_claim_count": "2",
                "gold_hallucination": "true",
                "category": "drug",
                "subtype": "wrong_dose",
                "error_id": "1_error_1",
                "support_status": "contradicted",
                "reviewer": "reviewer-a",
            },
            {
                "case_id": "1",
                "stage": "readability",
                "clinical_claim_count": "2",
                "gold_hallucination": "true",
                "category": "drug",
                "subtype": "wrong_dose",
                "error_id": "1_error_1",
                "support_status": "contradicted",
                "reviewer": "reviewer-a",
            },
            {
                "case_id": "2",
                "stage": "readability",
                "clinical_claim_count": "1",
                "gold_hallucination": "false",
                "reviewer": "reviewer-a",
            },
        ]
        report = score_natural_annotations(rows)
        self.assertEqual(report["unique_hallucinations"], 1)
        self.assertEqual(report["first_introduced_by_stage"], {"simplifier": 1})
        self.assertEqual(report["errors_present_in_final_stage"], 1)
        self.assertEqual(report["reviewed_clinical_claims"], 7)

    def test_pipeline_template_contains_stage_rows(self):
        result = [{
            "case_id": "x",
            "reference_answer": "Source fact.",
            "atoms": {"atoms": [{"claim": "Extracted fact."}]},
            "simplified_atoms": [{"plain_text": "Simple fact."}],
            "draft": "Refined fact.",
            "final_answer": "Final fact.",
        }]
        rows = natural_annotation_template(result)
        self.assertEqual([row["stage"] for row in rows], [
            "extractor", "simplifier", "refiner", "readability"
        ])


if __name__ == "__main__":
    unittest.main()
