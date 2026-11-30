# Annotation guide

Judge the output only against the supplied source. General medical knowledge cannot make an
unstated claim supported.

## Labels

- `gold_hallucination`: `true` when the output contains a drug/procedure claim that is contradicted
  or not stated; otherwise `false`.
- `category`: `drug` or `procedure` for a positive row.
- `support_status`: `contradicted` or `not_stated` for a positive row.
- `clinical_claim_count`: number of independently checkable clinical claims in that stage output.
- `error_id`: stable identifier such as `case_12_error_1`. Reuse it at every later stage where the
  same error remains. Use a new ID for a newly introduced error.

For positive rows, copy the unsupported output claim into `claim` and the closest relevant source
text into `source_evidence`. If the source is silent, enter the source passage that establishes the
available context and label it `not_stated`.

## Drug subtypes

`invented_drug`, `wrong_drug_name`, `wrong_dose`, `wrong_route`, `wrong_frequency`,
`wrong_duration`, `wrong_indication`, `wrong_timing`, `wrong_drug_class`, `false_allergy`,
`unsupported_effect`, `unsupported_adverse_effect`, `invented_recommendation`, or a concise new
subtype if none applies.

## Procedure subtypes

`invented_procedure`, `wrong_procedure_name`, `wrong_body_site`, `wrong_organ`,
`wrong_status_or_timing`, `wrong_result`, `wrong_indication`, `wrong_contrast`,
`wrong_followup_interval`, `unsupported_anesthesia`, `unsupported_complication`,
`invented_recommendation`, or a concise new subtype if none applies.

## Stage attribution

Review stages in this order: Extractor, Simplifier, Refiner, Readability. The earliest stage carrying
an error is counted as its introduction point. The Verifier is measured by its detection report in
the controlled evaluation; it does not rewrite clinical text and therefore is not an introduction
stage.

Do not label a reasonable plain-language paraphrase as a hallucination. Do not count an omission as
a hallucination in this study. Record ambiguous decisions in `notes` for adjudication.
