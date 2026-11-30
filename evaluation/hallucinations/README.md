# Drug and procedure hallucination evaluation

This evaluation answers three separate questions:

1. How often does the normal pipeline produce unsupported drug or procedure claims?
2. Can the Verifier detect a known error without flagging faithful controls?
3. Once detected, do the Refiner and Readability agents remove and preserve the correction?

Keeping the questions separate is important. The controlled challenge measures sensitivity, not
real-world prevalence. Natural pipeline runs measure prevalence, but require independent human
review. The Verifier's own `faithful` value is never used as ground truth.

Run the commands below after activating the project environment (`source .venv/bin/activate`).

## Definitions

A hallucination is a drug- or procedure-related clinical claim that is either:

- `contradicted`: the source states a different name, dose, route, site, result, timing, etc.; or
- `not_stated`: the source provides no support for the claim.

Omissions are out of scope for this study and should be tracked separately. Categories and common
subtypes are documented in [annotation_guide.md](annotation_guide.md).

## Controlled challenge

`challenge_v1.jsonl` contains 40 synthetic cases: 15 drug errors, 15 procedure errors, and 10
faithful controls. Every positive case contains exactly one seeded error. The phrases are automatic
checks, not medical ground truth; use the optional reviewer override sheet for valid paraphrases.

Validate the dataset without making model calls:

```bash
python3 -m hallucination_eval.cli validate
```

Run a small live smoke test, then the full set:

```bash
python3 -m hallucination_eval.cli run-challenges --limit 3
python3 -m hallucination_eval.cli run-challenges --delay-seconds 2
```

The live run requires `GEMINI_API_KEY` or `GOOGLE_API_KEY`. Use `--model MODEL_NAME` to override
`GEMINI_MODEL`. Results checkpoint after every case to
`evaluation/hallucinations/results/challenge_results.jsonl`.

The challenge runner forces one Readability rewrite after refinement, even when the short challenge
text is already below the grade target. This is an intentional stress test of factual preservation;
each result records `readability_mode=forced_single_rewrite`. Natural pipeline runs retain the
ordinary grade-gated Readability behavior.

Each Verifier and Readability request has a 90-second deadline by default. Change it with
`--timeout-seconds` when needed. A timed-out case is checkpointed as failed and the run continues.
Rerunning against the same output skips successful checkpoints and retries failed or missing cases.
On free-tier API keys, use a delay such as `--delay-seconds 15` to stay below request-per-minute
limits; positive cases make up to three requests each.

Score the run:

```bash
python3 -m hallucination_eval.cli score-challenges
```

For any result where exact phrase matching misjudges a correct paraphrase, create and complete a
manual override sheet:

```bash
python3 -m hallucination_eval.cli make-assessment-template
python3 -m hallucination_eval.cli score-challenges \
  --assessments evaluation/hallucinations/challenge_assessments.csv
```

Leave an override cell blank to retain automatic scoring. Fill it with `true` or `false` only after
reviewing the source and output. The controlled report includes Verifier precision/recall/F1 and
false-positive rate, Refiner correction rate, end-to-end containment, and Readability regression.

## Natural frequency

First run the existing sequential pipeline on the desired normal sample. Keep the sample selection
fixed and record it with the report. The repository currently contains 40 MedAESQA cases. Run a
three-case smoke test, a 30-case pilot, or all 40 as follows:

```bash
FAITHFULMED_EVAL_LIMIT=3 FAITHFULMED_EVAL_DELAY_SECONDS=0 \
  python3 sequential_agent/sequential_agent.py
FAITHFULMED_EVAL_LIMIT=30 python3 sequential_agent/sequential_agent.py
python3 sequential_agent/sequential_agent.py
```

For a stronger main prevalence estimate, add and review at least 100 representative cases. Do not
use the controlled challenge cases to estimate frequency.

Turn the pipeline trace into a review sheet:

```bash
python3 -m hallucination_eval.cli make-natural-template \
  --pipeline-results evaluation/results/pipeline_results.json \
  --output evaluation/hallucinations/natural_annotations.csv
```

Review every stage row against `source_text` and follow `annotation_guide.md`. A row with no error
must still be completed with `gold_hallucination=false` and its clinical claim count. If a stage has
multiple errors, duplicate that stage's row and give each error a distinct ID. Reuse the same error
ID at later stages while that same error remains present.

Then score the completed sheet:

```bash
python3 -m hallucination_eval.cli score-natural \
  --annotations evaluation/hallucinations/natural_annotations.csv
```

The report provides case prevalence with a Wilson 95% confidence interval, hallucinations per 100
reviewed clinical claims, first-introduction stage, drug/procedure and subtype counts, and final
escape rate.

## Review policy

Two reviewers should independently label the pilot. Resolve disagreements before scoring. At a
minimum, a second reviewer should check every positive label and a random sample of negative rows.
Because the fixtures are synthetic and marked provisional, obtain clinical review before using the
numbers in a medical, academic, or public claim.

Generated results and reviewer CSVs may contain sensitive source text. They are ignored by Git by
default and should be handled according to the project's data policy.
