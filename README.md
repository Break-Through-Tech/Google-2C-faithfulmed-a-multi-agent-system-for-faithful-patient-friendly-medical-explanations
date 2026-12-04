# AI Studio Challenge: FaithfulMed: Translation of Medical Documents

> FaithfulMed is a multi-agent AI system that turns complex clinical documents, like discharge summaries and medical reports, into patient-friendly explanations that are both easy to read and faithful to the source.

---

### 👥 **Team Members**

| Name            | GitHub Handle | Contribution                                                            |
|-----------------|---------------|-------------------------------------------------------------------------|
| Angelina Cheng  | @ang-cheng    | Vector retrieval index over MedlinePlus glossary & the refiner agent    |
| Monica Barbosa  | @officialmon1 | Single Gemini-baseline & the readability agent                          |
| Nahom Terrefe   | @nahom70      | Vector retrieval index over MedlinePlus glossary & the extractor agent  |
| Saanvi Goyal    | @SaanviGoyal  | Exploratory data analysis & the verifier agent                          |
| Saika Chowdhury | @SaC34        | Success rubric, shared evaluation harness, & the sequential agent       |
| Yuxin Zeng      | @yzeng0521    | Single Gemini-baseline & the simplifier agent                           |

---

## 🎯 **Project Highlights**

- **Five-agent pipeline in Google ADK:** A `SequentialAgent` chains Extractor → Simplifier → a bounded Verifier ↔ Refiner `LoopAgent` (max 2 iterations) → Readability, so every run is a deterministic, traceable DAG rather than open-ended agent recursion.
- **Source-grounded extraction:** On a frozen 37-question MedAESQA test split, the Extractor recovered **~80% of expert "nuggets"** (atomic facts), and every extracted atom carries a verbatim source quote (evidence-check failure rate ≈2%).
- **RAG-grounded simplification:** The Simplifier explains medical terms using MedlinePlus lay definitions retrieved from a Qdrant vector index (Gemini `gemini-embedding-2`, 768-dim), plus exact-match lookup for medical abbreviations, and records which definition grounded each term.
- **Readability that works on real reports:** The Readability agent brought **9 of 10** real MTSamples urology passages to an 8th-grade level or below (synthetic tests: average grade 17.7 → 5.2).
- **Early end-to-end results:** On the first urology gold reports, both the full pipeline and a single well-prompted Gemini call stayed at or below 8th grade and met the ≥85% faithfulness target. The pipeline read about **0.7 grade levels easier** and was **~30% shorter** (grade 7.0 vs 7.7, 144 vs 201 words). Faithfulness was about the same (87.5% vs 85.7%), and **neither is under the 10% hallucination target yet**.
- **Open vs closed model:** Running the full pipeline on open-weights Gemma instead of Gemini kept the text readable (grade 7.7) but **more than doubled the hallucination rate** (28.6% vs 12.5%).
- **Honest Verifier calibration:** Against MedAESQA's human evidence-support labels, the LLM-as-judge Verifier reached **67% agreement (Cohen's κ ≈ 0.34)**, below our ≥80% / κ ≥ 0.6 target, and error analysis showed it is too strict rather than too lenient. A revised Verifier that checks the original report, not only the extracted facts, caught **12 of 12** planted errors with **no false alarms** in an early balanced urology check (15 cases).
- **Evaluation harness first:** A shared harness scores every system the same way (Flesch-Kincaid, SMOG, UMLS-based jargon density, length, refusal rate) on a frozen set of 50 urology reports.
- **Per-agent traces and demo:** A trace recorder logs each agent's output, latency and tokens on every loop pass, with sentence-level evidence attribution. A Streamlit demo app is in `demo/`.

---

## 👩🏽‍💻 **Setup and Installation**

**1. Clone the repository**

```bash
git clone https://github.com/Break-Through-Tech/Google-2C-faithfulmed-a-multi-agent-system-for-faithful-patient-friendly-medical-explanations.git
cd Google-2C-faithfulmed-a-multi-agent-system-for-faithful-patient-friendly-medical-explanations
```

**2. Install dependencies** (Python 3.11+; the Refiner was validated on 3.13)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Set up the environment.** Create a `.env` in the repo root (it is git-ignored, so never commit it):

```
GEMINI_API_KEY=...        # free key from https://aistudio.google.com/apikey
QDRANT_URL=...            # Qdrant Cloud cluster URL, or http://localhost:6333 for local Docker
QDRANT_API_KEY=...        # leave empty for local Qdrant; teammates who only query can use a read-only key
UMLS_API_KEY=...          # used by the harness's medical-jargon density metric
GEMINI_MODEL=gemini-3.5-flash-lite   # optional: one switch sets the model for the whole pipeline
```

**4. Access the datasets.** Datasets are downloaded locally, not committed. See [data/README.md](data/README.md) for download links and licenses.
- `data/medaesqa_v1.json`: download from OSF (https://osf.io/ydbzq).
- MTSamples: downloaded automatically from a public CSV mirror the first time the pipeline runs.
- MedlinePlus XML: place in `data/raw/medlineplus/` (layout in [retrieval/README.md](retrieval/README.md)).

**5. Build or query the retrieval index.** The shared Qdrant collection only needs to be built once per team. Full details are in [retrieval/README.md](retrieval/README.md).

```bash
python -m scripts.build_retrieval_corpus --definitions-dir data/raw/medlineplus/definitions \
  --health-topics data/raw/medlineplus/mplus_topics_compressed_YYYY-MM-DD.zip
python -m scripts.build_retrieval_index
python -m scripts.evaluate_retrieval
```

**6. Run the code**

```bash
# Full multi-agent pipeline on the frozen urology gold set (LIMIT = 3 by default for a quick, cheap run)
python sequential_agent/sequential_agent.py

# Per-agent evaluations
python -m extractor.run_test                                                   # Extractor vs. MedAESQA nuggets
python -m scripts.evaluate_refiner --input tests/fixtures/urology_dev.jsonl \
  --output-dir reports/refiner_dev_live_20 --limit 20 --mode live              # Refiner (see refiner/README.md)

# Interactive demo
streamlit run demo/app.py

# Tests (all offline: Gemini is faked and Qdrant runs in memory)
python -m unittest discover -s tests -t .
```

Notebooks for EDA, the single-Gemini baseline, the Readability agent and Verifier calibration are in [`notebooks/`](notebooks/). The Verifier calibration notebook is set up to run in Google Colab.

> **Free-tier note:** The Gemini free tier is rate-limited (~15 requests/min), and requests are shared across the team, so live scripts space their calls out and cache outputs. Coordinate large evaluation runs.

---

## 🏗️ **Project Overview**

**Break Through Tech AI Program.** FaithfulMed is our team's Fall 2026 challenge project in the Break Through Tech AI Studio, where fellows work in teams on a real-world AI problem posed by an industry host company over roughly 12 weeks.

**Host company, objective and scope.** Our host company is **Google**, with Challenge Advisor Ram Seshadri. The project is built on Google's open stack: Gemini via Google AI Studio, the Agent Development Kit (ADK), and Gemini embeddings. Our core research question is:

> Does a pipeline of specialized agents produce explanations that are *both* more readable *and* more faithful than a single well-prompted LLM, and **which agents actually matter** for each goal?

Each fellow owns one agent end-to-end:

| Agent | Job |
|---|---|
| **Extractor** | Breaks the clinical document into typed, atomic facts ("atoms"), each tied to a verbatim source quote |
| **Simplifier** | Rewrites each atom in plain language, grounded in retrieved MedlinePlus lay definitions |
| **Verifier** | LLM-as-judge that flags unsupported claims, omissions, and reading-level problems |
| **Refiner** | Makes the smallest source-supported fix for each issue the Verifier flags, and nothing else |
| **Readability** | Rewrites toward an 8th-grade reading level and re-scores until it passes (bounded attempts) |

To keep the work deep rather than broad, we narrowed the evaluation domain to **urology** (MTSamples urology reports plus synthetic urology test cases).

**Real-world significance.** Patients routinely receive discharge instructions, lab results and care plans written for clinicians. In our own analysis, the average MTSamples report reads at a **10th-grade level**, and 84% of our urology gold reports are above 8th grade, the level health-literacy guidance (AHRQ, CDC) recommends. Large language models can close this gap, but the main blocker to using them with patients is **hallucination**: a fluent explanation with one wrong dose or measurement can cause real harm. FaithfulMed treats faithfulness as a first-class, measured goal alongside readability, and every claim in the final text can be traced back to the source.

---

## 📊 **Data Exploration**

**Datasets used.** All datasets are public and de-identified, synthetic, or expert-curated. No PHI/PII is involved.

| Dataset | Origin | Format / size | Role in FaithfulMed |
|---|---|---|---|
| **MedAESQA** | NLM / *Scientific Data* 2025 (CC BY 4.0) | JSON; 40 questions × (1 expert + 30 machine answers), 7,651 evidence excerpts, human accuracy and evidence-support labels | Evaluation only: Verifier calibration, Extractor gold ("nuggets") |
| **MTSamples** | mtsamples.com (public CSV mirror) | 4,999 de-identified transcribed reports, 40 specialties | Source documents to simplify (urology subset) |
| **MedQuAD** | NIH/NLM (GitHub) | 47,441 consumer-health Q&A pairs from 12 NIH sites (XML) | Consumer-tone comparison, retrieval source |
| **MedlinePlus** | NLM (XML downloads) | Glossary definitions (5 categories) + Health Topics | RAG knowledge base for the Simplifier |
| **Synthetic urology fixtures** | Generated by the team | 50 dev + 50 frozen test cases | Refiner development and testing |

**Preprocessing.**
- Dropped empty transcriptions and filtered MTSamples to the urology specialty (158 reports).
- Froze a **50-report urology gold set** with a fixed random seed. Only report IDs plus a fingerprint of the CSV are committed, never report text, so everyone evaluates the same reports without redistributing data.
- Parsed MedlinePlus XML into deterministic, de-duplicated chunks with stable IDs and provenance (title, section, URL) before embedding.
- Split MedAESQA into 3,526 sentence-level rows (1,857 calibration / 1,669 held-out test), with a human label of 1 when a cited paper supports the sentence and none contradict it.

**Key EDA insights.**
- **Clinical text is hard to read.** MTSamples reports average **Flesch-Kincaid grade 10.1** (mean length 462 words). Urology reports average grade 10.0; on our gold set the median is 9.3, and **84% are above 8th grade**.
- **Even "plain language" sources sit near the target.** MedlinePlus glossary definitions average grade **8.3**, which shows how hard ≤8th grade is and why the Readability agent is needed even after RAG grounding.
- **Consumer Q&A was not easier.** We expected MedQuAD's consumer answers to be easier than clinical reports, but urology-related MedQuAD answers averaged grade **12.3**, harder than MTSamples urology reports (10.0).
- **Length doesn't predict difficulty.** Within the urology subset, report length and FK grade were essentially uncorrelated (r ≈ −0.03), so long reports aren't necessarily harder per sentence.

**Challenges and assumptions.**
- **MedQuAD has large gaps:** only ~35% of pairs have answers, because three MedlinePlus subsets had answers removed for copyright. The urology subset also has 230 duplicate questions across sources.
- **Small, skewed specialties:** Urology is only 158 of 4,999 MTSamples reports, with 2 empty transcriptions and 1 exact duplicate.
- **Label skew in MedAESQA:** about 91% of calibration sentences are labeled "supported," so we calibrated the Verifier on a balanced sample to keep accuracy meaningful.
- **MTSamples and Synthea are not pre-paired** for simplification, so there is no reference "gold" simplification. Faithfulness is judged against the source itself.

---

## 🧠 **Model Development**

This is an LLM / RAG / multi-agent orchestration problem, not classic supervised learning. There is no loss to minimize. "Training" means prompt design, retrieval design, and calibration against human labels.

**Models**
- **Gemini** via Google AI Studio (free tier): `gemini-3.5-flash-lite` as the default pipeline model, `gemini-3.5-flash` for the Simplifier, and `gemini-3.6-flash` for the single-call baseline. One environment variable switches the model across the pipeline.
- **Gemini `gemini-embedding-2`** (768-dim, cosine) for retrieval, stored in **Qdrant**.
- **Gemma** (open weights, run locally via Ollama) as a drop-in replacement for Gemini in the full pipeline, to compare an open model against a closed one.

**Architecture**

```text
source document
   │
   ▼
Extractor ──► Simplifier (+ MedlinePlus RAG) ──► ┌ Verifier ⇄ Refiner ┐ ──► Readability ──► patient explanation
                                                 └ LoopAgent, max 2   ┘
```

- **Extractor:** Structured-output prompting with a Pydantic schema. Atoms are typed (condition, medication, procedure, test result, instruction, …), IDs are assigned by code rather than the LLM, and every atom must quote its evidence verbatim from the source.
- **Simplifier:** Two Gemini calls per document, both batched over all atoms. One call finds difficult terms. Abbreviations are then resolved by exact match against the MedlinePlus abbreviation list, and other terms by top-k retrieval (k = 2, similarity ≥ 0.55). The second call rewrites each atom using only those definitions. Definitions explain terms but may not add new facts.
- **Verifier:** LLM-as-judge returning structured JSON: `faithful`, `unsupported_claims`, `omissions`, `reading_level_ok`. The revised version checks the draft against the **original report** as well as the extracted facts, because the Extractor misses about 20% of facts and the Verifier was flagging correct statements it couldn't find among the extracted facts. It labels each flag `Contradicted:` or `Not stated:`, and it only flags not-stated claims that add a new fact about the patient (a diagnosis, number, drug, risk or instruction), not general explanations of a term.
- **Refiner:** A deterministic gate skips the model call when nothing is flagged. Otherwise it makes flag-scoped, source-grounded edits, validated with Pydantic invariants (for example, the draft may not change when the decision is "no refinement").
- **Readability:** Scores with Flesch-Kincaid and rewrites if the score is above 8th grade, with a bounded number of attempts. Cases where meaning may have changed are flagged for a faithfulness check.

**Baseline.** A single structured Gemini call with a prompt that ranks faithfulness above readability. It returns the explanation, the terms it explained, unclear items, and a refusal flag. It runs on the same frozen urology gold set, with outputs cached so the same report never costs two API calls.

**Evaluation setup**
- **Frozen sets:** 50 urology MTSamples reports (pipeline and baseline), the MedAESQA test split (Extractor and Verifier), and 50 dev / 50 test synthetic urology fixtures (Refiner and Verifier). Prompts are tuned on dev splits only.
- **Metrics:** Flesch-Kincaid grade (primary readability), SMOG, UMLS-based medical-jargon density, word count, and refusal rate. For faithfulness: the share of outputs that a fixed LLM judge (using the Verifier's rules) finds free of unsupported claims; numbers in the output that don't appear in the source; Verifier agreement with human labels (accuracy, Cohen's κ); Verifier error recall and false-alarm rate on the urology fixtures; and nugget recall / atom precision for the Extractor.
- **Reproducibility:** Temperature 0, fixed seeds, versioned prompts, and run locks recording model, prompt version and code hash.

---

## 📈 **Results & Key Findings**

> End-to-end numbers are **early results on small samples**. The baseline has run on 14 of the 50 gold reports so far, the pipeline on a small test run, and the two have not yet been run on the same reports. Treat the differences below as early signals, not final rankings. The full 50-report comparison, ablations and the multi-model leaderboard are in progress (see Next Steps).

### End to end: single Gemini call vs. full pipeline vs. open model

| System | Reports | Faithful | Hallucination rate | Reading grade (FK) | Words | Refusals |
|---|---|---|---|---|---|---|
| Source reports (no system) | 14 | n/a | n/a | 9.5 | n/a | n/a |
| **Baseline:** single Gemini call (`gemini-3.6-flash`) | 14 | **85.7%** (12/14; 90% CI 65–95%) | 14.3% | **7.7** (10/14 at ≤8) | 201 | 0 |
| **Full pipeline,** Gemini | ~8 <!-- TODO: confirm exact n and Gemini variant --> | **87.5%** | 12.5% | **7.0** | 144 | 0 |
| **Full pipeline,** Gemma (open weights) | ~7 <!-- TODO: confirm exact n --> | **85.7%** | 28.6% <!-- TODO: faithful + hallucination ≠ 100%; confirm definitions --> | **7.7** | 79 | 0 |
| **Target** | | **≥ 85%** | **< 10%** | **≤ 8** | 100–300 | 0 |

*Baseline faithfulness was judged by `gemini-3.5-flash-lite` using the Verifier's rules, and hallucination rate is the share of outputs with at least one unsupported claim. Pipeline numbers come from the team's pipeline evaluation run.*

### Per-agent evaluations

| Component | Evaluation set | Result | Target |
|---|---|---|---|
| Extractor | MedAESQA test split (37 questions) | Nugget recall **0.80**; atom precision (lower bound) **0.75**; evidence-check failures **≈2%** | n/a |
| Readability agent | 10 real MTSamples urology passages | **9/10 (90%)** at ≤8th grade within 2 rewrites | ≥80% at ≤8th grade |
| Readability agent | 5 synthetic urology passages | 5/5 pass; avg FK grade **17.7 → 5.2** | ≥80% at ≤8th grade |
| Verifier (original) | 100 balanced MedAESQA calibration rows | Accuracy **0.67** (90% range 0.59–0.75); Cohen's κ **≈0.34** | ≥80%, κ ≥ 0.6 |
| Verifier (revised) | 15 urology dev fixtures, 3 per error category | Error recall **12/12**; false alarms **0/3** | recall ≥90%, false alarms ≤15% |

**Key findings**
- **A careful single prompt is a strong baseline.** The baseline already reached 8th grade or below on average and **changed no numbers in any of its 14 outputs**. Its one clear error was serious, though: it said the testicles and epididymis were removed when the report says only a spermatocele sac was removed. Its other flagged output came from the source itself, a report that names the same drug as both "Ventura" and "Sanctura", which the baseline correctly listed as unclear.
- **So far, the pipeline's main gain is readability, not faithfulness.** It is about 0.7 grade levels easier and about 30% shorter than the baseline, with similar faithfulness. Two reasons: the Readability agent explicitly targets grade level, while the faithfulness safety net (Verifier ↔ Refiner) is only as good as the Verifier, and each extra step (extraction, definitions) is another chance to lose or distort a fact.
- **The open model hallucinates more.** With Gemma in place of Gemini, the pipeline's output stayed readable but much shorter (79 words), and more than twice as many outputs contained an unsupported claim.
- **The Readability agent hits its target on real reports**, but passing Flesch-Kincaid doesn't guarantee understanding. Some outputs still contained hard medical terms, which is why we track jargon density alongside FK grade and ground term explanations in the Simplifier.
- **The Verifier is too strict, not too lenient.** Of its 33 disagreements with humans, 25 were false negatives (rejecting sentences humans judged supported) and only 8 were false positives. It passed just a third of sentences whose citations were all "supporting." For a safety-critical checker, conservative errors are the less harmful kind, but over-flagging sends correct text to the Refiner unnecessarily.
- **Part of the strictness came from the design, not the prompt.** In the pipeline, the Verifier only saw the Extractor's facts, so correct statements the Extractor had missed looked unsupported. The revised Verifier also sees the original report. On a balanced urology check it caught every planted error (wrong sizes, reversed negations, wrong drugs, missed follow-ups) and passed all correct drafts. Its remaining weakness is listing minor omissions (for example, "taken orally") that would send extra edits to the Refiner.
- **Structured output was reliable:** 0 of 140 Verifier calls returned malformed JSON.
- **Grounding is traceable end to end.** Because extraction quotes the source and the Simplifier records which MedlinePlus definition it used, the demo can show evidence for each sentence of the final text.

**Fairness.** We have not yet run a structured bias audit. A planned audit would test whether the pipeline performs worse on reports involving non-English names, rare conditions, or specific demographic markers.

---

## 🚀 **Next Steps**

**Limitations**
- The original Verifier is below its agreement target (κ ≈ 0.34 vs. 0.6), and verification is only as good as the judge. The revised Verifier's results so far cover only 15 short synthetic cases, including just 3 correct drafts.
- End-to-end comparisons so far use small samples (14 baseline and ~8 pipeline reports) that are not the same reports, so differences in faithfulness are within noise.
- Faithfulness is judged by an LLM using the Verifier's own rules, so the judge shares the Verifier's blind spots.
- Flesch-Kincaid rewards short sentences and short words, not true comprehension.
- Evaluation is limited to urology, and the synthetic Refiner fixtures are not yet independently clinically reviewed.
- Free-tier rate limits and model availability (for example, 503 "high demand" errors) slowed large evaluation runs.

**What we'd do with more time or resources**
- Finish the baseline on the remaining 36 gold reports, run the pipeline on the **same 50 reports**, and score both with one fixed judge, comparing them report by report. Then run **ablations** (remove one agent at a time) to show which agents matter for faithfulness vs. readability.
- Score faithfulness **claim by claim** (count unsupported and omitted claims) instead of pass/fail per document, so smaller differences between systems show up.
- Build the **leaderboard** across Gemini, Gemma open weights, and one external open model (faithfulness, readability, latency, cost, openness). The harness for this is built; the runs were blocked by free-tier quotas and 503 errors.
- Finish calibrating the revised Verifier on all 50 dev fixtures, tighten its omission rule, then report once on the held-out test fixtures and the MedAESQA test split. Also try voting across runs and an agent-debate variant.
- Have the Refiner edit only flagged sentences, and keep a refined draft only if the Verifier finds fewer issues in it than in the original.
- Have clinicians review outputs and the synthetic fixtures.

**Additional datasets and techniques**
- PLABA plain-language pairs as gold references for simplification, and Synthea FHIR records as a discharge-summary stress test.
- Tool-augmented agents (UMLS lookup for the Extractor, DrugBank for the Verifier).
- A Spanish-language extension, and a LoRA fine-tuning experiment on a small Gemma model.

---

## 📝 **License**

This project is licensed under the MIT License.

Datasets keep their own licenses: MedAESQA is CC BY 4.0; PLABA is research-use only and is not redistributed; MTSamples is de-identified and raw records are not re-posted.

---

## 📄 **References**

- MedAESQA: evidence-supported medical QA dataset, *Scientific Data* (2025). Data: https://osf.io/ydbzq · Code: https://github.com/deepaknlp/MedAESQA
- Attal et al., PLABA plain-language adaptation of biomedical abstracts, *Scientific Data* (2023). https://osf.io/rnpmf/
- Ben Abacha & Demner-Fushman, MedQuAD: Medical Question Answering Dataset. https://github.com/abachaa/MedQuAD
- MTSamples transcribed medical reports. https://www.mtsamples.com/
- MedlinePlus XML files, U.S. National Library of Medicine. https://medlineplus.gov/xml.html
- Google Agent Development Kit (ADK). https://google.github.io/adk-docs
- Gemini API. https://ai.google.dev
- Qdrant vector database. https://qdrant.tech
- `textstat` readability library. https://pypi.org/project/textstat/

---

## 🙏 **Acknowledgements**

Thank you to our Challenge Advisor **Ram Seshadri** and the Google team for the project and technical guidance, to our AI Studio Coach **Rohil Saraf** for support throughout the program, and to the Break Through Tech AI Studio team for making this experience possible.
