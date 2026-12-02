import sys
import random
import asyncio
import traceback
import json

from pathlib import Path
from uuid import uuid4

import streamlit as st

# Allow imports from the existing project.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.shared_test_cases import load_test_cases


st.set_page_config(
    page_title="FaithfulMed",
    layout="wide"
)

# Load custom CSS
css_path = Path(__file__).parent / "styles.css"

st.markdown(
    f"<style>{css_path.read_text()}</style>",
    unsafe_allow_html=True
)

# Initialize session state
if "medical_document" not in st.session_state:
    st.session_state.medical_document = ""

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None

if "last_example_id" not in st.session_state:
    st.session_state.last_example_id = None

def load_example():
    dataset_path = (
        PROJECT_ROOT / "tests" / "fixtures" / "urology_dev.jsonl"
    )

    with open(dataset_path, "r", encoding="utf-8") as file:
        cases = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    available_cases = [
        case for case in cases
        if case["source_text"] != st.session_state.medical_document
    ]

    example = random.choice(available_cases or cases)

    st.session_state.medical_document = example["source_text"]
    st.session_state.last_example_id = example["example_id"]
    st.session_state.pipeline_result = None

# Header
st.markdown(
    """
    <div class="faithfulmed-header">
        <h1>FaithfulMed</h1>
        <p>A multi-agent system for faithful,
        patient-friendly medical explanations.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Medical document input
with st.container(border=True):
    left, right = st.columns([4, 1])

    with left:
        st.subheader("Enter a medical document")
        st.write(
            "Load a synthetic urology example from our development "
            "dataset or paste a de-identified medical document below."
        )

    with right:
        st.button(
            "Load Example",
            on_click=load_example,
            use_container_width=True
        )

    with st.form(
        "medical_document_form",
        border=False,
        enter_to_submit=False
    ):
        medical_document = st.text_area(
            "Medical document",
            key="medical_document",
            height=200,
            placeholder="Paste a medical document here...",
            label_visibility="collapsed"
        )

        left, center, right = st.columns([1, 2, 1])

        with center:
            generate = st.form_submit_button(
                "Generate Explanation",
                type="primary",
                use_container_width=True
            )

    if generate:
        st.session_state.pipeline_result = None

        if not medical_document.strip():
            st.warning("Please enter or load a medical document.")

        else:
            with st.spinner("FaithfulMed is processing your document..."):
                try:
                    from sequential_agent.sequential_agent import main

                    result = asyncio.run(
                        main(
                            source_text=medical_document.strip(),
                            case_id=str(uuid4())
                        )
                    )

                    st.session_state.pipeline_result = result

                except Exception as error:
                    traceback.print_exc()
                    st.error(
                        f"Unable to process the document "
                        f"({type(error).__name__})."
                    )

# Results navigation
overview, agents, evidence = st.tabs([
    "Overview",
    "Agent Breakdown",
    "Evidence & Flags"
])

# Prepare agent outputs
result = st.session_state.pipeline_result


def as_dict(value):
    if isinstance(value, dict):
        return value

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return {}


extractor_output = as_dict(
    result.get("atoms") if result else None
)

atoms = extractor_output.get("atoms") or []

simplified_atoms = (
    result.get("simplified_atoms") or []
    if result else []
)

verdict = as_dict(
    result.get("verdict") if result else None
)

with overview:
    result = st.session_state.pipeline_result

    st.subheader("Patient-Friendly Explanation")

    with st.container(border=True):
        if result is None:
            st.write(
                "Your generated explanation will appear here."
            )
        elif result.get("final_answer"):
            st.write(result["final_answer"])
            st.caption("Result from the most recently submitted document.")
        else:
            st.warning(
                "The pipeline did not return a final explanation."
            )

    st.subheader("Readability Metrics")

    metrics = (
        result.get("readability_metrics") or {}
        if result is not None
        else {}
    )

    def format_metric(key, percentage=False, integer=False):
        value = metrics.get(key)

        if value is None:
            return "—"

        if percentage:
            return f"{value * 100:.1f}%"

        if integer:
            return str(int(value))

        return f"{value:.2f}"

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Flesch-Kincaid Grade",
            format_metric("flesch_kincaid_grade")
        )

    with col2:
        st.metric(
            "SMOG Index",
            format_metric("smog_index")
        )

    with col3:
        st.metric(
            "Medical Term Density",
            format_metric(
                "medical_term_density",
                percentage=True
            )
        )

    with col4:
        st.metric(
            "Word Count",
            format_metric("word_count", integer=True)
        )

    st.caption(
        "Target reading level: eighth grade or below."
    )

    st.caption(
        "Medical term density uses UMLS when configured; "
        "otherwise, difficult-word density is used as a proxy."
    )


with agents:
    st.subheader("Agent Breakdown")

    st.write(
        "Explore the purpose and output of each "
        "agent in the FaithfulMed pipeline."
    )

    # Extractor Agent
    with st.expander("1. Extractor Agent"):
        st.write(
            "Extracts clinical facts from the original "
            "medical document."
        )

        if atoms:
            st.markdown(f"**Extracted facts: {len(atoms)}**")

            for index, atom in enumerate(atoms, start=1):
                st.markdown(
                    f"**{index}. {atom.get('claim', '')}**"
                )

                st.caption(
                    f"Type: {atom.get('type', 'Unavailable')} | "
                    f"Importance: {atom.get('importance', 'Unavailable')}"
                )

                st.divider()

        else:
            st.caption("No extraction results available.")

    # Simplifier Agent
    with st.expander("2. Simplifier Agent"):
        st.write(
            "Rewrites extracted clinical facts using "
            "plain language and retrieved medical definitions."
        )

        if simplified_atoms:
            for index, atom in enumerate(
                simplified_atoms, start=1
            ):
                st.markdown(f"**Clinical fact {index}**")

                original, simplified = st.columns(2)

                with original:
                    st.markdown("**Original fact**")
                    st.write(atom.get("source_text", ""))

                with simplified:
                    st.markdown("**Simplified fact**")
                    st.write(atom.get("plain_text", ""))

                st.divider()

        else:
            st.caption("No simplification results available.")

    # Verifier Agent
    with st.expander("3. Verifier Agent"):
        st.write(
            "Checks the draft for unsupported clinical "
            "claims and important omissions."
        )

        if verdict:
            faithful = verdict.get("faithful")
            unsupported = verdict.get("unsupported_claims")
            omissions = verdict.get("omissions")

            if faithful is True:
                st.success(
                    "No unsupported claims detected "
                    "in the evaluated draft."
                )
            elif faithful is False:
                st.warning(
                    "Potential faithfulness issues detected."
                )
            else:
                st.caption("Faithfulness verdict unavailable.")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Unsupported Claims",
                    len(unsupported)
                    if isinstance(unsupported, list)
                    else "—"
                )

            with col2:
                st.metric(
                    "Omissions",
                    len(omissions)
                    if isinstance(omissions, list)
                    else "—"
                )

            st.caption(
                "This assessment applies to an intermediate "
                "draft. See Evidence & Flags for details."
            )

        else:
            st.caption("No verification results available.")

    # Refiner Agent
    with st.expander("4. Refiner Agent"):
        st.write(
            "Revises the draft based on feedback "
            "provided by the Verifier Agent."
        )

        if result and result.get("draft"):
            st.markdown("**Latest refined draft**")
            st.write(result["draft"])

        else:
            st.caption("No refinement results available.")

    # Readability Agent
    with st.expander("5. Readability Agent"):
        st.write(
            "Evaluates and improves the reading difficulty "
            "of the medical explanation."
        )

        if result and result.get("final_answer"):
            passed = result.get("readability_passed")

            if passed is True:
                st.success("Eighth-grade reading target met.")

            elif passed is False:
                st.warning("Eighth-grade reading target not met.")

            else:
                st.caption("Reading target assessment unavailable.")

            st.markdown("**Final explanation**")
            st.write(result["final_answer"])

            st.caption(
                "See Overview for the final readability metrics."
            )

        else:
            st.caption("No readability results available.")


with evidence:
    st.subheader("Evidence & Flags")

    st.write(
        "Inspect supporting evidence, retrieved medical "
        "references, and potential faithfulness issues."
    )

    # Verification Findings
    st.markdown("### Verification Findings")

    with st.container(border=True):
        if verdict:
            faithful = verdict.get("faithful")
            unsupported = verdict.get("unsupported_claims")
            omissions = verdict.get("omissions")

            if faithful is True:
                st.success(
                    "No unsupported claims detected "
                    "in the evaluated draft."
                )

            elif faithful is False:
                st.warning(
                    "Potential faithfulness issues detected."
                )

            else:
                st.caption("Faithfulness assessment unavailable.")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Unsupported Claims",
                    len(unsupported)
                    if isinstance(unsupported, list)
                    else "—"
                )

            with col2:
                st.metric(
                    "Omissions",
                    len(omissions)
                    if isinstance(omissions, list)
                    else "—"
                )

            st.markdown("**Unsupported Claims**")

            if unsupported:
                for claim in unsupported:
                    st.write(f"- {claim}")

            elif unsupported == []:
                st.write("None detected.")

            else:
                st.caption("Unavailable.")

            st.markdown("**Omissions**")

            if omissions:
                for omission in omissions:
                    st.write(f"- {omission}")

            elif omissions == []:
                st.write("None detected.")

            else:
                st.caption("Unavailable.")

            st.caption(
                "These findings apply to the evaluated "
                "intermediate draft, not necessarily "
                "the final explanation."
            )

        else:
            st.caption("No verification results available.")

    # Source Evidence
    st.markdown("### Source Evidence")

    st.write(
        "Clinical facts extracted from the original medical "
        "document and their associated source quotations."
    )

    with st.expander("View extracted facts and supporting quotations"):
        if atoms:
            evidence_failures = extractor_output.get(
                "evidence_failures"
            )

            hedge_flags = extractor_output.get(
                "hedge_flags"
            )

            for index, atom in enumerate(atoms, start=1):
                st.markdown(f"**Clinical Fact {index}**")
                st.write(atom.get("claim", "Unavailable."))

                st.markdown("**Supporting Quotation**")

                quotation = atom.get("evidence")

                if quotation:
                    st.write(quotation)
                else:
                    st.caption("Unavailable.")

                atom_id = atom.get("id")

                if atom_id:
                    st.caption(f"Fact ID: {atom_id}")

                if atom_id and atom_id in (evidence_failures or []):
                    st.warning(
                        "This quotation failed the source evidence check."
                    )

                if atom_id and atom_id in (hedge_flags or []):
                    st.warning(
                        "Potential uncertainty or hedging issue."
                    )

                st.divider()

            st.markdown("**Evidence Check Failures**")

            if evidence_failures:
                st.write(evidence_failures)

            elif evidence_failures == []:
                st.write("None detected.")

            else:
                st.caption("Unavailable.")

            st.markdown("**Uncertainty and Hedge Flags**")

            if hedge_flags:
                st.write(hedge_flags)

            elif hedge_flags == []:
                st.write("None detected.")

            else:
                st.caption("Unavailable.")

        else:
            st.caption("No source evidence available.")

    # Retrieved Medical References
    st.markdown("### Retrieved Medical References")

    st.write(
        "Medical references used by the Simplifier Agent "
        "to support plain-language explanations."
    )

    with st.expander("View medical terms and references"):
        references = {}

        for atom in simplified_atoms:
            definitions = atom.get("definitions") or {}

            for term, sources in definitions.items():
                references.setdefault(term, [])

                for source in sources:
                    if source not in references[term]:
                        references[term].append(source)

        if references:
            for term, sources in references.items():
                st.markdown(f"**{term}**")

                if not sources:
                    st.caption("No reference retrieved.")

                for source in sources:
                    title = source.get(
                        "title", "Medical reference"
                    )

                    url = source.get("url")
                    similarity = source.get("similarity")

                    st.write(title)

                    if url:
                        st.write(url)

                    if similarity is not None:
                        st.caption(
                            f"Retrieval similarity: "
                            f"{similarity:.3f}"
                        )

                    if source.get("stands_for"):
                        st.caption(
                            f"Abbreviation: {source['stands_for']}"
                        )

                    if source.get("ambiguous") is True:
                        st.caption("Ambiguous abbreviation.")

                st.divider()

            st.caption(
                "References were retrieved during simplification. "
                "Retrieval similarity does not represent "
                "a faithfulness score."
            )

        else:
            st.caption("No retrieved references available.")

st.divider()
st.caption(
    "Research prototype — not intended for clinical decision-making."
)