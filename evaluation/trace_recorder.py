"""Record what each agent did on a case, from the ADK event stream. Also holds the record shapes (StepRecord, Attribution, RunTrace).

Why events and not the final session state: the Refiner overwrites `draft` and the Verifier overwrites
`verdict` on every pass through the refine loop, so the final state only keeps the last pass. Each
agent's result arrives as an event (event.actions.state_delta), so recording events keeps every pass.

Evidence attribution comes from structures the pipeline already builds:
  Extractor   state["atoms"]            atoms with id, claim, evidence (verbatim source quote)
  Simplifier  state["simplified_atoms"] one entry per atom: source_text, plain_text, definitions
              (the draft is these plain_text pieces joined, so the link is exact right after the Simplifier)
The Refiner and Readability agents rewrite the text afterwards, so for the final text each sentence is
matched to the closest plain_text by word overlap. That last step is an approximation and is labelled so.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA_VERSION = "1"


# ----------------------------------------------------------------------------
# Record shapes. Field names for time and tokens follow the baseline outputs in outputs/baseline/raw
# (latency_s, input_tokens, output_tokens) so results can be compared.
# ----------------------------------------------------------------------------
@dataclass
class StepRecord:
    agent: str                         # ADK agent name: Extractor, Simplifier, Verifier, Refiner, Readability
    iteration: int                     # 1 the first time the agent runs, 2 the second (refine loop)
    output: dict                       # what it wrote to state, e.g. {"verdict": {...}}
    latency_s: Optional[float] = None  # time since the previous event, so approximate
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    error: Optional[str] = None


@dataclass
class Attribution:
    sentence_index: int
    sentence: str                      # one sentence of the final text
    atom_ids: list                     # extracted facts it most likely came from
    scores: list                       # one score per atom id
    method: str                        # how the link was made (see trace_recorder)
    source_evidence: list              # verbatim quotes from the source for those atoms
    definitions: list                  # retrieved glossary entries used for terms in those atoms


@dataclass
class RunTrace:
    run_id: str
    case_id: str
    config: dict                       # name, model, agents, prompt fingerprints: whatever defines the run
    steps: list                        # StepRecord, in the order events arrived
    final: dict                        # {"text": ..., "from": "final"}
    attributions: list                 # Attribution
    summary: dict                      # verifier verdicts per pass, whether the last draft was re-verified
    totals: dict
    extras: dict                       # state the agents set in callbacks (simplified_atoms, readability_*)
    created_at: str
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def validate_trace(d: dict) -> list:
    """Problems found in a trace dict. An empty list means it is well-formed."""
    problems = []
    for key in ("run_id", "case_id", "config", "steps", "final", "attributions", "summary", "totals", "schema_version"):
        if key not in d:
            problems.append(f"missing key: {key}")
    for i, s in enumerate(d.get("steps", [])):
        for key in ("agent", "iteration", "output"):
            if key not in s:
                problems.append(f"step {i} missing {key}")
    for i, a in enumerate(d.get("attributions", [])):
        if len(a.get("atom_ids", [])) != len(a.get("scores", [])):
            problems.append(f"attribution {i}: atom_ids and scores differ in length")
    try:
        json.dumps(d)
    except TypeError as e:
        problems.append(f"not JSON serializable: {e}")
    return problems


PRICES: dict = {}   # model -> (USD per million input tokens, USD per million output tokens). Fill in to get costs.

EXTRA_KEYS = ("simplified_atoms", "readability_scores", "readability_passed",
              "readability_rewrites", "requires_faithfulness_check")
_TEXT_KEYS = ("text", "final_text", "final_answer", "answer", "output", "explanation", "draft")
_STOP = set("a an the of to in on at for and or is are was were be been it its this that with as by from "
            "you your can may will should have has had not no do does".split())


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def _event_text(event) -> str:
    content = getattr(event, "content", None)
    parts = content.parts if content and getattr(content, "parts", None) else []
    return "".join(getattr(p, "text", None) or "" for p in parts)


def _text_of(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for k in _TEXT_KEYS:
            if isinstance(value.get(k), str) and value[k].strip():
                return value[k].strip()
    return None


# The Simplifier's state adapter sets state["atoms"] to a reshaped copy and then puts the original back,
# so its event carries a copy of the whole atoms dict. It is not the Simplifier's output, so leave it out.
IGNORED_KEYS = {"Simplifier": {"atoms"}}


def events_to_steps(events: list, start_time: float, model: Optional[str] = None,
                    ignored_keys: Optional[dict] = None) -> list:
    """events: list of (arrival_time_in_seconds, event). Partial streaming events are skipped."""
    ignored_keys = IGNORED_KEYS if ignored_keys is None else ignored_keys
    steps, seen, prev = [], {}, start_time
    for arrived, ev in events:
        if getattr(ev, "partial", False):
            continue
        delta = {k: v for k, v in dict(getattr(getattr(ev, "actions", None), "state_delta", None) or {}).items()
                 if k not in ignored_keys.get(ev.author, ())}
        text = _event_text(ev)
        if not delta and not text:
            continue
        agent = ev.author
        seen[agent] = seen.get(agent, 0) + 1
        usage = getattr(ev, "usage_metadata", None)
        tin = getattr(usage, "prompt_token_count", None) if usage else None
        tout = getattr(usage, "candidates_token_count", None) if usage else None
        cost = None
        if model in PRICES and tin is not None and tout is not None:
            pin, pout = PRICES[model]
            cost = round(tin * pin / 1e6 + tout * pout / 1e6, 6)
        steps.append(StepRecord(
            agent=agent, iteration=seen[agent],
            output=_jsonable(delta) if delta else {"text": text},
            latency_s=round(arrived - prev, 2), input_tokens=tin, output_tokens=tout, cost_usd=cost,
            error=getattr(ev, "error_message", None),
        ))
        prev = arrived
    return steps


# ----------------------------------------------------------------------------
# Evidence attribution
# ----------------------------------------------------------------------------
def _tokens(s: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in _STOP}


def _atom_list(atoms: Any) -> list:
    if isinstance(atoms, str):
        try:
            atoms = json.loads(atoms)
        except json.JSONDecodeError:
            return []
    if isinstance(atoms, dict):
        atoms = atoms.get("atoms", [])
    return [a for a in atoms if isinstance(a, dict)] if isinstance(atoms, list) else []


def _align(simplified_atoms: list, atoms: list) -> list:
    """For each simplified atom, the id of the extracted atom it came from (by claim text, else by position)."""
    by_claim = {str(a.get("claim")): a.get("id") for a in atoms}
    ids = []
    for i, sa in enumerate(simplified_atoms):
        aid = by_claim.get(str(sa.get("source_text")))
        if aid is None and len(simplified_atoms) == len(atoms):
            aid = atoms[i].get("id")
        ids.append(str(aid) if aid is not None else f"#{i}")
    return ids


def _evidence_for(atoms: list, atom_id: str) -> list:
    for a in atoms:
        if str(a.get("id")) == atom_id and a.get("evidence"):
            return [str(a["evidence"])]
    return []


def _definitions_for(sa: dict) -> list:
    out = []
    for term, hits in (sa.get("definitions") or {}).items():
        for h in hits or []:
            out.append({"term": term, **{k: h.get(k) for k in ("title", "url", "similarity", "stands_for") if k in h}})
    return out


def attribute_final_text(text: str, atoms: Any, simplified_atoms: Any,
                         threshold: float = 0.6, top_k: int = 2) -> list:
    atom_list = _atom_list(atoms)
    simp = [s for s in (simplified_atoms or []) if isinstance(s, dict)]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s]
    out = []

    if simp:
        ids = _align(simp, atom_list)
        for i, sent in enumerate(sentences):
            stoks, scored = _tokens(sent), []
            for j, sa in enumerate(simp):
                plain = str(sa.get("plain_text", ""))
                ptoks = _tokens(plain)
                if not stoks or not ptoks:
                    continue
                exact = sent.lower() in plain.lower()
                score = 1.0 if exact else len(stoks & ptoks) / len(stoks)
                if score >= threshold:
                    scored.append((score, 2 * len(stoks & ptoks) / (len(stoks) + len(ptoks)), j, exact))
            scored.sort(key=lambda t: (-t[0], -t[1]))
            top = scored[:top_k]
            out.append(Attribution(
                sentence_index=i, sentence=sent,
                atom_ids=[ids[j] for _, _, j, _ in top], scores=[round(s, 2) for s, _, _, _ in top],
                method="simplifier_alignment" if top and all(e for *_, e in top) else "overlap_with_simplifier_text",
                source_evidence=[q for _, _, j, _ in top for q in _evidence_for(atom_list, ids[j])],
                definitions=[d for _, _, j, _ in top for d in _definitions_for(simp[j])],
            ))
        return out

    for i, sent in enumerate(sentences):     # fallback: no simplified_atoms, compare with the atom claims
        stoks, scored = _tokens(sent), []
        for a in atom_list:
            ctoks = _tokens(a.get("claim", ""))
            if ctoks:
                score = len(ctoks & stoks) / len(ctoks)
                if score >= 0.5:
                    scored.append((score, a))
        scored.sort(key=lambda t: -t[0])
        top = scored[:top_k]
        out.append(Attribution(
            sentence_index=i, sentence=sent, atom_ids=[str(a.get("id")) for _, a in top],
            scores=[round(s, 2) for s, _ in top], method="overlap_with_atom_claims",
            source_evidence=[str(a["evidence"]) for _, a in top if a.get("evidence")], definitions=[]))
    return out


# ----------------------------------------------------------------------------
# Trace
# ----------------------------------------------------------------------------
def _as_dict(v: Any) -> Optional[dict]:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            d = json.loads(v)
            return d if isinstance(d, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _summarize(steps: list) -> dict:
    verdicts = [(i, _as_dict(s.output.get("verdict"))) for i, s in enumerate(steps) if "verdict" in s.output]
    last_verifier = max((i for i, _ in verdicts), default=-1)
    last_refiner = max((i for i, s in enumerate(steps) if s.agent == "Refiner"), default=-1)
    return {
        "verifier_passes": [{"iteration": steps[i].iteration,
                             "faithful": (v or {}).get("faithful"),
                             "n_unsupported": len((v or {}).get("unsupported_claims", [])),
                             "n_omissions": len((v or {}).get("omissions", []))} for i, v in verdicts],
        "refiner_passes": sum(1 for s in steps if s.agent == "Refiner"),
        # the loop is Verifier then Refiner, so the text the Refiner produced last is never checked again
        "final_draft_verified": bool(verdicts) and last_verifier > last_refiner,
    }


def build_trace(case_id: str, config: dict, steps: list, final_state: Optional[dict] = None) -> RunTrace:
    final_state = final_state or {}
    from_steps = {}
    for s in steps:
        from_steps.update(s.output)                     # later steps win
    extras = {k: _jsonable(final_state[k]) for k in EXTRA_KEYS if k in final_state}
    for k in EXTRA_KEYS:
        if k in from_steps:
            extras[k] = from_steps[k]

    atoms = from_steps.get("atoms", final_state.get("atoms"))
    text, source = None, "final"
    for key in ("final", "draft"):
        text = _text_of(from_steps.get(key, final_state.get(key)))
        if text:
            source = key
            break

    totals = {
        "latency_s": round(sum(s.latency_s or 0 for s in steps), 2),
        "input_tokens": sum(s.input_tokens or 0 for s in steps),
        "output_tokens": sum(s.output_tokens or 0 for s in steps),
        "cost_usd": round(sum(s.cost_usd for s in steps if s.cost_usd is not None), 6)
        if any(s.cost_usd is not None for s in steps) else None,   # None means unknown, not free
    }
    return RunTrace(
        run_id=f"{config.get('name', 'full')}-{case_id}-{uuid.uuid4().hex[:6]}", case_id=case_id, config=config,
        steps=steps, final={"text": text, "from": source},
        attributions=attribute_final_text(text or "", atoms, extras.get("simplified_atoms")),
        summary=_summarize(steps), totals=totals, extras=extras,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def write_trace(trace: RunTrace, folder) -> Path:
    problems = validate_trace(trace.to_dict())
    if problems:
        raise ValueError(f"trace is not well-formed: {problems}")
    path = Path(folder) / trace.config.get("name", "full") / f"{trace.case_id}.json"   # one folder per configuration
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def traces_to_rows(traces: list) -> list:
    """One flat row per step, ready for pandas.DataFrame(rows)."""
    rows = []
    for t in traces:
        for s in t["steps"]:
            rows.append({"run_id": t["run_id"], "case_id": t["case_id"], "config": t["config"].get("name"),
                         "model": t["config"].get("model"), "agent": s["agent"], "iteration": s["iteration"],
                         "latency_s": s.get("latency_s"), "input_tokens": s.get("input_tokens"),
                         "output_tokens": s.get("output_tokens"), "cost_usd": s.get("cost_usd"),
                         "error": s.get("error")})
    return rows
