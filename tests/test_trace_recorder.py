"""Tests for the trace recorder and the frozen id list. No API keys, no network, no ADK needed.

    python -m unittest tests.test_trace_recorder
"""
import csv
import functools
import hashlib
import http.server
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))

import make_gold_ids as mg          # noqa: E402
import trace_recorder as tr         # noqa: E402


# ---------------------------------------------------------------- trace recorder
def event(author, delta=None, text=None, partial=False):
    return types.SimpleNamespace(
        author=author, partial=partial,
        content=types.SimpleNamespace(parts=[types.SimpleNamespace(text=text)]) if text else None,
        actions=types.SimpleNamespace(state_delta=delta or {}), usage_metadata=None, error_message=None)


ATOMS = {"atoms": [
    {"id": "A1", "claim": "CT shows a 4 mm stone", "evidence": "4 mm stone"},
    {"id": "A2", "claim": "The stone is in the left ureter", "evidence": "left ureter"}]}
SIMPLIFIED = [
    {"source_text": "CT shows a 4 mm stone", "type": "test_result", "plain_text": "Your scan shows a 4 mm stone.",
     "definitions": {"ureter": [{"title": "Ureter", "url": "u", "similarity": 0.9}]}},
    {"source_text": "The stone is in the left ureter", "type": "condition", "plain_text": "It is in the tube from your left kidney.",
     "definitions": {}}]
VERDICT_BAD = {"faithful": False, "unsupported_claims": ["x"], "omissions": [], "reading_level_ok": True}
VERDICT_OK = {"faithful": True, "unsupported_claims": [], "omissions": [], "reading_level_ok": True}


def pipeline_events():
    return [
        (1.0, event("Extractor", {"atoms": ATOMS})),
        (2.0, event("Simplifier", {"draft": "d1"}, text="partial text", partial=True)),
        (3.0, event("Simplifier", {"draft": "Your scan shows a 4 mm stone. It is in the tube from your left kidney.",
                                   "atoms": {"copy": "of the reshaped atoms"}})),
        (4.0, event("Verifier", {"verdict": VERDICT_BAD})),
        (5.0, event("Refiner", {"draft": "refined 1"})),
        (6.0, event("Verifier", {"verdict": VERDICT_OK})),
        (7.0, event("Refiner", {"draft": "refined 2"})),
        (8.0, event("Readability", {"final": "Your scan shows a 4 mm stone. It is in the tube from your left kidney."})),
    ]


class EventsToSteps(unittest.TestCase):
    def setUp(self):
        self.steps = tr.events_to_steps(pipeline_events(), start_time=0.0)

    def test_partial_events_are_skipped_and_order_is_kept(self):
        self.assertEqual([(s.agent, s.iteration) for s in self.steps],
                         [("Extractor", 1), ("Simplifier", 1), ("Verifier", 1), ("Refiner", 1),
                          ("Verifier", 2), ("Refiner", 2), ("Readability", 1)])

    def test_every_pass_of_the_loop_is_kept(self):
        verdicts = [s.output["verdict"]["faithful"] for s in self.steps if s.agent == "Verifier"]
        self.assertEqual(verdicts, [False, True])

    def test_simplifier_atoms_copy_is_not_recorded(self):
        simplifier = next(s for s in self.steps if s.agent == "Simplifier")
        self.assertNotIn("atoms", simplifier.output)
        self.assertIn("draft", simplifier.output)

    def test_latency_is_time_since_previous_event(self):
        self.assertEqual([s.latency_s for s in self.steps][:3], [1.0, 2.0, 1.0])


class BuildTrace(unittest.TestCase):
    def make(self, steps=None, state=None):
        steps = steps or tr.events_to_steps(pipeline_events(), 0.0)
        state = state or {"simplified_atoms": SIMPLIFIED, "readability_passed": True}
        return tr.build_trace("1", {"name": "full", "model": "m"}, steps, final_state=state).to_dict()

    def test_trace_is_well_formed_and_serializable(self):
        self.assertEqual(tr.validate_trace(self.make()), [])

    def test_final_text_comes_from_the_readability_output(self):
        self.assertEqual(self.make()["final"]["from"], "final")

    def test_loop_ending_on_a_refiner_is_flagged_as_not_reverified(self):
        self.assertFalse(self.make()["summary"]["final_draft_verified"])

    def test_verifier_last_means_verified(self):
        steps = tr.events_to_steps(pipeline_events()[:6], 0.0)       # ends on the second Verifier
        self.assertTrue(self.make(steps)["summary"]["final_draft_verified"])

    def test_sentences_link_to_atoms_with_evidence_and_definitions(self):
        attributions = self.make()["attributions"]
        self.assertEqual(attributions[0]["atom_ids"][0], "A1")
        self.assertEqual(attributions[0]["source_evidence"][0], "4 mm stone")
        self.assertEqual(attributions[0]["definitions"][0]["title"], "Ureter")
        self.assertEqual(attributions[1]["atom_ids"][0], "A2")

    def test_callback_state_is_taken_from_final_session_state(self):
        self.assertIn("simplified_atoms", self.make()["extras"])

    def test_dict_shaped_final_is_handled(self):
        events = pipeline_events()[:-1] + [(8.0, event("Readability", {"final": {"final_text": "Plain text. Done."}}))]
        self.assertEqual(self.make(tr.events_to_steps(events, 0.0))["final"]["text"], "Plain text. Done.")

    def test_cost_is_none_when_prices_unknown(self):
        self.assertIsNone(self.make()["totals"]["cost_usd"])

    def test_write_trace_uses_one_folder_per_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = tr.build_trace("7", {"name": "no_refiner"}, tr.events_to_steps(pipeline_events(), 0.0),
                                   final_state={"simplified_atoms": SIMPLIFIED})
            path = tr.write_trace(trace, tmp)
            self.assertEqual(path, Path(tmp) / "no_refiner" / "7.json")
            self.assertEqual(json.loads(path.read_text())["case_id"], "7")

    def test_broken_trace_is_rejected(self):
        self.assertTrue(tr.validate_trace({"run_id": "x"}))


# ---------------------------------------------------------------- frozen id list
def make_csv(path, n=120):
    rows = [{"description": f"d{i}", "medical_specialty": " Urology" if i % 2 == 0 else " Cardiology",
             "sample_name": f"s{i}", "transcription": f"Report {i} text. " * 40, "keywords": ""} for i in range(n)]
    rows[2]["transcription"] = ""                                # blank report
    rows[4]["transcription"] = rows[6]["transcription"]          # duplicate report
    rows[8]["transcription"] = "far too short"                   # outside the 80-900 word window
    rows[10]["transcription"] = "long report. " * 600            # outside the window the other way
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return Path(path)


class PickIds(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv = make_csv(Path(self.tmp.name) / "mts.csv")
        self.rows = mg.read_rows(self.csv.read_bytes())

    def tearDown(self):
        self.tmp.cleanup()

    def test_random_sample_is_urology_only_and_repeatable(self):
        a = mg.pick_ids(self.rows, 20, 3, seed=42)
        b = mg.pick_ids(self.rows, 20, 3, seed=42)
        c = mg.pick_ids(self.rows, 20, 3, seed=1)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a[0]), 20)
        self.assertEqual(len(a[1]), 3)
        self.assertFalse(set(a[0]) & set(a[1]))                      # dev and gold do not overlap
        self.assertTrue(all(mg.is_urology(self.rows[i]) for i in a[0] + a[1]))

    def test_blank_duplicate_and_out_of_window_reports_are_left_out(self):
        picked = set(sum(mg.pick_ids(self.rows, 50, 0), []))
        self.assertFalse({2, 6, 8, 10} & picked)     # blank, duplicate of 4, too short, too long

    def test_asking_for_more_than_exists_stops(self):
        with self.assertRaises(SystemExit):
            mg.pick_ids(self.rows, 500, 0)


class FrozenList(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.csv = make_csv(self.dir / "mts.csv")
        self.ids = self.dir / "ids.json"

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *args):
        argv = ["make_gold_ids.py", "--out", str(self.ids), "--csv", str(self.csv), *args]
        with mock.patch.object(sys, "argv", argv):
            try:
                mg.main()
                return 0
            except SystemExit as e:
                return e.code if isinstance(e.code, int) else 1

    def test_saved_list_has_ids_and_a_fingerprint_but_no_report_text(self):
        self.assertEqual(self.run_main("--n", "10", "--n-dev", "2"), 0)
        spec = json.loads(self.ids.read_text())
        self.assertEqual((len(spec["ids"]), len(spec["dev_ids"])), (10, 2))
        self.assertEqual(spec["csv_sha256"], hashlib.sha256(self.csv.read_bytes()).hexdigest())
        self.assertNotIn("Report", self.ids.read_text())

    def test_the_frozen_list_cannot_be_redrawn_without_force(self):
        self.run_main("--n", "10")
        before = self.ids.read_text()
        self.assertNotEqual(self.run_main("--n", "10", "--seed", "7"), 0)
        self.assertEqual(self.ids.read_text(), before)
        self.assertEqual(self.run_main("--n", "10", "--seed", "7", "--force"), 0)
        self.assertNotEqual(self.ids.read_text(), before)

    def test_cases_load_with_text_and_dev_reports_only_when_asked(self):
        self.run_main("--n", "10", "--n-dev", "2")
        gold = mg.load_gold_cases(self.ids, self.csv)
        self.assertEqual(len(gold), 10)
        self.assertTrue(all(c["split"] == "gold" and "Report" in c["source_text"] for c in gold))
        self.assertEqual(len(mg.load_gold_cases(self.ids, self.csv, include_dev=True)), 12)

    def test_check_passes_on_the_same_csv_and_fails_on_a_different_one(self):
        self.run_main("--n", "10")
        self.assertEqual(self.run_main("--check"), 0)
        with open(self.csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[0]["transcription"] += " An extra sentence."
        with open(self.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        self.assertNotEqual(self.run_main("--check"), 0)
        self.assertEqual(len(mg.load_gold_cases(self.ids, self.csv, allow_different_csv=True)), 10)

    def test_ids_that_are_not_urology_or_missing_or_empty_stop(self):
        sha = hashlib.sha256(self.csv.read_bytes()).hexdigest()
        for bad in ([0, 1], [0, 5000], [0, 2]):      # row 1 is Cardiology, 5000 is not in the CSV, row 2 has no text
            self.ids.write_text(json.dumps({"ids": bad, "csv_sha256": sha}))
            with self.assertRaises(SystemExit):
                mg.load_gold_cases(self.ids, self.csv)

    def test_a_missing_id_list_stops_with_the_command_to_make_it(self):
        with self.assertRaises(SystemExit) as stop:
            mg.load_gold_cases(self.dir / "nope.json", self.csv)
        self.assertIn("make_gold_ids.py", str(stop.exception))


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class Download(unittest.TestCase):
    def test_csv_is_downloaded_when_missing_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            served = Path(tmp) / "served"
            served.mkdir()
            (served / "mts.csv").write_text("description,medical_specialty,sample_name,transcription,keywords\nd, Urology,s,text,k\n")
            (served / "bad.csv").write_text("a,b\n1,2\n")
            server = http.server.HTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(served)))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                dest = Path(tmp) / "data" / "mtsamples.csv"
                self.assertIn(b"transcription", mg.get_csv_bytes(dest, url=f"{base}/mts.csv"))
                self.assertTrue(dest.exists())
                dest.write_text("my own copy")
                self.assertEqual(mg.get_csv_bytes(dest, url=f"{base}/mts.csv"), b"my own copy")   # left alone
                with self.assertRaises(SystemExit):                      # not an MTSamples file
                    mg.get_csv_bytes(Path(tmp) / "x.csv", url=f"{base}/bad.csv")
                with self.assertRaises(SystemExit):                      # dead link (404)
                    mg.get_csv_bytes(Path(tmp) / "y.csv", url=f"{base}/missing.csv")
                self.assertFalse((Path(tmp) / "x.csv").exists() or (Path(tmp) / "y.csv").exists())
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
