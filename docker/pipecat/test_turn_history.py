"""CPU-only turn lifecycle tests; no GPU or Pipecat imports."""
import ast
import json
import unittest
from pathlib import Path

tree = ast.parse(Path(__file__).with_name("server.py").read_text())
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("interrupted_history", "redact_debug")]
session = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Session")
methods = [n for n in session.body if isinstance(n, ast.FunctionDef) and n.name in ("begin_turn", "settle_turn", "confirm_playback")]
session.body = methods
ns = {"json": json}
exec(compile(ast.Module(body=functions+[session], type_ignores=[]), "server.py", "exec"), ns)

class HistoryTests(unittest.TestCase):
    def session(self, audio=True):
        s = ns["Session"]()
        s.history = []
        s.turn = []
        s.settings = {"audio": audio}
        s.audio_pending_ms = s.played_ms = 0
        s.debug_llm = lambda *a, **k: None
        s.begin_turn("oil")
        return s

    def test_failure_rollback(self):
        s = self.session()
        s.turn.append({"role":"assistant","tool_calls":[{"id":"1"}]})
        s.turn.append({"role":"tool","tool_call_id":"1","content":"oil result"})
        s.settle_turn("failed")
        s.begin_turn("weather")
        self.assertEqual(s.history, [])
        self.assertEqual(s.turn, [{"role":"user","content":"weather"}])

    def test_unheard_audio_discard(self):
        s = self.session()
        s.turn_visible = s.round_text = "oil result"
        s.round_complete = s.turn_final = True
        s.audio_pending_ms = 1000
        s.played_ms = 300
        s.confirm_playback()
        s.settle_turn("cancelled")
        self.assertEqual(s.history, [])

    def test_full_audio_commit(self):
        s = self.session()
        s.turn.append({"role":"assistant","content":"oil result"})
        s.round_text = "oil result"
        s.round_complete = s.turn_final = True
        s.audio_pending_ms = s.played_ms = 1000
        s.confirm_playback()
        self.assertEqual([m["role"] for m in s.history], ["user","assistant"])
        self.assertEqual(s.turn, [])

    def test_text_partial(self):
        s = self.session(False)
        s.turn_confirmed = "partial answer"
        s.settle_turn("cancelled")
        self.assertEqual([m["role"] for m in s.history], ["user","assistant"])
        self.assertIn("partial answer", s.history[-1]["content"])

    def test_tool_round_not_committed_until_final(self):
        s = self.session()
        s.turn.append({"role":"assistant","content":"checking","tool_calls":[{"id":"1"}]})
        s.round_text = "checking"
        s.round_complete = True
        s.audio_pending_ms = s.played_ms = 200
        s.confirm_playback()
        self.assertEqual(s.history, [])
        s.turn.append({"role":"tool","tool_call_id":"1","content":"result"})
        s.settle_turn("cancelled")
        self.assertEqual([m["role"] for m in s.history], ["user","assistant"])
        self.assertNotIn("tool_calls", s.history[-1])

    def test_redact(self):
        self.assertNotIn("secret123", ns["redact_debug"]({"content":"secret123"}, ["secret123"]))

if __name__ == "__main__":
    unittest.main()
