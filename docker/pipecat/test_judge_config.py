import ast
import unittest
from pathlib import Path

nodes = ast.parse(Path(__file__).with_name("server.py").read_text()).body
ns = {}
exec(compile(ast.Module(body=[n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "judge_context"], type_ignores=[]), "server.py", "exec"), ns)

class JudgeTests(unittest.TestCase):
    def test_context(self):
        u = {"role":"user","content":"old"}
        a = {"role":"assistant","content":"answer"}
        history = [u, {"role":"assistant","tool_calls":[{}]}, {"role":"tool","content":"result"}, a]
        turn = [{"role":"user","content":"new"}]
        fn = ns["judge_context"]
        self.assertEqual(fn(history, turn, "speaking", "none"), [])
        self.assertEqual(fn(history, turn, "speaking", "last"), [u,a])
        self.assertEqual(fn(history, turn, "speaking", "active"), [turn[0], {"role":"assistant","content":"speaking"}])

if __name__ == "__main__":
    unittest.main()
