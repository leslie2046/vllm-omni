import ast
import json
import unittest
from pathlib import Path

tree = ast.parse(Path(__file__).with_name("server.py").read_text())
ns = {"json": json}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="direct_tool_answer"],type_ignores=[]),"server.py","exec"),ns)

class DirectAnswerTests(unittest.TestCase):
    def test_explicit_success_only(self):
        fn=ns["direct_tool_answer"]
        calls=[{"id":"1","function":{"name":"kb"}}]
        data={"1":json.dumps({"ok":True,"text":"Answer"})}
        self.assertEqual(fn(calls,data,{"kb"}),"Answer")
        self.assertIsNone(fn(calls,data,set()))
        self.assertIsNone(fn(calls*2,data,{"kb"}))
        for bad in ({"ok":False,"text":"error"},{"ok":True,"text":""},{"ok":True,"text":"x","timed_out":True},{"ok":True,"structured":{}},None):
            self.assertIsNone(fn(calls,{"1":json.dumps(bad)},{"kb"}))
        self.assertIsNone(fn(calls,{"1":"bad json"},{"kb"}))

if __name__=="__main__":
    unittest.main()
