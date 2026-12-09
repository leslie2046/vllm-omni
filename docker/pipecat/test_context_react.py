import ast
import json
import unittest
from pathlib import Path

tree=ast.parse(Path(__file__).with_name("server.py").read_text())
names={"context_config","estimate_tokens","history_turns","trim_history","react_messages","react_prompt","parse_react_action","budget_messages","classify_react_prefix"}
ns={"json":json,"uid":lambda p:p+"_test"}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),"server.py","exec"),ns)

class ContextReactTests(unittest.TestCase):
    def test_whole_turn(self):
        old=[{"role":"user","content":"x"*1000},{"role":"assistant","content":None,"tool_calls":[{"id":"1","function":{"name":"kb","arguments":"{}"}}]},{"role":"tool","tool_call_id":"1","content":"y"*500},{"role":"assistant","content":"answer"}]
        recent=[{"role":"user","content":"recent"},{"role":"assistant","content":"ok"}]
        active=[{"role":"user","content":"new"}]
        messages,dropped,cost=ns["budget_messages"]("system",old+recent,active,[],"fc",1024,128,20,False)
        self.assertEqual(dropped,1)
        self.assertEqual(messages[1:],recent+active)
        self.assertEqual(ns["trim_history"](old+recent,1),recent)
        self.assertEqual(ns["trim_history"](old,0),[])
    def test_active_never_truncated(self):
        with self.assertRaises(ValueError):
            ns["budget_messages"]("system",[],[{"role":"user","content":"x"*2000}],[],"fc",1024,128,20,False)
    def test_react_protocol(self):
        calls=ns["parse_react_action"]('Action: [{"name":"kb","arguments":{"query":"南京"}}]',{"kb"})
        self.assertEqual(calls[0]["function"]["name"],"kb")
        for raw in ('Action: []','Action: [{"name":"bad","arguments":{}}]','Action: [{"name":"kb","arguments":[]}]','Thought: hi'):
            with self.assertRaises(ValueError):ns["parse_react_action"](raw,{"kb"})
        msgs=ns["react_messages"]([{"role":"assistant","content":None,"tool_calls":list(calls.values())},{"role":"tool","tool_call_id":"call_test","content":"result"}])
        self.assertTrue(msgs[0]["content"].startswith("Action:"))
        self.assertTrue(msgs[1]["content"].startswith("Observation:"))
        self.assertNotIn("tool_calls",msgs[0])
    def test_stream_prefix(self):
        fn=ns["classify_react_prefix"]
        self.assertEqual(fn("你好"),("final","你好"))
        self.assertEqual(fn("Hello"),("final","Hello"))
        self.assertEqual(fn("Act"),(None,""))
        self.assertEqual(fn("Action: ["),("action","Action: ["))
        self.assertEqual(fn("Action： ["),("action","Action: ["))
        self.assertEqual(fn("Final: 你好"),("final","你好"))
        self.assertEqual(fn("A",final=True),("final","A"))
        with self.assertRaises(ValueError):fn("Thought: private")
    def test_config(self):
        self.assertEqual(ns["context_config"]({},{}),("fc",32768,20,2048))
        with self.assertRaises(ValueError):ns["context_config"]({"cascade_output_reserve":128},{"max_tokens":1024})

if __name__=="__main__":unittest.main()
