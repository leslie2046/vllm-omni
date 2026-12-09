"""CPU-only regression tests for main LLM sampling parameter validation."""
import ast
import unittest
from pathlib import Path

nodes = ast.parse(Path(__file__).with_name("server.py").read_text()).body
names = {"LLM_STANDARD_PARAMS", "LLM_VLLM_PARAMS"}
selected = [n for n in nodes if
    (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))
    or (isinstance(n, ast.FunctionDef) and n.name == "resolve_llm_sampling")]
ns = {"C": {"llm": {"temperature": 0.7, "top_p": 0.8, "max_tokens": 1024, "enable_thinking": False}}}
exec(compile(ast.Module(body=selected, type_ignores=[]), "server.py", "exec"), ns)
resolve = ns["resolve_llm_sampling"]

class SamplingTests(unittest.TestCase):
    def test_legacy(self):
        self.assertEqual(resolve({}, {}, True), {"temperature": 0.7, "top_p": 0.8, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False}})
    def test_explicit_empty(self):
        self.assertEqual(resolve({}, {"cascade_llm_params": {}}, True), {})
    def test_vllm(self):
        self.assertEqual(resolve({}, {"cascade_llm_params": {"top_k": 20, "enable_thinking": False}}, True), {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}})
    def test_standard(self):
        self.assertEqual(resolve({}, {"cascade_llm_params": {"max_tokens": 2048, "reasoning_effort": "low"}}, False), {"max_tokens": 2048, "reasoning_effort": "low"})
    def test_invalid(self):
        for p in [{"max_tokens": 4097}, {"top_p": -1}, {"temperature": True}, {"model": "override"}, {"top_k": 0}, {"max_tokens": 1.5}]:
            with self.assertRaises(ValueError):
                resolve({}, {"cascade_llm_params": p}, True)
        with self.assertRaises(ValueError):
            resolve({}, {"cascade_llm_params": {"top_k": 20}}, False)

if __name__ == "__main__":
    unittest.main()
