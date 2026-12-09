"""CPU-only sentence increment regression tests (no model imports)."""
import ast
import unittest
from pathlib import Path

source = Path(__file__).with_name("server.py").read_text()
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "take_sentences")
namespace = {}
exec(compile(ast.Module(body=[node], type_ignores=[]), "server.py", "exec"), namespace)
take_sentences = namespace["take_sentences"]

class SentenceTests(unittest.TestCase):
    def test_streaming(self):
        pending = ""
        chunks = []
        text = "你好，今天很开心。你呢？再见"
        for token in text:
            new, pending = take_sentences(pending + token)
            chunks.extend(new)
        self.assertEqual(chunks, ["你好，今天很开心。", "你呢？"])
        new, pending = take_sentences(pending, final=True)
        self.assertEqual(new, ["再见"])
        self.assertEqual(pending, "")
        self.assertEqual("".join(chunks + new), text)

    def test_decimal(self):
        self.assertEqual(take_sentences("价格3.14元。"), (["价格3.14元。"], ""))
        self.assertEqual(take_sentences("Hello."), ([], "Hello."))
        self.assertEqual(take_sentences("Hello. Next"), (["Hello."], " Next"))

    def test_preserve_text(self):
        text = " 你好！\n接下来，继续说"
        chunks, rest = take_sentences(text, final=True)
        self.assertEqual("".join(chunks), text)
        self.assertEqual(rest, "")

if __name__ == "__main__":
    unittest.main()
