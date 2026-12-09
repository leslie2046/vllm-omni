import ast
import re
import unittest
from pathlib import Path
from urllib.parse import urlsplit
import httpx

nodes = ast.parse(Path(__file__).with_name("server.py").read_text()).body
ns = dict(urlsplit=urlsplit,httpx=httpx,re=re)
exec(compile(ast.Module(body=[n for n in nodes if isinstance(n,ast.FunctionDef) and n.name in ("mcp_origin","mcp_target","mcp_headers")],type_ignores=[]),"server.py","exec"),ns)

class RelayTests(unittest.TestCase):
    def test_target(self):
        f=ns["mcp_target"]
        self.assertEqual(str(f("https://example.com/mcp?a=b","https://example.com")),"https://example.com/mcp?a=b")
        for url in ("http://example.com/mcp","https://evil.example/mcp","https://example.com@evil.example/mcp","https://127.0.0.1/mcp","https://example.com:8443/mcp"):
            with self.assertRaises(ValueError):
                f(url,"https://example.com")
    def test_headers(self):
        f=ns["mcp_headers"]
        self.assertEqual(f({"Authorization":"Bearer x"}),{"Authorization":"Bearer x"})
        for name in ("Host","Cookie","X-Omni-Mcp-Key","Proxy-Authorization","X-Forwarded-For"):
            with self.assertRaises(ValueError): f({name:"x"})

if __name__=="__main__":
    unittest.main()
