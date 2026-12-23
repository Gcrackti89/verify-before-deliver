"""Import smoke test for serve.py tool definitions.

Run with the harness dependencies installed:
  python3 -m unittest discover -s tests
Skips itself when openai/websockets are not installed.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MODEL_NAME", "claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "local-test-dummy")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")

try:
  import serve
except ImportError as exc:  # dependencies not installed in this env
  serve = None
  IMPORT_ERROR = exc


@unittest.skipIf(serve is None, "harness dependencies not installed")
class ServeImportTest(unittest.TestCase):
  def test_tool_definitions(self):
    names = [t["function"]["name"] for t in serve.TOOLS + serve.MCP_TOOLS]
    self.assertEqual(
        names,
        ["bash", "read_file", "write_file", "mcp_find", "mcp_call"],
    )

  def test_mcp_call_params(self):
    mcp_call = serve.MCP_TOOLS[1]["function"]
    self.assertEqual(
        sorted(mcp_call["parameters"]["properties"]),
        ["arguments", "tool_name"],
    )


if __name__ == "__main__":
  unittest.main()
