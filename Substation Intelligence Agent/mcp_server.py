"""PreDist MCP server: exposes the tools in src/predist/tools.py over the Model Context Protocol (stdio).

Run it directly (an MCP client normally starts it for you):
    python mcp_server.py

Each tool returns one JSON text: the envelope {"tool", "ok", "result" | "error", "source", "chart"?}.
The logic lives in src/predist/tools.py - this file only publishes it, so the notebooks, the server and the app
all run the same code.

Never print() in this file: over stdio, standard output IS the protocol channel. Log to stderr instead.
"""
import inspect
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

try:                                            # pip install mcp
    from mcp.server.mcpserver import MCPServer  # mcp 2.x
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer   # mcp 1.x (same API for what we use)

from predist.tools import TOOLS

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("predist-mcp")

mcp = MCPServer("predist")


def _publish(fn):
    """Register one tool with its own name, docstring and argument schema; the reply is the JSON envelope."""
    def handler(**kwargs) -> str:
        out = fn(**kwargs)
        log.info("%s ok=%s cached=%s", fn.__name__, out["ok"], out["source"].get("cached"))
        return json.dumps(out, ensure_ascii=False)

    handler.__name__ = fn.__name__
    handler.__doc__ = fn.__doc__
    handler.__signature__ = inspect.signature(fn).replace(return_annotation=str)
    mcp.add_tool(handler, name=fn.__name__, description=inspect.cleandoc(fn.__doc__))


for _fn in TOOLS.values():
    _publish(_fn)

if __name__ == "__main__":
    log.info("serving %d tools: %s", len(TOOLS), ", ".join(TOOLS))
    mcp.run()          # stdio transport
