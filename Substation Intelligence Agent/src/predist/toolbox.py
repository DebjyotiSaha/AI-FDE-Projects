"""How the agent reaches the tools (designed in notebook 08).

Both classes offer the same two things, so the agent does not care which one it gets:
    .specs                    [{"name", "description", "parameters": JSON schema}, ...]
    .call(name, arguments)    -> the tool envelope {"tool", "ok", "result"/"error", "source", "chart"?}

* MCPToolbox   - starts mcp_server.py and talks MCP to it (the real set-up; the app uses this).
* LocalToolbox - calls src/predist/tools.py in the same process (fast; for tests and debugging).

MCP clients are async. MCPToolbox keeps ONE session open in a background thread with its own event loop and
offers a plain blocking .call(), so it works the same in Jupyter, scripts and Streamlit.
"""
import asyncio
import inspect
import json
import sys
import tempfile
import threading
from pathlib import Path

import pydantic

from .data import ROOT


class LocalToolbox:
    def __init__(self):
        from . import tools as T
        self._tools = T.TOOLS
        self.specs = [{"name": name, "description": inspect.cleandoc(fn.__doc__),
                       "parameters": _schema_from_signature(name, fn)} for name, fn in T.TOOLS.items()]

    def call(self, name: str, arguments: dict) -> dict:
        if name not in self._tools:
            return {"tool": name, "ok": False, "error": f"unknown tool {name!r}",
                    "hint": f"available tools: {list(self._tools)}", "source": {"tool": name}}
        return self._tools[name](**arguments)

    def close(self):
        pass


def _schema_from_signature(name, fn) -> dict:
    fields = {p: (prm.annotation, ... if prm.default is inspect.Parameter.empty else prm.default)
              for p, prm in inspect.signature(fn).parameters.items()}
    schema = pydantic.create_model(f"{name}_arguments", **fields).model_json_schema()
    schema.pop("title", None)
    return schema


class MCPToolbox:
    """A persistent MCP client session to mcp_server.py, usable from synchronous code."""

    def __init__(self, server_script: Path = ROOT / "mcp_server.py", timeout_s: float = 120):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        self._ClientSession, self._stdio_client = ClientSession, stdio_client
        self._params = StdioServerParameters(command=sys.executable, args=[str(server_script)])
        self.timeout_s = timeout_s
        self.errlog = tempfile.TemporaryFile("w+", encoding="utf-8")   # server's stderr (start-up errors, logs)
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop = None
        self._session = None
        self._error = None
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._main = asyncio.run_coroutine_threadsafe(self._run(), self._loop)
        if not self._ready.wait(timeout_s) or self._error:
            self.close()
            raise RuntimeError(f"MCP server did not start: {self._error!r}\nserver log:\n{self.server_log()}")
        listed = self._submit(self._session.list_tools())
        self.specs = [{"name": t.name, "description": t.description,
                       "parameters": getattr(t, "input_schema", None) or getattr(t, "inputSchema")}
                      for t in listed.tools]

    async def _run(self):
        self._stop = asyncio.Event()
        try:
            async with self._stdio_client(self._params, errlog=self.errlog) as (read, write):
                async with self._ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._ready.set()
                    await self._stop.wait()            # keep the session open until close()
        except BaseException as err:                    # noqa: BLE001 - report any start-up failure
            self._error = err
            self._ready.set()

    def _submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(self.timeout_s)

    def call(self, name: str, arguments: dict) -> dict:
        res = self._submit(self._session.call_tool(name, arguments))
        text = "".join(getattr(c, "text", "") for c in res.content)
        try:
            return json.loads(text)
        except json.JSONDecodeError:                    # MCP-level error (e.g. schema validation) -> plain text
            return {"tool": name, "ok": False, "error": text[:500], "hint": "check the argument names and types",
                    "source": {"tool": name, "arguments": arguments}}

    def server_log(self, last: int = 20) -> str:
        self.errlog.seek(0)
        return "".join(self.errlog.readlines()[-last:])

    def close(self):
        if self._stop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._main.result(10)
            except Exception:                           # noqa: BLE001 - closing anyway
                pass
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
