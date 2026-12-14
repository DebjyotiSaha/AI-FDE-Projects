"""The MCP server: starts as a separate process and returns the same results as calling the tools directly."""
import pytest


@pytest.fixture(scope="module")
def mcp_toolbox():
    from predist.toolbox import MCPToolbox
    tb = MCPToolbox(timeout_s=120)
    yield tb
    tb.close()


def test_server_lists_all_tools(mcp_toolbox, toolbox):
    assert {s["name"] for s in mcp_toolbox.specs} == {s["name"] for s in toolbox.specs}


def test_result_over_mcp_equals_direct_call(mcp_toolbox, toolbox):
    args = {"problem": "noise"}
    via_mcp, direct = mcp_toolbox.call("get_fault_history", args), toolbox.call("get_fault_history", args)
    assert via_mcp["result"] == direct["result"] and via_mcp["chart"] == direct["chart"]


def test_errors_cross_the_protocol_as_envelopes(mcp_toolbox):
    env = mcp_toolbox.call("get_fault_record", {"record_id": "m9_e1"})
    assert env["ok"] is False and env["hint"]
