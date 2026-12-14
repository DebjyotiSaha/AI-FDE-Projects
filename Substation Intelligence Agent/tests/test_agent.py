"""The LangGraph agent with a scripted fake LLM: tool loop, evidence ids, checks, cache, follow-ups, budget."""
import json

from langchain_core.messages import AIMessage

from predist.agent import MAX_TOOL_ROUNDS, SubstationAgent, is_follow_up, llm_view
from predist.cache import AnswerCache

USAGE = {"input_tokens": 1500, "output_tokens": 80, "total_tokens": 1580, "input_token_details": {"cache_read": 1024}}


class ScriptedLLM:
    """Replays a list of replies; a callable reply receives the messages (to read tool results)."""

    def __init__(self, script):
        self.script, self.calls = script, 0

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        reply = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return reply(messages) if callable(reply) else reply


def tool_call(name, args, call_id="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}], usage_metadata=USAGE)


def answer_from_last_tool(template):
    def reply(messages):
        env = json.loads(messages[-1].content)
        return AIMessage(content=template(env), usage_metadata=USAGE)
    return reply


def leakage_agent(cache=None):
    llm = ScriptedLLM([
        tool_call("get_fault_history", {"problem": "leakage"}),
        answer_from_last_tool(lambda e: f"{e['result']['count']} leakage faults were reported [{e['evidence_id']}].\n\n"
                                        f"[chart:{e['evidence_id']}]"),
    ])
    from predist.toolbox import LocalToolbox
    return SubstationAgent(LocalToolbox(), llm=llm, cache=cache), llm


def test_tool_loop_citations_and_verification():
    agent, llm = leakage_agent()
    out = agent.ask("How many leakage faults were reported?")
    assert out["answer"].startswith("12 leakage faults were reported [T1]")
    assert out["verification"]["status"] == "verified"
    assert out["tool_calls"] == [{"id": "T1", "tool": "get_fault_history", "arguments": out["tool_calls"][0]["arguments"],
                                  "ok": True}]
    assert out["evidence"][0]["chart"]["type"] == "bar"             # the app gets the chart ...
    assert out["usage"]["llm_calls"] == 2 and out["usage"]["cost_usd"] > 0
    assert "Leakage" in json.dumps(out["evidence"][0]["result"])


def test_llm_sees_no_chart_data_only_that_a_chart_exists():
    env = {"tool": "x", "ok": True, "result": {"n": 1}, "chart": {"title": "Causes", "values": [1, 2, 3]}}
    seen = json.loads(llm_view(env, "T4"))
    assert "chart" not in seen and seen["chart_available"] == "Causes" and seen["evidence_id"] == "T4"


def test_repeated_question_is_served_from_cache_without_llm_calls(fake_embed):
    agent, llm = leakage_agent(cache=AnswerCache(embed=fake_embed))
    agent.ask("How many leakage faults were reported?")
    calls_before = llm.calls
    again = agent.ask("how many leakage faults were reported")
    assert again["cache"]["hit"] == "exact" and llm.calls == calls_before
    assert again["usage"]["cost_usd"] == 0 and again["answer"].startswith("12 leakage")


def test_follow_up_continues_evidence_ids_and_skips_the_cache(fake_embed):
    agent, llm = leakage_agent(cache=AnswerCache(embed=fake_embed))
    first = agent.ask("How many leakage faults were reported?")
    llm.calls = 0                                                   # replay the script for the second question
    history = [{"question": first["question"], "answer": first["answer"], "evidence": first["evidence"]}]
    second = agent.ask("And again?", history=history, start_id=first["new_evidence_count"])
    assert second["follow_up"] is True
    assert second["cache"].get("skipped") == "follow-up"
    assert [t["id"] for t in second["tool_calls"]] == ["T2"]


def test_is_follow_up():
    assert is_follow_up("And M1-22?") and is_follow_up("What about noise?") and is_follow_up("Show it as a chart")
    assert not is_follow_up("How many substations are in the dataset?")


def test_tool_error_is_passed_to_the_llm_not_raised():
    from predist.toolbox import LocalToolbox
    llm = ScriptedLLM([tool_call("get_substation_info", {"manufacturer": 1, "substation_id": 99}),
                       answer_from_last_tool(lambda e: f"Substation M1-99 does not exist: {e['error']} [{e['evidence_id']}].")])
    out = SubstationAgent(LocalToolbox(), llm=llm).ask("What about M1-99?")
    assert out["tool_calls"][0]["ok"] is False
    assert "does not exist" in out["answer"] and out["verification"]["status"] != "unverified"


def test_tool_budget_forces_a_final_answer():
    from predist.toolbox import LocalToolbox
    # a NEW message each round: LangGraph merges messages that are the same object
    loops = [lambda m, i=i: tool_call("get_fault_record", {"record_id": "m1_e47"}, f"c{i}") for i in range(MAX_TOOL_ROUNDS)]
    llm = ScriptedLLM(loops + [AIMessage(content="Stopped after the tool budget.", usage_metadata=USAGE)])
    out = SubstationAgent(LocalToolbox(), llm=llm).ask("Keep calling tools")
    assert len(out["tool_calls"]) == MAX_TOOL_ROUNDS
    assert out["answer"] == "Stopped after the tool budget."


def test_out_of_scope_question_uses_no_tools():
    from predist.toolbox import LocalToolbox
    llm = ScriptedLLM([AIMessage(content="I can only answer questions about the PreDist substations.", usage_metadata=USAGE)])
    out = SubstationAgent(LocalToolbox(), llm=llm).ask("What will the weather be tomorrow?")
    assert out["tool_calls"] == [] and out["verification"]["status"] == "no factual claims"
