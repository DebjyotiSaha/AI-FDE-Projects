"""The LangGraph agent (designed in notebook 08).

    question ─► check_cache ──hit──────────────────────────────────────────────► END
                    │ miss
                    ▼
                  agent (LLM) ──tool calls──► tools (MCP) ──► agent ... (at most MAX_TOOL_ROUNDS)
                    │ final answer
                    ▼
                  verify (grounding check) ─► store (cache, if verified) ─► END

* The LLM only sees tool results WITHOUT charts (fewer tokens); the app gets the charts from `evidence`.
* Each tool result gets an evidence id (T1, T2, ...) that the answer cites; fault records are cited by record_id.
* Every LLM call's tokens and cost are recorded.
"""
import json
import re
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .grounding import check_answer

DEFAULT_MODEL = "gpt-4o-mini"
MAX_TOOL_ROUNDS = 4
MAX_TOOL_CHARS = 12000          # a tool result longer than this is cut before it reaches the LLM

# USD per 1M tokens - check https://openai.com/api/pricing when you publish numbers; prices change.
PRICES = {
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "text-embedding-3-small": {"input": 0.02},
}

SYSTEM_PROMPT = """You are the PreDist Substation Assistant. You answer questions about the PreDist dataset: \
93 district-heating substations from two manufacturers (M1 and M2), historical 10-minute measurements \
(2012-2020), 73 recorded faults with their causes and fixes, and an anomaly detector built on that data.

Substation names: "M1-21" means manufacturer 1, substation 21.

Rules:
1. Facts only from tools. Every number, date, substation and fault record in your answer must come from a tool \
result in this conversation. Never estimate or invent values. If no tool can provide something, say so. If the \
user asks for a detail the tool result does not contain (e.g. a technician's name, a repair duration, a cost), \
look the item up first (e.g. get_fault_record), then say plainly which details are not recorded and give the ones \
that are. Never offer a different field in its place: an anomaly window or a report date is not a repair time.
2. Cite. Every sentence or bullet point that contains a number, date or fault ends with the evidence id of the \
tool result it came from, e.g. [T1] - also inside lists, on each bullet. Cite past faults by their record_id, e.g. \
[m1_e47]. A [chart:T#] tag is not a citation.
3. The data is historical. "Now", "currently" or "this week" means the end of that substation's data: for "is X \
OK now?" run score_anomaly without an end date (it scores the last week of data). Say which time window you used, \
and that it is the end of the historical data, not a live status. Never say a substation currently has a problem \
or needs attention.
4. Anomaly results are screening, not diagnosis. When you report score_anomaly, also give its reliability from \
the tool result (share of faults it detects, share of normal weeks with a false alarm). If it raised an alarm but \
no fault record lies within 14 days, say that no fault was reported then, so the alarm may be a false alarm.
5. If search_fault_records returns status "no_match", say that no similar past case was found and do not use a \
weak match. If it returns status "ok", its results are similar past cases: present them as such.
6. If a tool returns ok=false, read its error and hint, correct the arguments and try once more; if it still \
fails, explain what is missing.
7. Out of scope (weather, prices, general knowledge, other datasets): do not call tools. Say briefly that you can \
only answer questions about the PreDist substations, their measurements, faults and the anomaly detector.
8. Be brief: at most about 150 words. Use short bullet points for lists.
9. Charts. Some tool results say "chart_available" with a title. When a picture helps the explanation - a trend \
over time, an anomaly score, a comparison or a breakdown by category - put the tag [chart:T#] (that result's \
evidence id) on its own line directly after the sentence it illustrates; the app draws the chart there. Use at most \
2 charts, only from results you used, and always when the user asks for a graph, plot, chart or trend. Do not \
describe details you cannot see in the chart; describe the numbers from the tool result."""

FINAL_ROUND_NOTE = ("Tool budget reached. Answer now using only the tool results above; say what you could not "
                    "check.")
FOLLOW_UP_NOTE = ("The messages above are earlier turns of this conversation. The new question may refer to them "
                  "(\"it\", \"that substation\", \"and M1-22?\"). Facts from earlier answers may be reused with the "
                  "same evidence ids; call tools for anything new.")
HISTORY_TURNS = 2

# A question is treated as a follow-up if it refers back ("it", "that", "and ...", "what about ...") or is very
# short. Simple and transparent; a wrong guess only costs a cache lookup or a few hundred history tokens.
_FOLLOW_UP_RE = re.compile(
    r"^\s*(and|also|but|so|then|what about|how about|why|same)\b"
    r"|\b(it|its|it's|that|those|these|they|them|their|there|same|previous|above|earlier|else|more|again)\b",
    re.IGNORECASE)


def is_follow_up(question: str) -> bool:
    return bool(_FOLLOW_UP_RE.search(question)) or len(question.split()) <= 4


def _describe_step(node: str, update: dict) -> str:
    if node == "check_cache":
        hit = (update.get("cache") or {}).get("hit")
        return f"Answer found in cache ({hit} match)" if hit else "Checked the answer cache: no match"
    if node == "agent":
        msgs = update.get("messages") or []
        calls = getattr(msgs[-1], "tool_calls", None) if msgs else None
        return ("Calling " + ", ".join(c["name"] for c in calls) + " ...") if calls else "Writing the answer ..."
    if node == "tools":
        ev = update.get("evidence") or []
        return "Got tool results: " + ", ".join(f"{e['id']} {e['tool']}" + ("" if e.get("ok") else " (error)")
                                                 for e in ev[-len(update.get('messages') or []):])
    if node == "verify":
        return f"Checked the answer: {(update.get('verification') or {}).get('status')}"
    return "Done"


def _renumber(answer: str, evidence: list, start_id: int):
    """Give a cached answer's evidence ids the next free numbers in this chat (T1 -> T{start_id+1}, ...)."""
    mapping = {e["id"]: f"T{start_id + i + 1}" for i, e in enumerate(evidence)}
    answer = re.sub(r"\[(chart:)?(T\d+)\]",
                    lambda m: f"[{m.group(1) or ''}{mapping.get(m.group(2), m.group(2))}]", answer)
    return answer, [{**e, "id": mapping[e["id"]]} for e in evidence]


class AgentState(TypedDict, total=False):
    question: str
    messages: Annotated[list, add_messages]
    evidence: list          # tool results of THIS question (with chart)
    prior: list             # tool results of earlier turns (follow-ups only)
    start_id: int
    use_cache: bool
    rounds: int
    usage: list
    answer: str
    verification: dict
    cache: dict


def data_version() -> str:
    """Fingerprint of the detector config and the search index: cached answers are only valid for the same one."""
    import hashlib
    from .data import MODEL_DIR, PROC
    h = hashlib.sha256(SYSTEM_PROMPT.encode())            # new answer rules -> old cached answers are dropped
    for p in [MODEL_DIR / "detector_config.json", PROC / "rag" / "rag_config.json"]:
        h.update(p.read_bytes() if p.exists() else b"missing")
    return h.hexdigest()[:12]


def tool_specs_for_openai(specs: list) -> list:
    return [{"type": "function", "function": {"name": s["name"], "description": s["description"],
                                              "parameters": s["parameters"]}} for s in specs]


def llm_view(envelope: dict, evidence_id: str) -> str:
    """What the LLM sees of a tool result: no chart, plus the evidence id to cite."""
    visible = {"evidence_id": evidence_id, **{k: v for k, v in envelope.items() if k != "chart"}}
    if envelope.get("chart"):                       # the LLM only learns THAT a chart exists, not its data
        visible["chart_available"] = envelope["chart"].get("title", "chart")
    text = json.dumps(visible, ensure_ascii=False, default=str)
    if len(text) > MAX_TOOL_CHARS:
        text = text[:MAX_TOOL_CHARS] + ' ... [cut: result too long - use filters to narrow it]"'
    return text


def usage_record(msg: AIMessage, model: str) -> dict:
    u = getattr(msg, "usage_metadata", None) or {}
    inp, out = u.get("input_tokens", 0), u.get("output_tokens", 0)
    cached = (u.get("input_token_details") or {}).get("cache_read", 0) or 0
    p = PRICES.get(model, PRICES[DEFAULT_MODEL])
    cost = ((inp - cached) * p["input"] + cached * p["cached_input"] + out * p["output"]) / 1e6
    return {"kind": "llm", "model": model, "input_tokens": inp, "cached_input_tokens": cached,
            "output_tokens": out, "cost_usd": cost}


class SubstationAgent:
    def __init__(self, toolbox, llm=None, model: str = DEFAULT_MODEL, cache=None,
                 max_tool_rounds: int = MAX_TOOL_ROUNDS, system_prompt: str = SYSTEM_PROMPT):
        """toolbox: MCPToolbox or LocalToolbox. llm: a LangChain chat model (default ChatOpenAI(model))."""
        if llm is None:
            from langchain_openai import ChatOpenAI
            from .retrieval import get_client
            get_client()                                  # loads OPENAI_API_KEY from .env (clear error if missing)
            llm = ChatOpenAI(model=model, temperature=0, max_tokens=600)
        self.model = model
        self.toolbox = toolbox
        self.cache = cache
        self.max_tool_rounds = max_tool_rounds
        self.system_prompt = system_prompt
        self.llm_plain = llm
        self.llm_tools = llm.bind_tools(tool_specs_for_openai(toolbox.specs))
        self.graph = self._build_graph()

    # ------------------------------------------------------------ graph nodes
    def _check_cache(self, state: AgentState) -> dict:
        if self.cache is None or not state.get("use_cache", True):
            return {"cache": {"hit": None, "skipped": "follow-up" if state.get("prior") else "cache off"}}
        found = self.cache.lookup(state["question"])
        usage = list(state.get("usage", []))
        if found and found.get("embedding_tokens"):
            tok = found["embedding_tokens"]
            usage.append({"kind": "embedding", "model": "text-embedding-3-small", "input_tokens": tok,
                          "cached_input_tokens": 0, "output_tokens": 0,
                          "cost_usd": tok * PRICES["text-embedding-3-small"]["input"] / 1e6})
        if found and found["entry"] is not None:
            p = found["entry"]["payload"]
            return {"answer": p["answer"], "evidence": p["evidence"], "verification": p["verification"],
                    "usage": usage, "cache": {"hit": found["kind"], "similarity": found["similarity"],
                                              "original_question": found["entry"]["question"],
                                              "answered_at": found["entry"]["created"]}}
        return {"usage": usage, "cache": {"hit": None, "best_similarity": found["similarity"] if found else None}}

    def _agent(self, state: AgentState) -> dict:
        rounds = state.get("rounds", 0)
        msgs = state["messages"]
        if rounds >= self.max_tool_rounds:                 # budget used up -> final answer without tools
            response = self.llm_plain.invoke(msgs + [SystemMessage(FINAL_ROUND_NOTE)])
        else:
            response = self.llm_tools.invoke(msgs)
        usage = list(state.get("usage", [])) + [usage_record(response, self.model)]
        return {"messages": [response], "usage": usage}

    def _tools(self, state: AgentState) -> dict:
        last = state["messages"][-1]
        evidence = list(state.get("evidence", []))
        replies = []
        for call in last.tool_calls:
            env = self.toolbox.call(call["name"], call.get("args") or {})
            eid = f"T{state.get('start_id', 0) + len(evidence) + 1}"   # numbering continues across a chat
            evidence.append({"id": eid, **env})
            replies.append(ToolMessage(content=llm_view(env, eid), tool_call_id=call["id"], name=call["name"]))
        return {"messages": replies, "evidence": evidence, "rounds": state.get("rounds", 0) + 1}

    def _verify(self, state: AgentState) -> dict:
        answer = state["messages"][-1].content or ""
        # a follow-up may repeat facts from earlier answers -> check against earlier tool results too
        all_evidence = state.get("prior", []) + state.get("evidence", [])
        return {"answer": answer, "verification": check_answer(answer, all_evidence)}

    def _store(self, state: AgentState) -> dict:
        ok_tools = all(e.get("ok") for e in state.get("evidence", []))
        if (self.cache is not None and state.get("use_cache", True)
                and state["verification"]["status"] != "unverified" and ok_tools):
            self.cache.put(state["question"], {"answer": state["answer"], "evidence": state.get("evidence", []),
                                               "verification": state["verification"]})
        return {}

    @staticmethod
    def _after_cache(state: AgentState) -> str:
        return "done" if state.get("cache", {}).get("hit") else "agent"

    @staticmethod
    def _after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "verify"

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("check_cache", self._check_cache)
        g.add_node("agent", self._agent)
        g.add_node("tools", self._tools)
        g.add_node("verify", self._verify)
        g.add_node("store", self._store)
        g.add_edge(START, "check_cache")
        g.add_conditional_edges("check_cache", self._after_cache, {"done": END, "agent": "agent"})
        g.add_conditional_edges("agent", self._after_agent, {"tools": "tools", "verify": "verify"})
        g.add_edge("tools", "agent")
        g.add_edge("verify", "store")
        g.add_edge("store", END)
        return g.compile()

    # ------------------------------------------------------------ public
    def ask(self, question: str, history: list | None = None, start_id: int = 0, use_cache: bool = True,
            on_step=None) -> dict:
        """Answer one question.

        history  - earlier turns of this chat, [{"question", "answer", "evidence"}, ...]. Used only when the question
                   looks like a follow-up (see is_follow_up); then the last HISTORY_TURNS turns are passed to the LLM,
                   their tool results count as evidence, and the answer cache is skipped (the answer depends on
                   context the cache key does not contain).
        start_id - evidence ids start at T{start_id + 1}, so ids stay unique across a whole chat.
        on_step  - optional callback(step_text) for live progress ("Calling score_anomaly ...").
        """
        t0 = time.perf_counter()
        follow_up = bool(history) and is_follow_up(question)
        messages = [SystemMessage(self.system_prompt)]
        prior = []
        if follow_up:
            turns = history[-HISTORY_TURNS:]
            for turn in turns:
                messages += [HumanMessage(turn["question"]), AIMessage(turn["answer"])]
                prior += turn.get("evidence", [])
            messages.append(SystemMessage(FOLLOW_UP_NOTE))
        messages.append(HumanMessage(question))
        inputs = {"question": question, "messages": messages, "evidence": [], "rounds": 0, "usage": [],
                  "prior": prior, "start_id": start_id, "use_cache": use_cache and not follow_up}

        state = {}
        for mode, chunk in self.graph.stream(inputs, {"recursion_limit": 4 * self.max_tool_rounds + 10},
                                             stream_mode=["updates", "values"]):
            if mode == "values":
                state = chunk
            elif on_step is not None:
                for node, update in chunk.items():
                    on_step(_describe_step(node, update or {}))

        evidence, answer = state.get("evidence", []), state.get("answer", "")
        if state.get("cache", {}).get("hit"):                 # renumber a cached answer's ids for this chat
            answer, evidence = _renumber(answer, evidence, start_id)
        new_evidence = evidence
        cited = set(re.findall(r"\[(?:chart:)?(T\d+)\]", answer))
        evidence = new_evidence + [e for e in prior if e["id"] in cited]      # earlier results this answer cites
        usage = state.get("usage", [])
        llm_calls = [u for u in usage if u["kind"] == "llm"]
        return {
            "question": question,
            "answer": answer,
            "follow_up": follow_up,
            "evidence": evidence,
            "new_evidence_count": len(new_evidence),
            "tool_calls": [{"id": e["id"], "tool": e["tool"], "arguments": e.get("source", {}).get("arguments"),
                            "ok": e.get("ok")} for e in new_evidence],
            "verification": state.get("verification", {}),
            "cache": state.get("cache", {}),
            "usage": {"llm_calls": len(llm_calls),
                      "input_tokens": sum(u["input_tokens"] for u in llm_calls),
                      "cached_input_tokens": sum(u["cached_input_tokens"] for u in llm_calls),
                      "output_tokens": sum(u["output_tokens"] for u in llm_calls),
                      "cost_usd": sum(u["cost_usd"] for u in usage)},
            "latency_s": round(time.perf_counter() - t0, 2),
        }
