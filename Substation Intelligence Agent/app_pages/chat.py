"""Chat page: questions -> agent -> cited answer with check, cache and cost badges and a Sources panel."""
import json
import re

import pandas as pd
import streamlit as st

from app_pages.shared import (APP_NAME, CACHE_FILE, MODEL, get_agent, get_cache, get_toolbox, md_safe,
                              render_chart, setup_error)

CHART_TAG = re.compile(r"\[chart:(T\d+)\]")
WANTS_CHART = re.compile(r"\b(plot|graph|chart|visuali[sz]e|trend|show me)\b", re.IGNORECASE)

EXAMPLES = {   # button label -> question sent
    "Health check: M1-28, Jan 2020": "Was anything wrong with substation M1-28 in the week before 13 January 2020?",
    "Cold radiators: seen before?": "The radiators are cold and the circulation pump is silent. "
                                     "Has this happened before, and what fixed it?",
    "Leakage statistics": "How many leakage faults were reported, and what were their causes?",
    "Fleet overview": "How many substations are in the dataset, and how many per manufacturer?",
    "Detector reliability": "How good is the anomaly detector at finding leaks?",
}

ss = st.session_state
ss.setdefault("turns", [])              # [{"question", "result"}]
ss.setdefault("pending", None)
ss.setdefault("totals", {"questions": 0, "cost": 0.0, "cache_hits": 0, "saved": 0.0, "llm_calls": 0})

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.subheader("This session")
    t = ss.totals
    c1, c2 = st.columns(2)
    c1.metric("Questions", t["questions"])
    c2.metric("Cost", f"${t['cost']:.4f}")
    c1.metric("Cache hits", t["cache_hits"])
    c2.metric("Saved", f"${t['saved']:.4f}", help="Estimated: cache hits x average cost of an LLM-answered question")

    st.subheader("Try asking")
    for i, (label, q) in enumerate(EXAMPLES.items()):
        if st.button(label, key=f"ex{i}", help=q, use_container_width=True):
            ss.pending = q

    st.subheader("Settings")
    st.caption(f"Model: {MODEL}")
    use_cache = st.toggle("Use answer cache", value=True,
                          help="Reuse a stored answer for the same question (exact) or a near-identical one "
                               "about the same substation, dates and problem (semantic, similarity >= 0.95).")
    open_sources = st.toggle("Open sources by default", value=False)
    if st.button("Clear chat", use_container_width=True):
        ss.turns, ss.pending = [], None
        ss.totals = {"questions": 0, "cost": 0.0, "cache_hits": 0, "saved": 0.0, "llm_calls": 0}
        st.rerun()

# ------------------------------------------------------------------ header
st.title(APP_NAME)
st.caption("93 district-heating substations - 73 fault records - an anomaly detector. Every fact in an answer "
           "comes from a tool and is cited; follow-up questions like \"and M1-22?\" use the last two answers.")

problem = setup_error()
if problem:
    st.error(problem)
    st.info("Put OPENAI_API_KEY=... in the .env file in the project folder, check that `pip install mcp` worked, "
            "then restart the app.")
    st.stop()

with st.sidebar:
    st.caption(f":material/check_circle: MCP server: {len(get_toolbox().specs)} tools")


# ------------------------------------------------------------------ rendering
def badge_line(r: dict) -> str:
    v, c, u = r["verification"], r["cache"], r["usage"]
    status = v.get("status")
    if status == "verified":
        check = f":green-background[:material/verified: verified - {v['numbers_checked']} numbers, {v['records_checked']} records]"
    elif status == "unverified":
        check = ":orange-background[:material/warning: unverified]"
    else:
        check = ":gray-background[no factual claims]"
    if c.get("hit"):
        cache = f":blue-background[cache: {c['hit']} hit" + (f" {c['similarity']:.2f}" if c["hit"] == "semantic" else "") + "]"
    elif r.get("follow_up"):
        cache = ":gray-background[follow-up: used earlier answers]"
    else:
        cache = ":gray-background[cache: miss]"
    cost = (f":gray-background[{u['llm_calls']} LLM calls - {u['input_tokens'] + u['output_tokens']:,} tokens - "
            f"\\${u['cost_usd']:.4f} - {r['latency_s']} s]")
    return " ".join([check, cache, cost])


def highlight_citations(text: str) -> str:
    text = md_safe(text)
    text = re.sub(r"\[(T\d+)\]", r":blue[**[\1]**]", text)
    return re.sub(r"\[?\b(m[12]_e\d+)\b\]?", r":blue[**[\1]**]", text)


def inline_chart_ids(r: dict) -> list:
    """Charts to draw inside the answer: the ones the agent placed with [chart:T#]; if it placed none but the user
    asked for a graph, the charts of the results it cited (at most 2)."""
    with_chart = {e["id"] for e in r["evidence"] if e.get("chart")}
    placed = [t for t in CHART_TAG.findall(r["answer"]) if t in with_chart]
    if placed or not WANTS_CHART.search(r["question"]):
        return placed
    cited = re.findall(r"\[(T\d+)\]", r["answer"])
    return [t for t in dict.fromkeys(cited) if t in with_chart][:2]


def show_answer_with_charts(r: dict, chart_ids: list):
    by_id = {e["id"]: e for e in r["evidence"]}
    drawn = set()
    for part in CHART_TAG.split(r["answer"]):           # text, id, text, id, ... (ids at odd positions)
        if re.fullmatch(r"T\d+", part):
            if part in chart_ids and part not in drawn and by_id.get(part, {}).get("chart"):
                render_chart(by_id[part]["chart"], height=230)
                drawn.add(part)
        elif part.strip():
            st.markdown(highlight_citations(part))
    for t in chart_ids:                                  # requested but not placed by the agent -> after the text
        if t not in drawn:
            render_chart(by_id[t]["chart"], height=230)


def show_evidence(e: dict, chart_inline: bool = False):
    s = e.get("source", {})
    args = ", ".join(f"{k}={v}" for k, v in (s.get("arguments") or {}).items() if v is not None)
    st.markdown(f"**`{e['id']}` {e['tool']}**`({args})`")
    if not e.get("ok"):
        st.warning(f"{e.get('error')}  \nHint: {e.get('hint')}")
        return
    meta = []
    if s.get("data"):
        meta.append("data: " + ", ".join(s["data"]))
    if s.get("method"):
        meta.append("method: " + s["method"])
    if s.get("reliability", {}).get("meaning"):
        meta.append("reliability: " + s["reliability"]["meaning"])
    if s.get("cached"):
        meta.append("tool result reused from the tool cache")
    st.caption(md_safe("  \n".join(meta)))
    res, chart = e.get("result", {}), e.get("chart")
    if chart and chart_inline:
        st.caption("Chart shown in the answer above.")
    elif chart:
        render_chart(chart, height=180)
    if e["tool"] == "search_fault_records":
        if res.get("status") != "ok":
            st.caption(f"No similar past record (best similarity {res.get('best_similarity')}).")
        for rec in res.get("results", []):
            st.markdown(md_safe(f"`{rec['record_id']}` M{rec['manufacturer']}-{rec['substation_id']} - {rec['report_date']} - "
                                f"{rec['problem']} - similarity {rec['similarity']}  \n"
                                f"Cause: {rec['cause']}. Action: {rec['action']}"))
    elif e["tool"] == "get_fault_record":
        st.markdown(md_safe(f"`{res['record_id']}` {res['substation']} - {str(res['report_date'])[:10]} - {res['problem']}  \n"
                            f"Cause: {res['cause']}. Action: {res['action']}"))
    with st.popover("Raw result (what the LLM saw)"):
        st.json({k: v for k, v in e.items() if k != "chart"}, expanded=False)


def show_result(r: dict, expanded: bool):
    chart_ids = inline_chart_ids(r)
    show_answer_with_charts(r, chart_ids)
    st.markdown(badge_line(r))
    v, c = r["verification"], r["cache"]
    if v.get("status") == "unverified":
        missing = v["unsupported_numbers"] + v["unsupported_records"] + v["unknown_evidence_tags"]
        st.warning("Not found in the tool results: " + ", ".join(md_safe(str(m)) for m in missing) +
                   ". These may be calculated by the model or wrong - check the sources.")
    if c.get("hit"):
        st.caption(md_safe(f"Reused the answer to \"{c['original_question']}\" from {c['answered_at']} "
                           "(same sources shown below)."))
    if r["evidence"]:
        with st.expander(f"Sources ({len(r['evidence'])})", expanded=expanded):
            for e in r["evidence"]:
                show_evidence(e, chart_inline=e["id"] in chart_ids)
                st.divider()


for turn in ss.turns:
    with st.chat_message("user"):
        st.markdown(md_safe(turn["question"]))
    with st.chat_message("assistant"):
        show_result(turn["result"], expanded=open_sources)

# ------------------------------------------------------------------ new question
question = st.chat_input("Ask about a substation, a fault or the detector ...") or ss.pending
if question:
    ss.pending = None
    with st.chat_message("user"):
        st.markdown(md_safe(question))
    with st.chat_message("assistant"):
        agent, cache = get_agent(), get_cache()
        history = [{"question": t["question"], "answer": t["result"]["answer"], "evidence": t["result"]["evidence"]}
                   for t in ss.turns]
        next_id = sum(t["result"].get("new_evidence_count", len(t["result"]["evidence"])) for t in ss.turns)
        entries_before = len(cache.entries)
        with st.status("Thinking ...", expanded=False) as status:
            try:
                result = agent.ask(question, history=history, start_id=next_id, use_cache=use_cache,
                                   on_step=lambda step: status.write(md_safe(step)))
                status.update(label="Done", state="complete")
            except Exception as err:                       # noqa: BLE001 - keep the app alive
                status.update(label="Something went wrong", state="error")
                st.error(f"The agent failed: {type(err).__name__}: {err}")
                st.stop()
        show_result(result, expanded=open_sources)
    if len(cache.entries) != entries_before:
        cache.save(CACHE_FILE)                              # keep cached answers across app restarts
    t = ss.totals
    t["questions"] += 1
    t["cost"] += result["usage"]["cost_usd"]
    t["llm_calls"] += result["usage"]["llm_calls"]
    if result["cache"].get("hit"):
        t["cache_hits"] += 1
        answered = t["questions"] - t["cache_hits"]
        avg = (t["cost"] / answered) if answered else 0.0005
        t["saved"] += avg
    ss.turns.append({"question": question, "result": result})
    st.rerun()
