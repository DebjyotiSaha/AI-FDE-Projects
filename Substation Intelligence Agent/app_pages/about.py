"""About: how the agent works, how reliable each part is, and what it cannot do."""
import json

import pandas as pd
import streamlit as st

from app_pages.shared import APP_NAME, MODEL, ROOT, call_tool, get_toolbox, setup_error

st.title("How it works")
st.caption(f"{APP_NAME} - an independent portfolio project on the public PreDist dataset.")

st.subheader("Architecture")
st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica", fontsize=11]; edge [fontsize=10];
  user [label="Question"]; cache [label="Answer cache\\nexact + semantic"];
  agent [label="LangGraph agent\\n""" + MODEL + """"]; mcp [label="MCP server\\n8 tools"];
  data [label="Cleaned data\\n93 substations"]; det [label="Anomaly detector"]; rag [label="Fault search\\nFAISS + embeddings"];
  check [label="Answer check\\nnumbers + record ids"]; ui [label="Answer + sources\\n+ cost"];
  user -> cache; cache -> ui [label="hit"]; cache -> agent [label="miss"];
  agent -> mcp [label="tool calls"]; mcp -> agent [label="results"];
  mcp -> data; mcp -> det; mcp -> rag; agent -> check -> ui;
}""")
st.markdown("""
1. **Data pipeline** - raw CSVs cleaned to one Parquet file per substation on a 10-minute grid (notebooks 01-02).
2. **Anomaly detector** - per-substation gradient-boosted models of normal heat power and return temperature, plus
   setpoint-tracking rules; scores in "normal spread" units (notebooks 04-05).
3. **Fault search** - the 73 fault records embedded with OpenAI embeddings in a FAISS index; keyword search as
   fallback; a calibrated threshold returns "no match" instead of a weak precedent (notebook 06).
4. **MCP server** - eight fixed tools; every result carries a `source` block (data, method, records, reliability)
   (notebook 07).
5. **Agent** - picks tools, cites every fact, and its answer is checked by code; answers are cached (notebook 08).
""")

problem = setup_error()
if problem:
    st.error(problem)
    st.stop()

st.subheader("The tool menu")
st.dataframe(pd.DataFrame([{"tool": s["name"], "use for": s["description"].splitlines()[0],
                            "required arguments": ", ".join(s["parameters"].get("required", []))}
                           for s in get_toolbox().specs]), hide_index=True, use_container_width=True)

st.subheader("How reliable is each part?")
perf = call_tool("get_detector_performance")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Anomaly detector** (49 fault cases, 65 normal weeks)")
    if perf["ok"]:
        p = perf["result"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Faults detected", f"{p['detection_rate']:.0%}")
        k2.metric("False-alarm weeks", f"{p['false_alarm_rate']:.0%}")
        k3.metric("Median warning", f"{p['median_warning_hours_before_report']:.0f} h")
        by = pd.DataFrame(p["detected_by_problem"]).T.reset_index(names="problem")
        st.bar_chart(by, x="problem", y="rate", height=220, color="#2a78d6", horizontal=True)
        st.caption("Share of fault cases detected in the week before the report, by reported problem.")
with c2:
    st.markdown("**Fault search** (leave-one-out over 57 records)")
    cfg_path = ROOT / "data" / "processed" / "rag" / "rag_config.json"
    if cfg_path.exists():
        ev = json.loads(cfg_path.read_text())["evaluation"]
        k1, k2 = st.columns(2)
        k1.metric("Hit rate@3, semantic", f"{ev['loo_hit_rate_at_3']['semantic']:.0%}")
        k2.metric("Everyday questions, semantic", f"{ev['everyday_precision_at_3']['semantic']:.0%}",
                  help="precision@3 on questions in plain language")
        k1.metric("Hit rate@3, keyword", f"{ev['loo_hit_rate_at_3']['keyword']:.0%}")
        k2.metric("Everyday questions, keyword", f"{ev['everyday_precision_at_3']['keyword']:.0%}")
        st.caption("Keyword search wins on technician wording; embeddings win on everyday wording - so the agent "
                   "uses semantic search and falls back to keywords.")

st.subheader("Trust and cost controls")
st.markdown("""
- **Answers only from tools.** The model never queries data or writes code; it can only call the eight tools.
- **Citations.** Every fact is followed by its evidence id (`[T1]`) or fault record (`[m1_e47]`); the Sources panel
  shows the data file, method and reliability behind each one.
- **Answer check.** Code verifies that every number and record id in the answer exists in a tool result. It cannot
  prove a number is attached to the right fact, and numbers the model calculates are flagged as unverified.
- **Caching.** Tool results (by exact arguments), whole answers (exact, or semantic at similarity >= 0.95 *and* the
  same substations, dates and problem types), and OpenAI's automatic caching of the repeated system prompt.
- **Follow-ups.** Questions like "and M1-22?" get the last two answers as context; they skip the answer cache because
  their meaning depends on that context.
""")

st.subheader("Known limits")
st.markdown("""
- The detector misses more than half of the faults and raises alarms in about one normal week in seven; most false
  alarms come from heating switch-off periods.
- The data is historical (2012-2020): "now" means the end of a substation's data.
- 73 fault records with short technician notes - search results are precedents, not diagnoses.
- Language-model answers vary slightly between runs.
""")
st.caption("Data: PreDist dataset (Zenodo record 19496480). Code: notebooks 01-08 and src/predist in this repository.")
