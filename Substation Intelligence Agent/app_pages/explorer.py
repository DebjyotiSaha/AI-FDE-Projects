"""Substation explorer: the same MCP tools, called directly - no LLM, no API cost."""
from datetime import timedelta

import pandas as pd
import streamlit as st

from app_pages.shared import call_tool, md_safe, setup_error, show_anomaly_chart, show_signal_chart

st.title("Substation explorer")
st.caption("Look at any substation's measurements, anomaly score and fault history. This page calls the same "
           "MCP tools as the agent, directly - no language model, no API cost.")

problem = setup_error()
if problem:
    st.error(problem)
    st.stop()


@st.cache_data(show_spinner=False)
def fleet():
    out = call_tool("list_substations")
    return pd.DataFrame(out["result"]["substations"])


subs = fleet()
labels = subs.substation.tolist()
default = labels.index("M1-28") if "M1-28" in labels else 0
station = st.selectbox("Substation", labels, index=default,
                       format_func=lambda s: f"{s}  ({int(subs.set_index('substation').loc[s, 'fault_records'])} faults)")
mfr, sid = int(station[1]), int(station.split("-")[1])

info = call_tool("get_substation_info", manufacturer=mfr, substation_id=sid)
if not info["ok"]:
    st.error(info["error"])
    st.stop()
r = info["result"]
data_from, data_to = pd.Timestamp(r["data_from"]), pd.Timestamp(r["data_to"])
m1, m2, m3 = st.columns(3)
m1.metric("Days with data", f"{r['days_with_data']:.0f}")
m2.metric("Fault records", len(r["fault_records"]))
m3.metric("Data gaps (h)", f"{r['gaps']['total_hours']:.0f}")
st.caption(f"Configuration: {r['configuration_type']} (SH = space heating, DHW = domestic hot water) - "
           f"data from {data_from:%d %b %Y} to {data_to:%d %b %Y}")

# ------------------------------------------------------------------ fault history
if r["fault_records"]:
    st.subheader("Fault history")
    faults = pd.DataFrame(r["fault_records"])
    st.dataframe(faults, hide_index=True, use_container_width=True)
    pick = st.selectbox("Look at the week before a fault", ["(choose a fault)"] + faults.record_id.tolist())
    if pick != "(choose a fault)":
        st.session_state["explorer_end"] = pd.Timestamp(faults.set_index("record_id").loc[pick, "report_date"]).date() + timedelta(days=1)

# ------------------------------------------------------------------ window
st.subheader("Measurements")
default_end = st.session_state.get("explorer_end", data_to.date())
default_end = min(max(default_end, data_from.date() + timedelta(days=1)), data_to.date() + timedelta(days=1))
c1, c2, c3 = st.columns([1, 1, 2])
end = c1.date_input("End", value=default_end, min_value=data_from.date() + timedelta(days=1),
                    max_value=data_to.date() + timedelta(days=1))
days = c2.slider("Days", 1, 60, 8)
signals = c3.multiselect("Signals", r["available_signals"],
                         default=[s for s in ["heat_power", "primary_return_temperature", "outdoor_temperature"]
                                  if s in r["available_signals"]])
start = end - timedelta(days=days)
if signals:
    summ = call_tool("get_signal_summary", manufacturer=mfr, substation_id=sid, start=str(start), end=str(end),
                     signals=signals)
    if summ["ok"]:
        show_signal_chart(summ["chart"])
        stats = pd.DataFrame(summ["result"]["signals"]).T[["unit", "mean", "min", "max", "missing_share"]]
        st.dataframe(stats, use_container_width=True)
    else:
        st.warning(md_safe(f"{summ['error']} - {summ['hint']}"))

# ------------------------------------------------------------------ anomaly score
st.subheader("Anomaly score")
st.caption("The detector learns normal behaviour from the year before the window and scores the window. "
           "It is a screening tool: in testing it caught 43% of faults and raised alarms in 14% of normal weeks.")
c1, c2 = st.columns([1, 3])
score_days = c1.slider("Window (days)", 1, 14, 7)
if c1.button("Run detector", type="primary"):
    with st.spinner("Training on the year before the window and scoring ..."):
        st.session_state["explorer_score"] = call_tool("score_anomaly", manufacturer=mfr, substation_id=sid,
                                                       end=str(end), days=score_days)
res = st.session_state.get("explorer_score")
args = (res or {}).get("source", {}).get("arguments", {})
if res and args.get("manufacturer") == mfr and args.get("substation_id") == sid:
    if res["ok"]:
        a = res["result"]
        with c2:
            k1, k2 = st.columns(2)
            k1.metric("Peak score", a["peak_score"], help=f"alarm at {a['threshold']}")
            k2.metric("Alarm", "yes" if a["alarm"] else "no")
            st.caption(f"Strongest signal: {a['strongest_signal_meaning']} - "
                       f"{a['hours_above_threshold']} h above the threshold - trained on {a['training_days_used']} clean days")
        show_anomaly_chart(res["chart"])
        if a["known_fault_records_within_14_days"]:
            st.info("Recorded faults within 14 days of this window: " +
                    ", ".join(f"{f['record_id']} ({f['report_date']}, {f['problem']})"
                              for f in a["known_fault_records_within_14_days"]))
    else:
        st.warning(md_safe(f"{res['error']} - {res['hint']}"))
